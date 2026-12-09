use crate::consts::{
    CELL_SIZE, DENSITY_CORNERS_PER_AXIS, DENSITY_WORDS_PER_CELL, INDEX_WORDS_PER_CELL, MaterialID,
    SECTOR_MASK_WORD_OFFSET, SECTOR_MASK_WORDS_PER_CELL, VOXELS_PER_BRICK,
};
use crate::cpu::density::{DensityClassifyOptions, DensityField};
use crate::cpu::material::{voxel_mesh_flag, with_voxel_mesh_flag};
use crate::cpu::{CellDelta, StorageType, map};
use crate::error::{CellAccessError, CellBuildError};
use bevy_math::prelude::*;
use bytemuck;
use sns_helper::prelude::{Noise3d, NoiseKind3d, NoiseSampler, SampledNoise3d};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Point-in-time copy of a cell's GPU-bound words. The layout is
/// version-locked to the current sector index format (`INDEX_WORDS_PER_CELL`
/// words: sector bases/masks, fill classes, flags) and brick records in
/// sector order; snapshots are not persisted anywhere, so a length mismatch
/// on load is a hard panic rather than a migration (clean break, D4).
/// Per-voxel materials are not stored beyond the single `material` field
/// (pre-existing limitation; restore fills buckets with it).
#[derive(Clone, Debug, Default)]
pub struct CellSnapshot {
    pub density_words: Vec<u32>,
    pub index_words: Vec<u32>,

    pub brick_words: Vec<u32>,
    pub material: MaterialID,
}

/// A uniform tile: one cell's worth of state held without allocating a
/// resident [`BrickHubCell`] (the CellManagerNode directory level — see
/// `BrickHub::fill_tiles`). Tiles are *not* resident: they do not render,
/// are not returned by cell handles, and report as missing to edits, but
/// they record known content for a region so huge constant areas cost one
/// directory slot per cell (or one root entry per 16³ node region) instead
/// of a resident cell each. Generation supersedes a tile (a committed
/// generated cell replaces the slot); admission materializes it (see
/// [`CellTile::materialize`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellTile {
    /// Known-empty cell.
    Air,
    /// Cell solid-filled with one material.
    Solid(MaterialID),
}

impl CellTile {
    /// Builds the resident cell this tile materializes to on admission.
    pub(crate) fn materialize(self) -> BrickHubCell {
        match self {
            CellTile::Air => BrickHubCell::default(),
            CellTile::Solid(material) => BrickHubCell::solid(material),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CellDirtyRanges {
    pub density: Option<(usize, usize)>,
    pub indices: Option<(usize, usize)>,
    pub bricks: Option<(usize, usize)>,
    pub material: Option<(usize, usize)>,
}

pub struct BrickHubCell {
    map: map::BrickMap,
    delta: CellDelta,
}
impl Default for BrickHubCell {
    fn default() -> Self {
        let mut delta = CellDelta::default();

        delta.register_range(StorageType::Indices, 0, INDEX_WORDS_PER_CELL);
        delta.register_range(StorageType::Density, 0, DENSITY_WORDS_PER_CELL);
        Self {
            map: map::BrickMap::default(),
            delta,
        }
    }
}
impl BrickHubCell {
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, voxel: UVec3, material: MaterialID) {
        let events = self.map.insert(voxel, material);
        for event in events {
            self.apply_event(event);
        }
    }
    pub fn remove(&mut self, voxel: UVec3) {
        let events = self.map.remove(voxel);

        for event in events {
            self.apply_event(event);
        }
    }

    fn apply_event(&mut self, event: map::BrickEditEvent) {
        match event {
            map::BrickEditEvent::BrickAllocated {
                brick_index,
                brick_to,
                indices_from,
            } => {
                // Records from the insertion point shifted up one slot.
                self.delta
                    .register_range(StorageType::Brick, brick_index, brick_to);
                if indices_from < SECTOR_MASK_WORD_OFFSET + SECTOR_MASK_WORDS_PER_CELL {
                    self.delta.register_range(
                        StorageType::Indices,
                        indices_from,
                        SECTOR_MASK_WORD_OFFSET + SECTOR_MASK_WORDS_PER_CELL,
                    );
                }
            }

            map::BrickEditEvent::BrickRecordChanged { brick_index } => {
                self.delta.register(StorageType::Brick, brick_index);
            }

            map::BrickEditEvent::MaterialBlockAllocated { base } => {
                self.delta.register_range(
                    StorageType::Material,
                    base as usize,
                    base as usize + VOXELS_PER_BRICK,
                );
            }

            map::BrickEditEvent::VoxelMaterialChanged { index } => {
                self.delta.register(StorageType::Material, index);
            }

            map::BrickEditEvent::BrickBecameEmpty {
                brick_index,
                brick_to,
                indices_from,
            } => {
                self.delta
                    .register_range(StorageType::Brick, brick_index, brick_to);
                if indices_from < SECTOR_MASK_WORD_OFFSET + SECTOR_MASK_WORDS_PER_CELL {
                    self.delta.register_range(
                        StorageType::Indices,
                        indices_from,
                        SECTOR_MASK_WORD_OFFSET + SECTOR_MASK_WORDS_PER_CELL,
                    );
                }
            }
        }
    }

    pub fn solid(material: MaterialID) -> Self {
        let mut cell = Self::default();
        cell.map.fill_solid(material);
        cell.delta
            .register_range(StorageType::Brick, 0, cell.map.physical_brick_count());

        cell.delta
            .register_range(StorageType::Material, 0, cell.map.material_element_count());

        cell.delta
            .register_range(StorageType::Indices, 0, INDEX_WORDS_PER_CELL);
        cell.delta
            .register_range(StorageType::Density, 0, DENSITY_WORDS_PER_CELL);
        cell
    }

    /// Builds a cell from a per-voxel sampler. The sampler receives world cell
    /// coordinates (y-up: `y = 0` is the bottom of the cell, matching the
    /// density field and `voxel_is_occupied`), and returns the voxel's
    /// material, or `None` for empty space.
    pub fn from_voxel_sampler(sample: impl FnMut(UVec3) -> Option<MaterialID>) -> Self {
        let mut cell = Self::default();
        let ranges = cell.map.build_from_sampler(sample);
        if ranges.brick_count > 0 {
            cell.delta
                .register_range(StorageType::Brick, 0, ranges.brick_count);
            cell.delta
                .register_range(StorageType::Material, 0, ranges.material_count);
        }

        cell.delta
            .register_range(StorageType::Density, 0, DENSITY_WORDS_PER_CELL);
        cell
    }

    pub fn from_density(
        &mut self,
        sample: impl FnMut(UVec3) -> f32,
        material: MaterialID,
        options: DensityClassifyOptions,
    ) {
        let ranges = self.map.build_from_density(sample, material, options);
        self.delta
            .register_range(StorageType::Indices, 0, INDEX_WORDS_PER_CELL);

        self.delta
            .register_range(StorageType::Density, 0, DENSITY_WORDS_PER_CELL);

        if ranges.brick_count > 0 {
            self.delta
                .register_range(StorageType::Brick, 0, ranges.brick_count);
            self.delta
                .register_range(StorageType::Material, 0, ranges.material_count);
        }
    }

    pub fn fill_density(&mut self, sample: impl FnMut(UVec3) -> f32) {
        self.map.density_mut().fill_from_fn(sample);
        self.delta
            .register_range(StorageType::Density, 0, DENSITY_WORDS_PER_CELL);
    }

    pub fn classify_from_density(&mut self, material: MaterialID, options: DensityClassifyOptions) {
        let ranges = self.map.classify_density(material, options);
        self.register_build_ranges(ranges);
    }

    pub fn dirty_ranges(&self) -> CellDirtyRanges {
        CellDirtyRanges {
            density: self.delta.peek(StorageType::Density),
            indices: self.delta.peek(StorageType::Indices),
            bricks: self.delta.peek(StorageType::Brick),
            material: self.delta.peek(StorageType::Material),
        }
    }

    pub fn clear_dirty_ranges(&mut self) {
        self.delta.clear();
    }

    /// Captures a before-image of this cell for undo (see
    /// `BrickMap::capture_before_image`). `include_density` snapshots the
    /// density words too — required for density-writing edits, skipped for
    /// voxel-only edits.
    pub(crate) fn capture_before_image(&self, include_density: bool) -> map::BrickMapBeforeImage {
        self.map.capture_before_image(include_density)
    }

    /// Restores a captured before-image and registers full dirty ranges so
    /// the next GPU flush re-uploads the restored state. Density is
    /// re-registered only when the image carries density words.
    pub(crate) fn restore_before_image(&mut self, image: map::BrickMapBeforeImage) {
        let restore_density = image.has_density();
        self.map.restore_before_image(image);
        self.delta
            .register_range(StorageType::Indices, 0, INDEX_WORDS_PER_CELL);
        if restore_density {
            self.delta
                .register_range(StorageType::Density, 0, DENSITY_WORDS_PER_CELL);
        }
        let brick_count = self.map.physical_brick_count();
        if brick_count > 0 {
            self.delta
                .register_range(StorageType::Brick, 0, brick_count);
            self.delta
                .register_range(StorageType::Material, 0, self.map.material_element_count());
        }
    }

    pub fn rebuild_from_current_density(
        &mut self,
        material: MaterialID,
        options: DensityClassifyOptions,
    ) {
        let ranges = self.map.rebuild_from_current_density(material, options);
        self.register_build_ranges(ranges);
    }

    pub fn apply_density_edit(
        &mut self,
        edit: impl FnOnce(&mut DensityField),
        material: MaterialID,
        options: DensityClassifyOptions,
    ) {
        edit(self.map.density_mut());
        self.rebuild_from_current_density(material, options);
    }

    /// Writes density corners without reclassifying (first half of an
    /// incremental/batched density edit; pair with
    /// `rebuild_from_density_bricks`).
    pub(crate) fn apply_density_writes(&mut self, edit: impl FnOnce(&mut DensityField)) {
        edit(self.map.density_mut());
    }

    /// Reclassifies only the listed raw brick coords from the current
    /// density field, preserving voxel work in untouched bricks (second
    /// half of an incremental/batched density edit). With
    /// `intern_after = false` the caller owns bucket compaction (the hub
    /// batch flush interns once for all pending density edits on the cell).
    pub(crate) fn rebuild_from_density_bricks(
        &mut self,
        touched_raw: &[UVec3],
        material: MaterialID,
        options: DensityClassifyOptions,
        intern_after: bool,
    ) {
        let ranges =
            self.map
                .rebuild_bricks_from_density(touched_raw, material, options, intern_after);
        self.register_build_ranges(ranges);
    }

    pub(crate) fn intern_bricks(&mut self) {
        self.map.intern_bricks();
    }

    /// Bulk-fills a brick-aligned packed brick range solid with one
    /// material (see `BrickMap::fill_aligned_bricks`), registering
    /// full-cell ranges for the delta (positional shifts make precise
    /// ranges span most of the vec anyway).
    pub(crate) fn fill_aligned_bricks(
        &mut self,
        packed_min: UVec3,
        packed_max_incl: UVec3,
        material: MaterialID,
    ) {
        self.map
            .fill_aligned_bricks(packed_min, packed_max_incl, material);
        self.delta
            .register_range(StorageType::Brick, 0, self.map.physical_brick_count());
        self.delta
            .register_range(StorageType::Material, 0, self.map.material_element_count());
        self.delta
            .register_range(StorageType::Indices, 0, INDEX_WORDS_PER_CELL);
    }

    pub fn set_brick_mesh_flag_box(&mut self, origin: UVec3, count: UVec3, flag: u32) {
        self.map.set_brick_mesh_flag_box(origin, count, flag);
        self.delta
            .register_range(StorageType::Indices, 0, INDEX_WORDS_PER_CELL);
    }

    /// Assigns per-voxel materials by depth below a height surface. For each
    /// column (local x, z), a voxel at world y sits `height(x, z) - y` below
    /// the surface; the first band whose `max_depth` exceeds that depth wins.
    /// Voxels left uncovered (deeper than every band) and unoccupied voxels
    /// keep their current material. Registers the cell's material storage as
    /// dirty so the next upload flush sends the changed references.
    pub fn assign_material_bands(
        &mut self,
        cell_id: IVec3,
        height: &crate::sources::Heightfield,
        bands: &[(u32, MaterialID)],
    ) {
        if bands.is_empty() {
            return;
        }
        let cell_base = cell_id.as_vec3() * CELL_SIZE as f32;
        // COW clone events during the loop are discarded; the full-range
        // registrations after the intern pass below cover the final layout.
        let mut cow_events = smallvec::SmallVec::<[map::BrickEditEvent; 4]>::new();
        for local_z in 0..CELL_SIZE as u32 {
            for local_x in 0..CELL_SIZE as u32 {
                // Sample at the voxel's lattice point, not a +0.5 voxel
                // center: density corners (and therefore the mesher's surface)
                // sit at integer local coordinates, and on steep terrain the
                // half-voxel offset shifts the measured surface by whole bands.
                let world_x = cell_base.x + local_x as f32;
                let world_z = cell_base.z + local_z as f32;
                let surface_y = height.height_at(world_x, world_z);
                // Depth is the clearance to the *nearest* heightfield surface
                // in the 3x3 column neighbourhood, not the vertical depth
                // under the voxel's own column: on cliff faces a solid voxel
                // can sit deep under its own column while hugging the cliff
                // surface one column over, so own-column depth would band the
                // whole face as interior and the mesher's corner probes
                // resolve splotchy dirt patches on steep terrain. The minimum
                // clearance saturates at 0 where the voxel pokes out beside a
                // lower column, is smooth in position (so every corner a
                // probe can reach near the surface agrees on the band), and
                // equals own-column depth on flat ground.
                let mut nearest_surface = surface_y;
                for nz in -1i32..=1 {
                    for nx in -1i32..=1 {
                        if nx == 0 && nz == 0 {
                            continue;
                        }
                        nearest_surface = nearest_surface
                            .min(height.height_at(world_x + nx as f32, world_z + nz as f32));
                    }
                }
                for local_y in 0..CELL_SIZE as u32 {
                    let depth = nearest_surface - (cell_base.y + local_y as f32);
                    if depth < 0.0 {
                        continue;
                    }
                    let Some((_max_depth, material)) = bands
                        .iter()
                        .find(|(max_depth, _)| depth < *max_depth as f32)
                    else {
                        continue;
                    };
                    let voxel = UVec3::new(local_x, local_y, local_z);
                    cow_events.clear();
                    self.map
                        .set_voxel_material(voxel, *material, &mut cow_events);
                }
            }
        }
        // Bands diverge interned bricks via COW clones; re-dedup so identical
        // post-band payloads (e.g. deep stone) collapse again, then register
        // covering ranges for the final compacted layout.
        self.map.intern_bricks();
        self.delta
            .register_range(StorageType::Brick, 0, self.map.physical_brick_count());
        self.delta
            .register_range(StorageType::Indices, 0, INDEX_WORDS_PER_CELL);
        self.delta
            .register_range(StorageType::Material, 0, self.map.material_element_count());
    }

    fn register_build_ranges(&mut self, ranges: map::MapBuildRanges) {
        self.delta
            .register_range(StorageType::Indices, 0, INDEX_WORDS_PER_CELL);
        self.delta
            .register_range(StorageType::Density, 0, DENSITY_WORDS_PER_CELL);

        if ranges.brick_count > 0 {
            self.delta
                .register_range(StorageType::Brick, 0, ranges.brick_count);
            self.delta
                .register_range(StorageType::Material, 0, ranges.material_count);
        }
    }

    pub fn layered(layers: &[(Range<u32>, MaterialID)]) -> Result<Self, CellBuildError> {
        let mut materials_by_y = [None; CELL_SIZE];

        for (index, (range, material)) in layers.iter().enumerate() {
            if range.start >= range.end || range.end > CELL_SIZE as u32 {
                return Err(CellBuildError::InvalidLayerRange);
            }
            for (other_range, _) in &layers[..index] {
                if range.start < other_range.end && other_range.start < range.end {
                    return Err(CellBuildError::OverlappingLayers);
                }
            }
            materials_by_y[range.start as usize..range.end as usize].fill(Some(*material));
        }

        Ok(Self::from_voxel_sampler(|voxel| {
            materials_by_y[voxel.y as usize]
        }))
    }

    pub fn set_voxel_mesh_flag(&mut self, voxel: UVec3, enabled: bool) -> bool {
        let Some(material) = self.map.voxel_material(voxel) else {
            return false;
        };
        if voxel_mesh_flag(material) == enabled {
            return true;
        }
        let updated = with_voxel_mesh_flag(material, enabled);
        let mut events = Default::default();
        let Some(offset) = self.map.set_voxel_material(voxel, updated, &mut events) else {
            return false;
        };
        for event in events {
            self.apply_event(event);
        }
        self.delta.register(StorageType::Material, offset);
        true
    }

    pub fn map(&self) -> &map::BrickMap {
        &self.map
    }

    pub fn voxel_count(&self) -> usize {
        self.map.voxel_count()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn fill_box(&mut self, min: UVec3, max: UVec3, material: MaterialID, mode: map::FillMode) {
        let events = self.map.fill_box(min, max, material, mode);
        for event in events {
            self.apply_event(event);
        }
    }
    pub(crate) fn delta(&mut self) -> &mut CellDelta {
        &mut self.delta
    }

    pub fn snapshot(&self) -> CellSnapshot {
        let density = self.map.density();
        // Physical slots, not the occupied count: after removals a live brick
        // can sit at a slot index >= active_brick_count, and restore expects
        // brick words in slot order (grid words reference slot indices).
        let brick_count = self.map.physical_brick_count();
        let bricks = self
            .map
            .get_brick(sns_helper::prelude::Range::new(0, brick_count));
        let material = if bricks.is_empty() {
            0
        } else {
            self.map
                .get_material(sns_helper::prelude::Range::new(0, 1))
                .first()
                .copied()
                .unwrap_or(0)
        };
        CellSnapshot {
            density_words: density.words().to_vec(),
            index_words: self.map.index_words().to_vec(),

            brick_words: bricks
                .iter()
                .flat_map(|brick| {
                    bytemuck::bytes_of(brick)
                        .chunks_exact(4)
                        .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
                })
                .collect(),
            material,
        }
    }

    pub fn from_snapshot(snapshot: &CellSnapshot) -> Self {
        let mut cell = Self::default();
        let ranges = cell.map.restore_parts(
            &snapshot.density_words,
            &snapshot.index_words,
            &snapshot.brick_words,
            snapshot.material,
        );
        cell.delta
            .register_range(StorageType::Indices, 0, INDEX_WORDS_PER_CELL);
        cell.delta
            .register_range(StorageType::Density, 0, DENSITY_WORDS_PER_CELL);
        if ranges.brick_count > 0 {
            cell.delta
                .register_range(StorageType::Brick, 0, ranges.brick_count);
            cell.delta
                .register_range(StorageType::Material, 0, ranges.material_count);
        }
        cell
    }
}

pub(super) struct CellSlot {
    key: super::CellKey,
    state: CellState,
    cell: BrickHubCell,
}

impl CellSlot {
    pub fn key(&self) -> super::CellKey {
        self.key
    }
    pub fn begin_eviction(&mut self) {
        self.state = CellState::Evicting;
    }
    pub fn get_resident(&self) -> bool {
        self.state == CellState::Resident
    }
    pub fn cell(&mut self) -> &mut BrickHubCell {
        &mut self.cell
    }
    pub fn cell_ref(&self) -> &BrickHubCell {
        &self.cell
    }

    pub(crate) fn new(key: super::CellKey, resident: bool, cell: BrickHubCell) -> Self {
        Self {
            key,
            state: if resident {
                CellState::Resident
            } else {
                CellState::Evicting
            },
            cell,
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum CellState {
    Resident,
    Evicting,
}

#[derive(Clone)]
pub struct CellHandle {
    key: super::CellKey,
    slot: Arc<Mutex<CellSlot>>,
    dirty: Arc<AtomicBool>,
}

impl CellHandle {
    pub fn id(&self) -> IVec3 {
        self.key.id
    }

    pub fn key(&self) -> CellKey {
        self.key
    }

    pub fn sample_noise<K, T>(&self, noise: &NoiseSampler<T>, kind: K, seed: i32) -> SampledNoise3d
    where
        K: NoiseKind3d,
        T: Noise3d<K>,
    {
        let _ = kind;
        let pos = self.key.id.as_vec3();
        noise.sample_vec3::<K>(pos, UVec3::splat(DENSITY_CORNERS_PER_AXIS as u32), seed)
    }

    pub fn with_mut<R>(
        &self,
        edit: impl FnOnce(&mut BrickHubCell) -> R,
    ) -> Result<R, CellAccessError> {
        let mut slot = self
            .slot
            .lock()
            .map_err(|_| CellAccessError::Poisoned(self.key.id))?;
        if slot.state != CellState::Resident {
            return Err(CellAccessError::Inactive(self.key.id));
        }
        let result = edit(&mut slot.cell);
        self.dirty.store(true, Ordering::Release);
        Ok(result)
    }

    pub fn voxel_count(&self) -> Result<usize, CellAccessError> {
        self.with(|cell| cell.voxel_count())
    }

    pub fn is_empty(&self) -> Result<bool, CellAccessError> {
        self.with(|cell| cell.is_empty())
    }

    pub fn with<R>(&self, read: impl FnOnce(&BrickHubCell) -> R) -> Result<R, CellAccessError> {
        let slot = self
            .slot
            .lock()
            .map_err(|_| CellAccessError::Poisoned(self.key.id))?;
        if slot.state != CellState::Resident {
            return Err(CellAccessError::Inactive(self.key.id));
        }
        Ok(read(&slot.cell))
    }

    pub(crate) fn new(key: CellKey, slot: Arc<Mutex<CellSlot>>, dirty: Arc<AtomicBool>) -> Self {
        Self { key, slot, dirty }
    }
}

/// Identifies one admission lifetime at a spatial coordinate.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CellKey {
    pub id: IVec3,
    pub generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GenerationToken {
    id: IVec3,
    epoch: u64,
}

impl GenerationToken {
    pub fn id(self) -> IVec3 {
        self.id
    }
    pub fn epoch(self) -> u64 {
        self.epoch
    }

    pub(crate) fn new(id: IVec3, epoch: u64) -> Self {
        Self { id, epoch }
    }
}

pub struct GeneratedCell {
    token: GenerationToken,
    cell: BrickHubCell,
    /// Pre-computed residency ring (clipmap level) for this cell's section,
    /// computed on the generation worker using the view section that was current
    /// when generation started. `None` means the section is outside residency.
    /// The commit phase uses this instead of re-classifying under the mutex.
    ring: Option<u8>,
}

impl GeneratedCell {
    pub fn new(token: GenerationToken, cell: BrickHubCell, ring: Option<u8>) -> Self {
        Self { token, cell, ring }
    }
    /// Ticket identifying the generation job that produced this cell.
    pub fn token(&self) -> &GenerationToken {
        &self.token
    }

    pub fn cell_ref(&self) -> &BrickHubCell {
        &self.cell
    }

    pub(crate) fn cell(self) -> BrickHubCell {
        self.cell
    }

    /// Pre-computed residency ring, if the section was inside residency when
    /// generation started. `None` means outside residency.
    pub fn ring(&self) -> Option<u8> {
        self.ring
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeneratedCellStatus {
    Committed,
    /// A regeneration result replaced a resident cell's contents in place
    /// (see `BrickHub::commit_regenerated_cell`).
    Replaced,
    EvictionPending,
    Stale,
    OutsideResidency,
    AlreadyResident,
    RejectedByResidency,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeneratedCellResult {
    pub id: IVec3,
    pub status: GeneratedCellStatus,
}

#[cfg(test)]
mod material_band_tests {
    use super::*;
    use crate::cpu::material::{color_index, solid_material};
    use crate::sources::{CellHeightfield, ComposeOp, DensityComposer, Heightfield};
    use sns_helper::prelude::NoiseSettings;

    /// Same heightfield construction as the demo terrain in `src/terrain.rs`
    /// (renderer crate): seed, scale, base and lattice step must match so the
    /// fixture exercises the real world's terrain shape.
    fn fixture_heightfield() -> Heightfield {
        Heightfield::new(
            NoiseSettings::new(0.05, 2, 0.5, 2.0),
            0 as i32,
            31.5 * 12.0,
            20.0,
            2,
        )
    }

    /// CPU replica of the deferred terrain's per-vertex material resolution:
    /// `terrain_voxel_material` + `block_material_probe` + `voxel_packed_material`
    /// in `assets/shaders/share.wesl` (iso branch). Probes the eight corners of
    /// the unit cube at `floor(local - 0.001)` (dx innermost, then dy, then dz,
    /// matching the shader's loop nesting) and returns the first *occupied*
    /// corner's packed material. Occupied grass (packed 0) must win over deeper
    /// corners: packed 0 is a valid reference, not "unoccupied" — the shader
    /// distinguishes that with its MATERIAL_UNSET sentinel.
    fn probe_iso_fragment(cell: &BrickHubCell, local: Vec3) -> u16 {
        let base = (local - Vec3::splat(0.001))
            .floor()
            .clamp(Vec3::ZERO, Vec3::splat((CELL_SIZE - 2) as f32));
        let base = UVec3::new(base.x as u32, base.y as u32, base.z as u32);
        for dz in 0..2u32 {
            for dy in 0..2u32 {
                for dx in 0..2u32 {
                    let corner = base + UVec3::new(dx, dy, dz);
                    if cell.map.voxel_is_occupied(corner) {
                        return cell.map.voxel_material(corner).unwrap_or(0);
                    }
                }
            }
        }
        0
    }

    /// Every visible iso surface fragment must shade with the surface (grass)
    /// material: the fragment sits at depth 0 of the depth-banded materials,
    /// and its probe cube always contains the fragment's own column just below
    /// the surface. Regression for the dirt-patch bug on iso slopes.
    #[test]
    fn iso_surface_fragments_probe_surface_material() {
        let heightfield = fixture_heightfield();
        let grass = solid_material(0).unwrap();
        let dirt = solid_material(1).unwrap();
        let stone = solid_material(2).unwrap();
        let grass_depth = 3u32; // renderer's TERRAIN_GRASS_DEPTH
        let bands = [(grass_depth, grass), (12, dirt), (u32::MAX, stone)];

        let mut steep_columns = 0usize;
        let mut failures: Vec<String> = Vec::new();

        for cell_id in [
            IVec3::new(0, 0, 0),
            IVec3::new(1, 0, 0),
            IVec3::new(2, 0, 2),
        ] {
            let cell_base = cell_id.as_vec3() * CELL_SIZE as f32;
            let composer = DensityComposer::new().with_source(
                CellHeightfield::new(heightfield.clone(), cell_id),
                ComposeOp::Union,
                0.0,
            );
            let mut cell = BrickHubCell::default();
            cell.from_density(
                |corner| composer.sample_cell(cell_id, corner),
                grass,
                DensityClassifyOptions::none(0.0),
            );
            cell.assign_material_bands(cell_id, &heightfield, &bands);

            for x in 1..CELL_SIZE - 1 {
                for z in 1..CELL_SIZE - 1 {
                    // Aligned with density corners: voxels and marching-cubes
                    // vertices live at integer local coordinates, so the
                    // surface height above column (x, z) is the heightfield at
                    // the integer point (a +0.5 "voxel center" offset places
                    // synthetic vertices underground on steep terrain).
                    let world_x = cell_base.x + x as f32;
                    let world_z = cell_base.z + z as f32;
                    let surface_local = heightfield.height_at(world_x, world_z) - cell_base.y;
                    if !(2.0..(CELL_SIZE - 2) as f32).contains(&surface_local) {
                        continue;
                    }
                    let neighbor_drop = (heightfield.height_at(world_x + 1.0, world_z)
                        - heightfield.height_at(world_x, world_z))
                    .abs()
                    .max(
                        (heightfield.height_at(world_x, world_z + 1.0)
                            - heightfield.height_at(world_x, world_z))
                        .abs(),
                    );
                    // A column is only diagnostic when the surface drops fast
                    // enough for neighbouring probe corners to reach the dirt
                    // band (depth >= grass depth).
                    let is_steep = neighbor_drop >= grass_depth as f32;
                    if is_steep {
                        steep_columns += 1;
                    }
                    // Probe the three real marching-cubes vertex types around
                    // this column: y-edge (x, z exact), x-edge (y, z exact,
                    // crossing between this column and the next), z-edge. Two
                    // of the three coordinates are exact integers, which makes
                    // the shader's floor(local - 0.001) shift the probe cube a
                    // full voxel behind on those axes — the case fractional
                    // fragment samples never exercise. Plus one fractional
                    // fragment position off the surface.
                    let mut positions = vec![Vec3::new(x as f32, surface_local, z as f32)];
                    let next_x = heightfield.height_at(world_x + 1.0, world_z);
                    let next_z = heightfield.height_at(world_x, world_z + 1.0);
                    let x_edge_lo = surface_local.min(next_x - cell_base.y).ceil() as i32;
                    let x_edge_hi = surface_local.max(next_x - cell_base.y).floor() as i32;
                    for edge_y in x_edge_lo..=x_edge_hi {
                        positions.push(Vec3::new(x as f32 + 0.5, edge_y as f32, z as f32));
                    }
                    let z_edge_lo = surface_local.min(next_z - cell_base.y).ceil() as i32;
                    let z_edge_hi = surface_local.max(next_z - cell_base.y).floor() as i32;
                    for edge_y in z_edge_lo..=z_edge_hi {
                        positions.push(Vec3::new(x as f32, edge_y as f32, z as f32 + 0.5));
                    }
                    positions.push(Vec3::new(x as f32 + 0.3, surface_local, z as f32 + 0.7));
                    for local in positions {
                        let material = probe_iso_fragment(&cell, local);
                        if color_index(material) != 0 {
                            failures.push(format!(
                                "cell {cell_id} local {local}: probed color {} (packed {material:#06x}), expected grass",
                                color_index(material)
                            ));
                        }
                    }
                }
            }
        }

        assert!(
            steep_columns > 0,
            "fixture lost its steep terrain; the test no longer exercises the slope case"
        );
        assert!(
            failures.is_empty(),
            "{} surface fragment(s) on steep terrain probed a non-surface material, first few: {:#?}",
            failures.len(),
            &failures[..failures.len().min(8)]
        );
    }
}
