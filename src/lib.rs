mod brickmap;
mod cell;
mod consts;
mod directory;
mod error;
mod generation;
mod material;
mod modifiers;
mod processors;
mod residency;
mod snapshot;

use bevy_math::{IVec2, IVec3, Vec3};
use cell::CellStore;
use material::MaterialPalette;
use processors::GpuStore;
use residency::{Section, section_of_cell};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use cell::{BrickHubCell, CellKey, CellTile, GenerationToken};

use crate::error::{BrickHubError, InvalidMaterialReference};

use sns_helper::prelude::{GpuCompletion, GpuDevice};

use consts::MaterialID;
use modifiers::{Edit, UndoFrame};
use processors::allocators::CellAllocation;
use processors::device::GpuBufferHandles;

pub mod prelude {
    pub use crate::brickmap::index_grid::LodKind;
    pub use crate::cell::{
        BrickHubCell, CellDirtyRanges, CellHandle, CellKey, CellSnapshot, CellTile, GeneratedCell,
        GeneratedCellResult, GeneratedCellStatus, GenerationToken,
    };
    pub use crate::consts::*;
    pub use crate::error::*;
    pub use crate::generation::density::{DensityClassifyOptions, DensityField};
    pub use crate::generation::sources::{
        CellHeightfield, ComposeOp, DensityComposer, DensitySource, Heightfield, NoiseCaves,
        box_sdf, sphere,
    };
    pub use crate::modifiers::{
        DensityEdit, Edit, EditReport, MissingRegion, VoxelBoxEdit, VoxelRemoveEdit, WorldEdit,
    };
    pub use crate::residency::{
        CLIPMAP_RINGS, ClipmapRing, SECTION_CELL_LAYERS, Section, SectionResidencyDecision,
        classify_ring, classify_section, section_cell, section_of_cell,
    };
    pub use crate::{
        BrickHub, FlushSnapshot, ResidencySnapshot, SectionGeneration, TileFillReport,
    };

    pub use crate::DEFAULT_PENDING_EDIT_LIMIT;
    pub use crate::brickmap::{BrickMap, FillMode};
    pub use crate::material::allocator::{
        MaterialKind, color_index, encode_material, material_kind, property_index, solid_material,
        voxel_mesh_flag, with_voxel_mesh_flag,
    };
    pub use crate::material::palette::{MaterialPalette, PaletteMaterials};
    pub use crate::modifiers::{DEFAULT_UNDO_LIMIT_BYTES, UndoReport};
    pub use crate::processors::allocators::CellAllocation;
    pub use crate::processors::cell_grid::{
        CellGridBounds, CellGridTable, CellState, serialize_cell_allocation,
        serialize_cell_allocations,
    };
    pub use crate::processors::device::{
        BufferGrowthSnapshot, GpuBufferHandles, buffer_growth_snapshot,
    };
    pub use crate::processors::scheduler::MigrationBuffer;
}

/// Default pending-edit journal bound, in (cell, edit) entries.
pub const DEFAULT_PENDING_EDIT_LIMIT: usize = 65_536;

#[derive(Clone, Debug)]
pub struct SectionGeneration {
    pub section: Section,
    pub tokens: Vec<GenerationToken>,
}

impl SectionGeneration {
    pub fn primary_token(&self) -> GenerationToken {
        self.tokens[0]
    }
}

/// One consistent residency snapshot (see [`BrickHub::residency_snapshot`]).
/// `tiles` is shared until the tile generation moves; `epoch` is the
/// residency generation the snapshot was taken at.
#[derive(Clone)]
pub struct ResidencySnapshot {
    pub epoch: u64,
    pub resident: std::collections::HashSet<IVec3>,
    pub tiles: std::sync::Arc<Vec<(IVec3, CellTile)>>,
}

/// One consistent post-flush snapshot (see [`BrickHub::flush_snapshot`]).
#[derive(Clone)]
pub struct FlushSnapshot {
    pub allocations: Vec<(IVec3, crate::processors::allocators::CellAllocation, u32)>,
    /// Order-independent fingerprint over `allocations` (seeded with the
    /// count; `mix_u64_entry` per entry). Consumers fold overlay state
    /// (directory states) into this value with the same step.
    pub allocations_fingerprint: u64,
    /// Shared tile enumeration (rebuilt inside the hub only when the
    /// tile generation moves; `Arc` identity is the cache key).
    pub tiles: std::sync::Arc<Vec<(IVec3, CellTile)>>,
    /// Current palette serialization (uploaded by the consumer when it
    /// differs from what it last uploaded).
    pub palette_bytes: Vec<u8>,
    pub handles: GpuBufferHandles,
}

/// Folds the allocation table into an order-independent fingerprint
/// (allocator map order must not perturb it). The per-entry hash layout
/// is the renderer's historical formula, moved verbatim so fingerprint
/// values are unchanged by the move behind the seam.
fn allocations_fingerprint(
    allocations: &[(IVec3, crate::processors::allocators::CellAllocation, u32)],
) -> u64 {
    // Canonical order first: the xor+add fold is not commutative under
    // carry, and allocator map iteration order varies between runs —
    // without this the fingerprint (and every cache keyed on it) would
    // spuriously miss on identical allocation tables.
    let mut ordered: Vec<&(IVec3, crate::processors::allocators::CellAllocation, u32)> =
        allocations.iter().collect();
    ordered.sort_by_key(|(id, _, _)| (id.x, id.y, id.z));
    let mut fingerprint: u64 = allocations.len() as u64;
    for (id, alloc, ordinal) in ordered {
        let entry_hash = (id.x as u64)
            .wrapping_add((id.y as u64) << 16)
            .wrapping_add((id.z as u64) << 32)
            .wrapping_mul(0x9e3779b97f4a7c15)
            ^ (alloc.get_brick().base() as u64).wrapping_mul(0xc2b2ae3d27d4eb4f)
            ^ (alloc.get_brick().count() as u64).wrapping_mul(0x165667919e3779f9)
            ^ (alloc.get_material().base() as u64).wrapping_mul(0x27d4eb2f165667c5)
            ^ (alloc.get_material().count() as u64).wrapping_mul(0x85ebca77c2b2ae63)
            ^ (*ordinal as u64).wrapping_mul(0xbf58476d1ce4e5b9);
        fingerprint = sns_helper::prelude::mix_u64_entry(fingerprint, entry_hash);
    }
    fingerprint
}

/// Outcome of [`BrickHub::fill_tiles`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TileFillReport {
    /// Cells whose directory slot now holds the tile.
    pub cells_tiled: u64,
    /// Resident cells evicted (and GPU-unloaded where completion was
    /// immediate) to make room for tiles.
    pub cells_evicted: u64,
    /// Cells still pending eviction completion (GPU work outstanding);
    /// their slots were left untouched and can be re-filled later.
    pub cells_deferred: u64,
}

#[derive(Default)]
pub struct BrickHub {
    cpu: CellStore,
    gpu: GpuStore,
    palette: MaterialPalette,
    allocations_dirty: bool,
    /// Extent (vertical stack) of each section admitted through the
    /// section APIs, so a residency-driven eviction can unload the whole
    /// column as issued instead of reconstructing it from the default
    /// layer count. Entries are dropped on unload.
    section_extents: HashMap<IVec2, Section>,
    no_density_sections: HashSet<IVec2>,
    external_residency: bool,
    /// Undo history (oldest at the front). See the `undo` module.
    undo_stack: VecDeque<UndoFrame>,
    redo_stack: Vec<UndoFrame>,
    /// Sum of frame bytes across both stacks.
    undo_bytes: usize,
    /// `None` = [`modifiers::undo::DEFAULT_UNDO_LIMIT_BYTES`]; `Some(0)` disables
    /// recording entirely.
    undo_limit_bytes: Option<usize>,
    /// Pending-edit journal: edits whose covered cells were not
    /// resident at apply time, queued FIFO (one entry per covered cell)
    /// and replayed on generation commit / regeneration / admission.
    /// Bounded by `pending_edit_limit` with oldest-first eviction.
    pending_edits: VecDeque<(IVec3, Arc<dyn Edit>)>,
    /// `None` = [`DEFAULT_PENDING_EDIT_LIMIT`]; `Some(0)` disables
    /// journaling (non-resident edits are dropped, as before).
    pending_edit_limit: Option<usize>,
}

impl BrickHub {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_external_residency(&mut self, external: bool) {
        self.external_residency = external;
    }

    pub fn external_residency(&self) -> bool {
        self.external_residency
    }

    pub fn set_gpu_density_enabled(&mut self, enabled: bool) {
        self.gpu.set_density_enabled(enabled);
        self.allocations_dirty = true;
    }

    /// Pre-reserves allocator capacity for `cells` cells sized at
    /// `bricks_per_cell` allocated brick slots each (plus one material
    /// bucket per slot), so the first flush creates buffers at full size
    /// instead of growing them mid-stream. Under-reserving is safe: buffer
    /// growth and per-cell allocation growth in flush cover the rest.
    pub fn reserve_gpu_capacity(
        &mut self,
        cells: usize,
        bricks_per_cell: usize,
        material_buckets_per_cell: usize,
        density_cells: usize,
    ) {
        self.gpu.reserve_cells(
            cells,
            bricks_per_cell,
            material_buckets_per_cell,
            density_cells,
        );
    }

    pub fn set_no_density_sections(&mut self, sections: HashSet<IVec2>) {
        self.no_density_sections = sections;
    }

    fn density_enabled_for(&self, id: IVec3) -> bool {
        self.gpu.density_enabled() && !self.no_density_sections.contains(&section_of_cell(id))
    }

    pub fn has_pending_uploads(&self) -> bool {
        self.cpu.has_pending_uploads()
    }

    pub fn has_pending_generation(&self, id: IVec3) -> bool {
        self.cpu.ledger.has_pending_generation(id)
    }

    /// Whether residency or GPU cell allocation ranges changed since last cleared.
    pub fn allocations_dirty(&self) -> bool {
        self.allocations_dirty
    }

    /// True if either uploads or cell allocations need GPU synchronization.
    pub fn is_dirty(&self) -> bool {
        self.has_pending_uploads() || self.allocations_dirty
    }

    /// Clears the allocations dirty flag after reading and serializing them.
    pub fn clear_allocations_dirty(&mut self) {
        self.allocations_dirty = false;
    }

    pub fn material_palette(&self) -> &MaterialPalette {
        &self.palette
    }

    pub fn material_palette_mut(&mut self) -> &mut MaterialPalette {
        &mut self.palette
    }

    pub fn validate_used_materials(&self) -> Result<Vec<InvalidMaterialReference>, BrickHubError> {
        Ok(self
            .cpu
            .used_material_ids()?
            .into_iter()
            .filter_map(|material| {
                self.palette
                    .validate_material(material)
                    .err()
                    .map(|reason| InvalidMaterialReference { material, reason })
            })
            .collect())
    }

    /// Fast path: returns `true` if any used material reference is invalid.
    pub fn has_invalid_materials(&self) -> Result<bool, BrickHubError> {
        Ok(self
            .cpu
            .used_material_ids()?
            .into_iter()
            .any(|material| self.palette.validate_material(material).is_err()))
    }

    /// Returns the handles current at the time of the call. Callers must fetch them again after grow op.
    pub fn gpu_buffer_handles(&self) -> Option<GpuBufferHandles> {
        self.gpu.buffer_handles()
    }

    /// Returns the current GPU ranges for a resident cell. Consumers should rebuild any dispatch after compaction.
    pub fn gpu_allocation(&self, id: IVec3) -> Option<CellAllocation> {
        self.cpu.cell_key(id)?;
        self.gpu.allocation(id)
    }

    /// Returns every global material ID referenced by an occupied voxel in a resident cell.
    pub fn used_material_ids(&self) -> Result<Vec<MaterialID>, BrickHubError> {
        self.cpu.used_material_ids()
    }

    /// Returns the current GPU allocation ranges for all resident cells,
    /// with each cell's stable descriptor ordinal (assigned at admission,
    /// freed on eviction — see `DeviceAllocator`).
    ///
    /// Computed as the allocator's own allocation map intersected with
    /// CPU directory residency, minus pending-eviction cells: no
    /// per-cell slot locks and no sort (~3.7k lock acquisitions were
    /// previously spent per call). The returned order is allocator map
    /// order and is **unspecified** — consumers must not depend on it
    /// (the renderer's allocations fingerprint is order-independent).
    /// A directory-resident cell with no GPU allocation yet (committed
    /// but not yet flushed/admitted, or quarantined) is skipped rather
    /// than erroring.
    pub fn gpu_cell_allocations(&self) -> Result<Vec<(IVec3, CellAllocation, u32)>, BrickHubError> {
        let pending_eviction: HashSet<IVec3> = self
            .cpu
            .ledger
            .pending_eviction_keys()
            .into_iter()
            .map(|key| key.id)
            .collect();
        let mut allocations = Vec::new();
        for (id, allocation) in self.gpu.allocated_cells() {
            if pending_eviction.contains(&id) || !self.cpu.directory.has_resident_slot(id) {
                continue;
            }
            let ordinal = self
                .gpu
                .ordinal(id)
                .ok_or(BrickHubError::MissingAllocation(id))?;
            allocations.push((id, allocation, ordinal));
        }
        Ok(allocations)
    }

    pub fn set_look_at(&mut self, look_at: Option<Vec3>) {
        self.cpu.set_look_at(look_at);
    }

    pub fn cell_key(&self, id: IVec3) -> Option<CellKey> {
        self.cpu.cell_key(id)
    }

    /// The uniform tile covering a cell, if its directory slot (or whole
    /// node region) holds one. Resident cells have no tile.
    pub fn cell_tile(&self, id: IVec3) -> Option<CellTile> {
        self.cpu.directory.tile_at(id)
    }

    /// Every tile-covered cell in the directory (see `cell_tile` for the
    /// per-cell query). Enumerated from the directory's occupied slots,
    /// so cost is proportional to tiled content, not bounding volume.
    pub fn tile_cells(&self) -> Vec<(IVec3, CellTile)> {
        self.cpu.directory.tile_cells()
    }

    /// Monotonic counter of tile-content changes (writes, root fills,
    /// supersedes on insert, removals). Consumers caching tile-derived
    /// state (e.g. the renderer's GPU directory states) key validity
    /// on this value: unchanged generation ⇒ cached state still exact.
    pub fn tile_generation(&self) -> u64 {
        self.cpu.directory.tile_generation()
    }

    /// True when at least one cell is resident (cheap emptiness probe
    /// that avoids listing and locking every resident cell).
    pub fn has_resident_cells(&self) -> bool {
        self.cpu.directory.has_any_resident()
    }

    /// Monotonic counter of directory-membership changes (resident
    /// inserts, eviction removals, tile writes/clears, root fills).
    /// Consumers reconcile residency snapshots only when this moves.
    pub fn residency_generation(&self) -> u64 {
        self.cpu.directory.residency_generation()
    }

    /// One consistent residency snapshot: resident cell ids (from the
    /// section index — no slot locks), the tile enumeration (shared
    /// `Arc` until the tile generation moves), and the residency epoch
    /// the snapshot was taken at. This is the single source of truth
    /// for "which cells exist"; consumers diff successive snapshots
    /// instead of mirroring residency by hand.
    pub fn residency_snapshot(&self) -> ResidencySnapshot {
        ResidencySnapshot {
            epoch: self.cpu.directory.residency_generation(),
            resident: self.cpu.resident_snapshot_ids(),
            tiles: self.cpu.directory.cached_tile_cells(),
        }
    }

    /// Clears every uniform tile slot in one x/z section column (any y),
    /// splitting root-uniform nodes as needed. Resident cells are never
    /// touched. Returns the number of tile cells cleared. Streams call
    /// this when a section leaves their hysteresis band so abandoned
    /// tiles do not accumulate in the directory (and in downstream
    /// bounding volumes derived from tile states).
    pub fn clear_tiles_for_section(&mut self, section: IVec2) -> usize {
        self.cpu.directory.clear_tiles_for_section(section)
    }

    /// Associates a submitted render/compute operation with every cell whose GPU allocation it references.
    pub fn track_gpu_use(
        &mut self,
        cells: &[CellKey],
        completion: Box<dyn GpuCompletion>,
    ) -> Result<(), BrickHubError> {
        if cells.is_empty() {
            completion.wait()?;
            return Ok(());
        }
        let validation = self.cpu.validate_gpu_uses(cells);
        self.gpu.track_gpu_use(cells, completion);
        validation
    }

    /// Flushes pending uploads and captures one consistent snapshot for
    /// table serialization: post-flush allocations (compaction/growth
    /// inside the flush may have re-based ranges), their order-independent
    /// fingerprint, the shared tile enumeration, the current palette
    /// bytes, and the GPU buffer handles — all read under this call (the
    /// caller still holds whatever lock serializes hub access, so the
    /// snapshot is atomic w.r.t. concurrent commits).
    ///
    /// On success the allocations-dirty flag is cleared (the snapshot
    /// covers everything flushed); on any error it stays set so the next
    /// call retries the whole capture. The fingerprint folds allocations
    /// only (seeded with the count, `mix_u64_entry` per entry over
    /// id/bases/counts/ordinal); consumers fold their own overlay state
    /// (e.g. coarse/in-flight directory states) into it.
    pub fn flush_snapshot(&mut self, gpu: &dyn GpuDevice) -> Result<FlushSnapshot, BrickHubError> {
        self.flush(gpu)?;
        let allocations = self.gpu_cell_allocations()?;
        let Some(handles) = self.gpu_buffer_handles() else {
            return Err(BrickHubError::Gpu(sns_helper::prelude::GpuError::Backend(
                "GPU buffers not yet created at flush snapshot".into(),
            )));
        };
        let snapshot = FlushSnapshot {
            allocations_fingerprint: allocations_fingerprint(&allocations),
            allocations,
            tiles: self.cpu.directory.cached_tile_cells(),
            palette_bytes: self.palette.to_le_bytes(),
            handles,
        };
        self.clear_allocations_dirty();
        Ok(snapshot)
    }

    /// Coordinates CPU snapshots with the GPU store while keeping the public API stable.
    pub fn flush(&mut self, gpu: &dyn GpuDevice) -> Result<(), BrickHubError> {
        let _span = tracing::info_span!("hub_flush").entered();
        self.gpu.ensure_capacity(gpu)?;
        let _snap_span = tracing::info_span!("hub_snapshot_uploads").entered();
        let snapshots = self.cpu.snapshot_uploads()?;
        drop(_snap_span);
        let outcome = self.gpu.flush_snapshots(snapshots, &self.cpu, gpu);
        let restore_error = self
            .cpu
            .restore_snapshot_ranges(&outcome.restore_snapshots)
            .err();
        match outcome.error.or(restore_error) {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// Compacts GPU allocations independently of ordinary delta flushing. Dirty CPU edits will upload in next flush.
    pub fn compact(&mut self, gpu: &dyn GpuDevice) -> Result<(), BrickHubError> {
        let result = self.gpu.compact(&self.cpu, gpu);
        self.allocations_dirty = true;
        result
    }
}

#[cfg(test)]
mod edit_tests {
    use super::*;
    use crate::cell::{GeneratedCell, GeneratedCellStatus};
    use crate::generation::density::DensityClassifyOptions;
    use crate::generation::sources::{CellHeightfield, ComposeOp, DensityComposer};
    use bevy_math::{IVec2, IVec3, UVec3};

    #[test]
    fn external_residency_does_not_auto_evict_when_ring_overflows() {
        let mut hub = BrickHub::new();
        hub.set_external_residency(true);
        let view = IVec2::ZERO;
        // More than ring 0's 49-section budget, plus a section outside CLIPMAP_RINGS.
        let mut sections: Vec<IVec2> = (-4..=4)
            .flat_map(|dx| (-4..=4).map(move |dz| IVec2::new(dx, dz)))
            .collect();
        sections.push(IVec2::new(30, 0));

        for section_id in &sections {
            let generation = hub
                .begin_section_generation(Section::new(*section_id), view, 0)
                .expect("generation starts");
            let ring = crate::residency::classify_section(*section_id, view, None);
            let res = hub.commit_generated_sections(
                [GeneratedCell::new(
                    generation.primary_token(),
                    BrickHubCell::default(),
                    ring,
                )],
                view,
                0,
            );
            assert_eq!(res[0].status, GeneratedCellStatus::Committed);
        }

        // Every committed section must still be resident (none silently evicted).
        for section_id in &sections {
            assert!(
                hub.cell_key(Section::new(*section_id).primary_cell())
                    .is_some(),
                "section {section_id:?} was unexpectedly evicted"
            );
        }
    }

    #[test]
    fn multi_layer_section_generation_commits_every_token_with_its_extent() {
        let mut hub = BrickHub::new();
        hub.set_external_residency(true);
        let view = IVec2::ZERO;
        // A variable-height column: three stacked cells not starting at y=0.
        let section = Section::with_layers(IVec2::new(2, -1), -1, 3);
        let generation = hub
            .begin_section_generation(section, view, 0)
            .expect("generation starts");
        assert_eq!(generation.tokens.len(), 3);
        let ring = crate::residency::classify_section(section.id, view, None);

        for token in &generation.tokens {
            let res = hub.commit_generated_sections(
                [GeneratedCell::new(*token, BrickHubCell::default(), ring)],
                view,
                0,
            );
            assert_eq!(res[0].status, GeneratedCellStatus::Committed);
        }

        // Every cell of the issued stack is resident, and the admitted
        // extent is the issued one (not the default layer count).
        for cell in section.cell_ids() {
            assert!(hub.cell_key(cell).is_some(), "cell {cell:?} not resident");
        }
        assert_eq!(hub.section_extents[&section.id], section);
    }

    #[test]
    fn edits_materialize_tile_cells_instead_of_reporting_missing() {
        use crate::material::allocator::solid_material;
        use crate::modifiers::{Edit, VoxelBoxEdit};
        use bevy_math::Vec3;

        let mut hub = BrickHub::new();
        hub.set_external_residency(true);
        let stone = solid_material(2).unwrap();
        let dirt = solid_material(1).unwrap();

        // A deep solid-tile cell under a resident band cell (same section,
        // the shape the stream writes), and an air-tile cell beside it.
        let solid_cell = IVec3::new(0, -1, 0);
        let air_cell = IVec3::new(1, 0, 0);
        hub.fill_tiles(solid_cell, solid_cell, CellTile::Solid(stone))
            .unwrap();
        hub.fill_tiles(air_cell, air_cell, CellTile::Air).unwrap();
        assert!(
            hub.get_or_admit_cell(IVec3::new(0, 0, 0), IVec3::ZERO, 0)
                .is_some()
        );

        // Region edit stamping dirt into the solid tile's bottom brick.
        let stamp = VoxelBoxEdit::new(
            Vec3::new(0.0, -64.0, 0.0),
            Vec3::new(7.0, -57.0, 7.0),
            dirt,
            0,
        );
        let report = hub
            .apply_edits(&[Arc::new(stamp) as Arc<dyn Edit>])
            .unwrap();
        assert_eq!(report.missing_count, 0, "tile cell must not report missing");
        assert!(report.touched.contains(&solid_cell));
        assert!(
            hub.cell_key(solid_cell).is_some(),
            "tile cell materialized resident"
        );
        let handle = hub.cpu.cell_handle(solid_cell).unwrap();
        // Stamped voxel reads dirt; untouched voxels read the tile's stone.
        assert_eq!(
            handle
                .with(|cell| cell.map().voxel_material(UVec3::new(0, 0, 0)))
                .unwrap(),
            Some(dirt)
        );
        assert_eq!(
            handle
                .with(|cell| cell.map().voxel_material(UVec3::new(0, 40, 0)))
                .unwrap(),
            Some(stone)
        );

        // Stamping into an air tile materializes an otherwise-empty cell.
        let stamp_air = VoxelBoxEdit::new(
            Vec3::new(64.0, 0.0, 0.0),
            Vec3::new(71.0, 7.0, 7.0),
            dirt,
            0,
        );
        let report = hub
            .apply_edits(&[Arc::new(stamp_air) as Arc<dyn Edit>])
            .unwrap();
        assert_eq!(report.missing_count, 0);
        let handle = hub.cpu.cell_handle(air_cell).unwrap();
        assert_eq!(
            handle
                .with(|cell| cell.map().voxel_material(UVec3::new(0, 0, 0)))
                .unwrap(),
            Some(dirt)
        );
        assert_eq!(
            handle
                .with(|cell| cell.map().voxel_material(UVec3::new(0, 40, 0)))
                .unwrap(),
            None,
            "air tile materializes empty outside the stamp"
        );
    }

    #[test]
    fn fill_tiles_auto_collapses_a_fully_uniform_node() {
        use crate::material::allocator::solid_material;

        let mut hub = BrickHub::new();
        hub.set_external_residency(true);
        let stone = solid_material(2).unwrap();
        // Fill node (0,0,0) one cell at a time: the last write must
        // collapse the node into a root uniform entry.
        for z in 0..16 {
            for y in 0..16 {
                for x in 0..16 {
                    let cell = IVec3::new(x, y, z);
                    hub.fill_tiles(cell, cell, CellTile::Solid(stone)).unwrap();
                }
            }
        }
        assert_eq!(
            hub.cell_tile(IVec3::new(15, 15, 15)),
            Some(CellTile::Solid(stone))
        );
        // Overwriting one cell splits the root entry again and leaves
        // its neighbours on the collapsed tile.
        hub.fill_tiles(IVec3::new(3, 3, 3), IVec3::new(3, 3, 3), CellTile::Air)
            .unwrap();
        assert_eq!(hub.cell_tile(IVec3::new(3, 3, 3)), Some(CellTile::Air));
        assert_eq!(
            hub.cell_tile(IVec3::new(4, 3, 3)),
            Some(CellTile::Solid(stone))
        );
    }

    fn commit_solid_cell(hub: &mut BrickHub, cell_id: IVec3, material: MaterialID) {
        let token = hub
            .begin_generation(cell_id, cell_id)
            .expect("generation starts");
        let ring = crate::residency::classify_ring(cell_id, cell_id, None);
        let results = hub.commit_generated_cells(
            [GeneratedCell::new(
                token,
                BrickHubCell::solid(material),
                ring,
            )],
            cell_id,
            0,
        );
        assert_eq!(results[0].status, GeneratedCellStatus::Committed);
    }

    fn voxel_at(hub: &BrickHub, cell: IVec3, voxel: UVec3) -> Option<MaterialID> {
        let handle = hub.cpu.cell_handle(cell)?;
        handle
            .with(|c| c.map().voxel_material(voxel))
            .ok()
            .flatten()
    }

    #[test]
    fn journaled_remove_replays_on_generation_commit_and_undoes() {
        use crate::material::allocator::solid_material;
        use crate::modifiers::{Edit, VoxelRemoveEdit};
        use bevy_math::Vec3;

        let mut hub = BrickHub::new();
        hub.set_external_residency(true);
        let stone = solid_material(2).unwrap();
        let cell = IVec3::ZERO;

        // Edit an ungenerated area: queued, not dropped.
        let remove = VoxelRemoveEdit::new(Vec3::ZERO, Vec3::splat(7.0));
        let report = hub
            .apply_edits(&[Arc::new(remove) as Arc<dyn Edit>])
            .unwrap();
        assert_eq!(report.journaled_count, 1);
        assert_eq!(report.missing_count, 1);
        assert_eq!(hub.pending_edit_count(), 1);

        // Generation lands the pristine solid cell; the journal replays.
        commit_solid_cell(&mut hub, cell, stone);
        assert_eq!(hub.pending_edit_count(), 0);
        assert_eq!(
            voxel_at(&hub, cell, UVec3::new(0, 0, 0)),
            None,
            "replayed removal"
        );
        assert_eq!(
            voxel_at(&hub, cell, UVec3::new(8, 8, 8)),
            Some(stone),
            "outside the removal box stays solid"
        );

        // Undo restores the pre-edit (pristine generated) state; redo replays.
        assert!(hub.undo().is_some());
        assert_eq!(voxel_at(&hub, cell, UVec3::new(0, 0, 0)), Some(stone));
        assert!(hub.redo().is_some());
        assert_eq!(voxel_at(&hub, cell, UVec3::new(0, 0, 0)), None);
    }

    #[test]
    fn journaled_edit_survives_eviction_and_regeneration() {
        use crate::material::allocator::solid_material;
        use crate::modifiers::{Edit, VoxelRemoveEdit};
        use bevy_math::Vec3;

        let mut hub = BrickHub::new();
        hub.set_external_residency(true);
        let stone = solid_material(2).unwrap();
        let cell = IVec3::ZERO;
        commit_solid_cell(&mut hub, cell, stone);
        assert_eq!(voxel_at(&hub, cell, UVec3::new(0, 0, 0)), Some(stone));

        hub.begin_evict(cell).unwrap();
        hub.process_evictions().unwrap();
        assert!(hub.cell_key(cell).is_none(), "cell evicted");

        let remove = VoxelRemoveEdit::new(Vec3::ZERO, Vec3::splat(7.0));
        let report = hub
            .apply_edits(&[Arc::new(remove) as Arc<dyn Edit>])
            .unwrap();
        assert_eq!(report.journaled_count, 1);

        commit_solid_cell(&mut hub, cell, stone);
        assert_eq!(voxel_at(&hub, cell, UVec3::new(0, 0, 0)), None);
        assert_eq!(voxel_at(&hub, cell, UVec3::new(8, 8, 8)), Some(stone));
    }

    #[test]
    fn snapshot_ranges_stay_in_bounds_after_removal_shrinks_bricks() {
        use crate::material::allocator::solid_material;

        let mut hub = BrickHub::new();
        hub.set_external_residency(true);
        let stone = solid_material(2).unwrap();
        let cell = IVec3::ZERO;
        commit_solid_cell(&mut hub, cell, stone);

        // Remove every voxel of several bricks before any flush: the
        // brick vec shrinks below the classify-time dirty range end.
        let handle = hub.cpu.cell_handle(cell).unwrap();
        handle
            .with_mut(|c| {
                for y in 0..24 {
                    for x in 0..24 {
                        for z in 0..8 {
                            c.remove(UVec3::new(x, y, z));
                        }
                    }
                }
            })
            .unwrap();

        let snapshots = hub.cpu.snapshot_uploads().unwrap();
        let snapshot = snapshots
            .iter()
            .find(|s| s.id == cell)
            .expect("cell has pending uploads");
        let (bricks_now, materials_now) = handle
            .with(|c| {
                (
                    c.map().physical_brick_count(),
                    c.map().material_element_count(),
                )
            })
            .unwrap();
        for range in &snapshot.ranges {
            // The flush upload slices by these ranges; they must have
            // been clamped to the shrunken vec lengths at snapshot time.
            match range.storage {
                crate::cell::delta::StorageType::Brick => {
                    assert!(
                        range.to <= bricks_now,
                        "brick range {}..{} out of bounds (len {bricks_now})",
                        range.from,
                        range.to
                    );
                }
                crate::cell::delta::StorageType::Material => {
                    assert!(
                        range.to <= materials_now,
                        "material range {}..{} out of bounds (len {materials_now})",
                        range.from,
                        range.to
                    );
                }
                _ => {}
            }
        }
    }

    #[test]
    fn journal_bound_evicts_oldest_first() {
        use crate::material::allocator::solid_material;
        use crate::modifiers::{Edit, VoxelRemoveEdit};
        use bevy_math::Vec3;

        let mut hub = BrickHub::new();
        hub.set_external_residency(true);
        hub.set_pending_edit_limit(2);
        let stone = solid_material(2).unwrap();

        let cells = [IVec3::ZERO, IVec3::new(5, 0, 0), IVec3::new(9, 0, 0)];
        for cell in cells {
            let x = cell.x as f32 * 64.0;
            let remove = VoxelRemoveEdit::new(Vec3::new(x, 0.0, 0.0), Vec3::new(x, 0.0, 0.0));
            let report = hub
                .apply_edits(&[Arc::new(remove) as Arc<dyn Edit>])
                .unwrap();
            assert_eq!(report.journaled_count, 1);
        }
        assert_eq!(hub.pending_edit_count(), 2, "bound holds at two entries");

        for cell in cells {
            commit_solid_cell(&mut hub, cell, stone);
        }
        // The oldest entry (first cell) was evicted: its voxel survives.
        assert_eq!(voxel_at(&hub, cells[0], UVec3::ZERO), Some(stone));
        assert_eq!(voxel_at(&hub, cells[1], UVec3::ZERO), None);
        assert_eq!(voxel_at(&hub, cells[2], UVec3::ZERO), None);
    }

    #[test]
    fn tile_cells_enumerates_directory_tiles() {
        use crate::material::allocator::solid_material;

        let mut hub = BrickHub::new();
        hub.set_external_residency(true);
        let stone = solid_material(2).unwrap();
        hub.fill_tiles(
            IVec3::new(1, 2, 3),
            IVec3::new(1, 2, 3),
            CellTile::Solid(stone),
        )
        .unwrap();
        hub.fill_tiles(IVec3::new(4, 0, 4), IVec3::new(4, 0, 4), CellTile::Air)
            .unwrap();
        // A whole root-uniform node expands to its 4096 cells.
        hub.fill_tiles(
            IVec3::new(16, 0, 16),
            IVec3::new(31, 15, 31),
            CellTile::Solid(stone),
        )
        .unwrap();
        // A resident cell in the same directory is not a tile.
        assert!(
            hub.get_or_admit_cell(IVec3::new(2, 2, 2), IVec3::ZERO, 0)
                .is_some()
        );

        let tiles = hub.tile_cells();
        assert!(tiles.contains(&(IVec3::new(1, 2, 3), CellTile::Solid(stone))));
        assert!(tiles.contains(&(IVec3::new(4, 0, 4), CellTile::Air)));
        assert!(tiles.contains(&(IVec3::new(31, 15, 31), CellTile::Solid(stone))));
        assert!(
            !tiles.iter().any(|(cell, _)| *cell == IVec3::new(2, 2, 2)),
            "resident cell must not appear as a tile"
        );
        assert_eq!(tiles.len(), 4096 + 2);
        assert!(hub.has_resident_cells());
    }

    /// Minimal in-memory `GpuDevice` for flush-path tests: mints handles,
    /// completes everything immediately, records nothing.
    #[derive(Clone, Default)]
    struct FakeDevice {
        next: std::sync::Arc<std::sync::atomic::AtomicU64>,
    }

    struct ImmediateCompletion;
    impl sns_helper::prelude::GpuCompletion for ImmediateCompletion {
        fn is_complete(&self) -> Result<bool, sns_helper::prelude::GpuError> {
            Ok(true)
        }
        fn wait(&self) -> Result<(), sns_helper::prelude::GpuError> {
            Ok(())
        }
    }

    impl sns_helper::prelude::GpuDevice for FakeDevice {
        fn create_buffer(
            &self,
            _size_bytes: usize,
            _usage: sns_helper::prelude::GpuBufferUsage,
        ) -> Result<sns_helper::prelude::GpuBufferHandle, sns_helper::prelude::GpuError> {
            let id = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            Ok(sns_helper::prelude::GpuBufferHandle::new(id))
        }

        fn destroy_buffer(
            &self,
            _handle: sns_helper::prelude::GpuBufferHandle,
        ) -> Result<(), sns_helper::prelude::GpuError> {
            Ok(())
        }

        fn upload_buffer(
            &self,
            _handle: sns_helper::prelude::GpuBufferHandle,
            _offset_bytes: usize,
            _data: &[u8],
        ) -> Result<Box<dyn sns_helper::prelude::GpuCompletion>, sns_helper::prelude::GpuError>
        {
            Ok(Box::new(ImmediateCompletion))
        }

        fn copy_buffer(
            &self,
            _src: sns_helper::prelude::GpuBufferHandle,
            _src_offset_bytes: usize,
            _dst: sns_helper::prelude::GpuBufferHandle,
            _dst_offset_bytes: usize,
            _size_bytes: usize,
        ) -> Result<Box<dyn sns_helper::prelude::GpuCompletion>, sns_helper::prelude::GpuError>
        {
            Ok(Box::new(ImmediateCompletion))
        }
    }

    #[test]
    fn flush_snapshot_captures_allocations_tiles_and_palette() {
        use crate::material::allocator::solid_material;
        use bevy_math::Vec4;

        let mut hub = BrickHub::new();
        hub.set_external_residency(true);
        let stone = solid_material(2).unwrap();
        let resident = IVec3::new(1, 0, 1);
        let tiled = IVec3::new(2, 0, 2);
        assert!(hub.get_or_admit_cell(resident, IVec3::ZERO, 0).is_some());
        hub.fill_tiles(tiled, tiled, CellTile::Solid(stone))
            .unwrap();

        let device = FakeDevice::default();
        let snap = hub.flush_snapshot(&device).expect("flush snapshot");
        assert_eq!(snap.allocations.len(), 1);
        assert_eq!(snap.allocations[0].0, resident);
        assert_eq!(
            snap.tiles.as_slice(),
            &[(tiled, CellTile::Solid(stone))][..]
        );
        assert!(!snap.palette_bytes.is_empty());
        assert!(!hub.allocations_dirty(), "snapshot clears the dirty flag");

        // Unchanged state: same fingerprint, same tiles Arc.
        let snap2 = hub.flush_snapshot(&device).expect("flush snapshot");
        assert_eq!(snap2.allocations_fingerprint, snap.allocations_fingerprint);
        assert!(std::sync::Arc::ptr_eq(&snap.tiles, &snap2.tiles));

        // A palette mutation changes palette_bytes but not the
        // allocations fingerprint.
        hub.material_palette_mut()
            .add_lambertian(Vec4::new(1.0, 0.0, 0.0, 1.0))
            .unwrap();
        let snap3 = hub.flush_snapshot(&device).expect("flush snapshot");
        assert_eq!(snap3.allocations_fingerprint, snap.allocations_fingerprint);
        assert_ne!(snap3.palette_bytes, snap.palette_bytes);
    }

    #[test]
    fn allocations_fingerprint_golden() {
        let mut hub = BrickHub::new();
        assert!(hub.get_or_admit_cell(IVec3::ZERO, IVec3::ZERO, 0).is_some());
        assert!(
            hub.get_or_admit_cell(IVec3::new(2, -1, 1), IVec3::ZERO, 0)
                .is_some()
        );
        let allocations = hub.gpu_cell_allocations().unwrap();
        let fingerprint = allocations_fingerprint(&allocations);
        // Golden pin: the entry-hash layout must not drift silently
        // (mesh origin-epoch caching trusts equality across frames).
        assert_eq!(fingerprint, 0x8724_27d0_b44e_ac04);
    }

    #[test]
    fn residency_snapshot_tracks_membership_and_clears_tiles() {
        use crate::material::allocator::solid_material;

        let mut hub = BrickHub::new();
        hub.set_external_residency(true);
        let stone = solid_material(2).unwrap();
        let resident = IVec3::new(2, 2, 2);
        let tiled = IVec3::new(5, 0, 5);

        let epoch0 = hub.residency_generation();
        let snap0 = hub.residency_snapshot();
        assert_eq!(snap0.epoch, epoch0);
        assert!(snap0.resident.is_empty());
        assert!(snap0.tiles.is_empty());
        // Cached tile Arc is shared while the tile generation is unchanged.
        assert!(std::sync::Arc::ptr_eq(
            &snap0.tiles,
            &hub.residency_snapshot().tiles
        ));

        assert!(hub.get_or_admit_cell(resident, IVec3::ZERO, 0).is_some());
        hub.fill_tiles(tiled, tiled, CellTile::Solid(stone))
            .unwrap();
        let snap1 = hub.residency_snapshot();
        assert!(snap1.epoch > epoch0);
        assert!(snap1.resident.contains(&resident));
        assert_eq!(
            snap1.tiles.as_slice(),
            &[(tiled, CellTile::Solid(stone))][..]
        );

        // Clearing the tile section removes the tile (resident cells and
        // their sections are untouched), bumps the epoch, and returns to
        // an empty tile set.
        let epoch_before_clear = hub.residency_generation();
        assert_eq!(hub.clear_tiles_for_section(IVec2::new(5, 5)), 1);
        assert_eq!(hub.cell_tile(tiled), None);
        let snap2 = hub.residency_snapshot();
        assert!(snap2.epoch > epoch_before_clear);
        assert!(snap2.tiles.is_empty());
        assert!(snap2.resident.contains(&resident));
        // Clearing again is a no-op.
        assert_eq!(hub.clear_tiles_for_section(IVec2::new(5, 5)), 0);
    }

    #[test]
    fn clear_tiles_for_section_splits_root_uniform() {
        use crate::material::allocator::solid_material;

        let mut hub = BrickHub::new();
        hub.set_external_residency(true);
        let stone = solid_material(2).unwrap();
        // Whole node (0,0,0) as one root uniform entry.
        hub.fill_tiles(
            IVec3::new(0, 0, 0),
            IVec3::new(15, 15, 15),
            CellTile::Solid(stone),
        )
        .unwrap();
        assert_eq!(
            hub.cell_tile(IVec3::new(3, 7, 3)),
            Some(CellTile::Solid(stone))
        );

        // Clearing one column splits the root entry; neighbours keep tiles.
        assert_eq!(hub.clear_tiles_for_section(IVec2::new(3, 3)), 16);
        assert_eq!(hub.cell_tile(IVec3::new(3, 0, 3)), None);
        assert_eq!(hub.cell_tile(IVec3::new(3, 15, 3)), None);
        assert_eq!(
            hub.cell_tile(IVec3::new(4, 7, 3)),
            Some(CellTile::Solid(stone))
        );
        assert_eq!(
            hub.cell_tile(IVec3::new(3, 7, 4)),
            Some(CellTile::Solid(stone))
        );
    }

    #[test]
    fn tile_generation_bumps_on_fill_and_supersede() {
        use crate::material::allocator::solid_material;

        let mut hub = BrickHub::new();
        hub.set_external_residency(true);
        let stone = solid_material(2).unwrap();
        let cell = IVec3::new(1, 0, 0);

        let before = hub.tile_generation();
        hub.fill_tiles(cell, cell, CellTile::Solid(stone)).unwrap();
        let after_fill = hub.tile_generation();
        assert!(after_fill > before, "fill_tiles bumps the tile generation");

        // Materializing the tile cell (insert supersedes the slot) bumps again.
        assert!(hub.get_or_admit_cell(cell, cell, 0).is_some());
        assert!(
            hub.tile_generation() > after_fill,
            "insert superseding a tile bumps the tile generation"
        );
    }

    #[test]
    fn edit_cell_reclassifies_density_after_a_post_hoc_edit() {
        let mut hub = BrickHub::new();
        let cell_id = IVec3::ZERO;
        let handle = hub.get_or_admit_cell(cell_id, cell_id, 0).unwrap();
        let field = crate::generation::sources::Heightfield::new(
            sns_helper::prelude::NoiseSettings::new(0.05, 2, 0.5, 2.0),
            1122,
            31.5 * 12.0,
            20.0,
            2,
        );
        handle
            .with_mut(|cell| {
                let composer = DensityComposer::new().with_source(
                    CellHeightfield::new(field, cell_id),
                    ComposeOp::Union,
                    0.0,
                );
                cell.from_density(
                    |corner| composer.sample_cell(cell_id, corner),
                    1,
                    DensityClassifyOptions::with_partial_brick_flag(0.0, 1),
                );
            })
            .unwrap();
        let before = handle.with(|cell| cell.map().active_brick_count()).unwrap();
        assert!(before > 0);

        // Fill the whole density field with "outside" values; the rebuild must
        // drop every brick.
        hub.edit_cell(
            cell_id,
            cell_id,
            |density| {
                for z in 0..=64 {
                    for y in 0..=64 {
                        for x in 0..=64 {
                            density.set_corner(UVec3::new(x, y, z), 1.0);
                        }
                    }
                }
            },
            1,
            DensityClassifyOptions::with_partial_brick_flag(0.0, 1),
        )
        .unwrap();
        assert_eq!(
            handle.with(|cell| cell.map().active_brick_count()).unwrap(),
            0
        );
    }
}
