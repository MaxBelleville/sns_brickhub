use bevy_math::*;
use smallvec::SmallVec;
use sns_helper::prelude::{LinearAllocator, Range};
use std::collections::HashSet;

use super::{index, material};
use crate::{
    brick::{Brick, BrickStatusGrid},
    consts::{
        BRICK_SIZE, BRICKMAP_SIZE, BRICKS_PER_BRICKMAP, BrickID, BrickIndex, CELL_SIZE,
        DENSITY_CORNERS_PER_AXIS, DENSITY_CORNERS_PER_CELL, DENSITY_UNSET, MATERIALS_PER_WORD,
        MaterialID, VOXELS_PER_BRICK,
    },
    cpu::density::{BrickFill, DensityClassifyOptions, DensityField, corner_position},
    cpu::index::{IndexGrid, IndexKind},
};

#[inline]
pub fn voxel_in_brick(voxel: BrickID) -> BrickIndex {
    let bx = voxel.x & (BRICK_SIZE as u32 - 1);
    let by = voxel.y & (BRICK_SIZE as u32 - 1);
    let bz = voxel.z & (BRICK_SIZE as u32 - 1);
    bx + BRICK_SIZE as u32 * by + BRICK_SIZE as u32 * BRICK_SIZE as u32 * bz
}
#[inline]
pub fn brick_index_to_voxel(index: BrickIndex) -> BrickID {
    let x = index % BRICKMAP_SIZE as u32;
    let y = (index / BRICKMAP_SIZE as u32) % BRICKMAP_SIZE as u32;
    let z = index / (BRICKMAP_SIZE * BRICKMAP_SIZE) as u32;
    UVec3::new(x, y, z)
}

#[inline]
fn inside_sign_row(corners: &[f32], start: usize, density_threshold: f32) -> u16 {
    let row = &corners[start..start + BRICK_SIZE as usize + 1];
    let mut mask = 0u16;
    for (bit, &value) in row.iter().enumerate() {
        mask |= u16::from(value <= density_threshold) << bit;
    }
    mask
}

#[inline]
fn brick_corner_min_max(corners: &[f32], base: UVec3, axis: usize, axis_sq: usize) -> (f32, f32) {
    let mut minimum = f32::MAX;
    let mut maximum = f32::MIN;
    for cz in 0..=BRICK_SIZE as u32 {
        let z_plane = axis_sq * (base.z + cz) as usize;
        for cy in 0..=BRICK_SIZE as u32 {
            let start = z_plane + axis * (base.y + cy) as usize + base.x as usize;
            let row = &corners[start..start + BRICK_SIZE as usize + 1];
            for &value in row {
                minimum = minimum.min(value);
                maximum = maximum.max(value);
            }
        }
    }
    (minimum, maximum)
}

pub struct BrickMapStorage {
    bricks: LinearAllocator<Brick>,
    materials: material::MaterialAllocator,
    density: DensityField,
}

impl Default for BrickMapStorage {
    fn default() -> Self {
        let brick_capacity = BRICKS_PER_BRICKMAP;
        let bricks = LinearAllocator::new(brick_capacity);
        // One block per brick, plus the reserved block 0 the allocator never
        // hands out (see MaterialAllocator::new).
        let materials =
            material::MaterialAllocator::new((brick_capacity + 1) * VOXELS_PER_BRICK);

        Self {
            bricks,
            materials,
            density: DensityField::default(),
        }
    }
}

impl BrickMapStorage {
    pub fn allocate_material<K: IndexKind>(
        &mut self,
        brick_index: usize,
        events: &mut SmallVec<[BrickEditEvent; 4]>,
    ) {
        let brick = self.bricks.get_mut(brick_index);
        if brick.get_raw_index().is_unset() {
            let base = self.materials.alloc_next_block();
            brick.set_start_index::<K>(base);
            events.push(BrickEditEvent::MaterialBlockAllocated { base });
        }
    }

    pub fn add_brick_occupancy(&mut self, brick_index: usize, voxel: UVec3, voxel_index: usize) {
        let brick = self.bricks.get_mut(brick_index);
        let word = voxel_index >> 6;
        let bit = voxel_index & 63;
        brick.set_occupancy(word, 1u64 << bit);
        brick.set_lod(voxel);
    }

    pub fn clear_brick_occupancy(
        &mut self,
        brick_index: usize,
        voxel_index: usize,
        voxel: UVec3,
    ) -> Option<bool> {
        let brick = self.bricks.get_mut(brick_index);
        let word = voxel_index >> 6;
        let bit = voxel_index & 63;
        if !brick.test_occupancy(word, bit) {
            return None; // already empty
        }
        let is_only_voxel = brick.occupied_voxel_count() == 1;
        brick.clear_occupancy(word, bit);
        brick.clear_lod(voxel);
        Some(is_only_voxel)
    }
    pub fn get_voxel(&self, brick_index: usize, voxel_index: usize) -> usize {
        let brick = self.bricks.get(brick_index);
        brick.get_raw_index().value() as usize + voxel_index
    }
}

pub struct BrickIndexGrid {
    index: IndexGrid,
    status: BrickStatusGrid,
}

impl Default for BrickIndexGrid {
    fn default() -> Self {
        let brick_capacity = BRICKS_PER_BRICKMAP;
        let index = IndexGrid::default();
        let status = BrickStatusGrid::new(brick_capacity);
        Self { index, status }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FillMode {
    Overwrite,
    EmptyOnly,
}

#[derive(Default)]
pub struct BrickMap {
    storage: BrickMapStorage,
    grid: BrickIndexGrid,
    active_bricks: u32,
}

impl BrickMap {
    pub fn active_brick_count(&self) -> u32 {
        self.active_bricks
    }

    pub fn voxel_count(&self) -> usize {
        let mut count = 0usize;
        for z in 0..BRICKMAP_SIZE as u32 {
            for y in 0..BRICKMAP_SIZE as u32 {
                for x in 0..BRICKMAP_SIZE as u32 {
                    let Some(brick_index) = self.grid.index.get(UVec3::new(x, y, z)) else {
                        continue;
                    };
                    let brick = self.storage.bricks.get(brick_index as usize);
                    count += brick.occupied_voxel_count() as usize;
                }
            }
        }
        count
    }

    pub fn is_empty(&self) -> bool {
        self.active_bricks == 0
    }

    pub fn local_bounds(&self) -> (UVec3, UVec3) {
        let mut min = UVec3::splat(u32::MAX);
        let mut max = UVec3::splat(0);
        let mut any = false;
        for bz in 0..BRICKMAP_SIZE as u32 {
            for by in 0..BRICKMAP_SIZE as u32 {
                for bx in 0..BRICKMAP_SIZE as u32 {
                    let Some(brick_index) = self.grid.index.get(UVec3::new(bx, by, bz)) else {
                        continue;
                    };
                    let brick = self.storage.bricks.get(brick_index as usize);
                    for voxel_index in 0..VOXELS_PER_BRICK {
                        if !brick.test_occupancy(voxel_index >> 6, voxel_index & 63) {
                            continue;
                        }
                        let lx = (voxel_index % BRICK_SIZE) as u32;
                        let ly = ((voxel_index / BRICK_SIZE) % BRICK_SIZE) as u32;
                        let lz = (voxel_index / (BRICK_SIZE * BRICK_SIZE)) as u32;
                        let vx = bx * BRICK_SIZE as u32 + lx;
                        let vy = by * BRICK_SIZE as u32 + ly;
                        let vz = bz * BRICK_SIZE as u32 + lz;
                        min = min.min(UVec3::new(vx, vy, vz));
                        max = max.max(UVec3::new(vx + 1, vy + 1, vz + 1));
                        any = true;
                    }
                }
            }
        }
        if !any {
            (UVec3::ZERO, UVec3::ZERO)
        } else {
            (min, max)
        }
    }

    pub fn fill_box(
        &mut self,
        min: UVec3,
        max: UVec3,
        material: MaterialID,
        mode: FillMode,
    ) -> Vec<BrickEditEvent> {
        // map is in same module; BrickEditEvent is in this module.
        let mut events = Vec::new();
        for z in min.z..max.z {
            for y in min.y..max.y {
                for x in min.x..max.x {
                    let voxel = UVec3::new(x, y, z);
                    if mode == FillMode::EmptyOnly && self.voxel_material(voxel).is_some() {
                        continue;
                    }
                    let ev = self.insert(voxel, material);
                    events.extend(ev);
                }
            }
        }
        events
    }

    pub fn get_brick(&self, range: Range<usize>) -> &[Brick] {
        self.storage.bricks.slice_range(range.start(), range.end())
    }
    pub fn get_material(&self, range: Range<usize>) -> &[MaterialID] {
        self.storage
            .materials
            .slice_bucket(range.start(), range.end())
    }

    /// Packs the 16-bit material references of an element range into u32 words
    /// (two references per word, little-endian halves) for the GPU materials
    /// buffer. The range is widened to whole-word boundaries; a half-word whose
    /// neighbour element lies outside the requested range is re-uploaded with
    /// its current CPU value, which is always safe (uploads are idempotent).
    /// Returns one word per `MATERIALS_PER_WORD` elements starting at
    /// `range.start / MATERIALS_PER_WORD`.
    pub fn get_material_words(&self, range: Range<usize>) -> Vec<u32> {
        let elements = self.storage.materials.slice_bucket(0, self.storage.materials.len());
        let first_word = range.start() / MATERIALS_PER_WORD;
        let last_word = range.end().div_ceil(MATERIALS_PER_WORD);
        let mut words = Vec::with_capacity(last_word.saturating_sub(first_word));
        for word in first_word..last_word {
            let low = elements
                .get(word * MATERIALS_PER_WORD)
                .copied()
                .unwrap_or(0) as u32;
            let high = elements
                .get(word * MATERIALS_PER_WORD + 1)
                .copied()
                .unwrap_or(0) as u32;
            words.push(low | (high << 16));
        }
        words
    }

    pub fn used_material_ids(&self) -> Vec<MaterialID> {
        let mut ids = HashSet::new();
        for z in 0..BRICKMAP_SIZE as u32 {
            for y in 0..BRICKMAP_SIZE as u32 {
                for x in 0..BRICKMAP_SIZE as u32 {
                    let Some(brick_index) = self.grid.index.get(UVec3::new(x, y, z)) else {
                        continue;
                    };
                    let brick = self.storage.bricks.get(brick_index as usize);
                    let material_base = brick.get_raw_index().value() as usize;
                    for voxel_index in 0..VOXELS_PER_BRICK {
                        if !brick.test_occupancy(voxel_index >> 6, voxel_index & 63) {
                            continue;
                        }
                        if let Some(material_id) = self
                            .storage
                            .materials
                            .get_material_id(material_base + voxel_index)
                        {
                            ids.insert(material_id);
                        }
                    }
                }
            }
        }
        let mut ids: Vec<_> = ids.into_iter().collect();
        ids.sort_unstable();
        ids
    }

    pub fn get_indices(&self, range: Range<usize>) -> &[u32] {
        self.grid.index.slice_range(range.start(), range.end())
    }

    pub(crate) fn index_words(&self) -> &[u32] {
        self.grid.index.words()
    }

    pub(crate) fn restore_parts(
        &mut self,
        density_words: &[u32],
        index_words: &[u32],
        brick_words: &[u32],
        material: MaterialID,
    ) -> MapBuildRanges {
        self.clear();
        self.storage.density.fill_from_words(density_words);
        self.grid.index.fill_from_words(index_words);
        let words_per_brick = std::mem::size_of::<Brick>() / 4;

        let bricks: Vec<Brick> = brick_words
            .chunks_exact(words_per_brick)
            .map(|chunk| {
                let mut bytes = [0u8; std::mem::size_of::<Brick>()];
                for (index, word) in chunk.iter().enumerate() {
                    bytes[index * 4..index * 4 + 4].copy_from_slice(&word.to_le_bytes());
                }
                bytemuck::pod_read_unaligned(&bytes)
            })
            .collect();

        for brick in &bricks {
            let index = self.storage.bricks.allocate(*brick);
            let base = self.storage.materials.alloc_next_block();
            self.storage
                .materials
                .fill_bucket_range(base as usize, VOXELS_PER_BRICK, material);
            self.grid.status.set_active(index);
        }

        self.active_bricks = bricks.len() as u32;
        MapBuildRanges {
            brick_count: bricks.len(),
            material_count: bricks.len() * VOXELS_PER_BRICK,
        }
    }

    pub fn density(&self) -> &DensityField {
        &self.storage.density
    }

    pub fn density_mut(&mut self) -> &mut DensityField {
        &mut self.storage.density
    }

    pub(crate) fn brick_fill(&self, raw_brick: UVec3) -> Option<BrickFill> {
        let word = BRICKS_PER_BRICKMAP + IndexGrid::index(raw_brick) / 16;
        let shift = (IndexGrid::index(raw_brick) % 16) * 2;
        let bits = (self.grid.index.slice_range(word, word + 1)[0] >> shift) & 0b11;
        BrickFill::from_bits(bits)
    }

    pub fn brick_flags(&self, raw_brick: UVec3) -> u32 {
        if raw_brick.x >= BRICKMAP_SIZE as u32
            || raw_brick.y >= BRICKMAP_SIZE as u32
            || raw_brick.z >= BRICKMAP_SIZE as u32
        {
            return 0;
        }
        self.grid.index.brick_flags(raw_brick)
    }

    pub fn set_brick_mesh_flag_box(&mut self, origin: UVec3, count: UVec3, flag: u32) -> usize {
        let mut updated = 0usize;
        for dx in 0..count.x {
            for dy in 0..count.y {
                for dz in 0..count.z {
                    let coord = UVec3::new(origin.x + dx, origin.y + dy, origin.z + dz);
                    if coord.x < BRICKMAP_SIZE as u32
                        && coord.y < BRICKMAP_SIZE as u32
                        && coord.z < BRICKMAP_SIZE as u32
                    {
                        self.grid.index.set_brick_flags(coord, flag);
                        updated += 1;
                    }
                }
            }
        }
        updated
    }

    pub fn voxel_is_occupied(&self, raw_voxel: UVec3) -> bool {
        if raw_voxel.x >= CELL_SIZE as u32
            || raw_voxel.y >= CELL_SIZE as u32
            || raw_voxel.z >= CELL_SIZE as u32
        {
            return false;
        }
        let local_packed = UVec3::new(
            raw_voxel.x,
            BRICK_SIZE as u32 - 1 - raw_voxel.y % BRICK_SIZE as u32,
            raw_voxel.z,
        );
        let coord = UVec3::new(
            raw_voxel.x / BRICK_SIZE as u32,
            (BRICKMAP_SIZE as u32 - 1) - raw_voxel.y / BRICK_SIZE as u32,
            raw_voxel.z / BRICK_SIZE as u32,
        );
        let Some(slot) = self.grid.index.get(coord) else {
            return false;
        };
        let brick = self.storage.bricks.get(slot as usize);
        let voxel_index = voxel_in_brick(local_packed) as usize;
        brick.test_occupancy(voxel_index >> 6, voxel_index & 63)
    }

    pub fn block_is_occupied(&self, raw_voxel: UVec3, stride: u32) -> bool {
        if raw_voxel.x >= CELL_SIZE as u32
            || raw_voxel.y >= CELL_SIZE as u32
            || raw_voxel.z >= CELL_SIZE as u32
        {
            return false;
        }
        let local_packed = UVec3::new(
            raw_voxel.x % BRICK_SIZE as u32,
            BRICK_SIZE as u32 - 1 - raw_voxel.y % BRICK_SIZE as u32,
            raw_voxel.z % BRICK_SIZE as u32,
        );
        let coord = UVec3::new(
            raw_voxel.x / BRICK_SIZE as u32,
            (BRICKMAP_SIZE as u32 - 1) - raw_voxel.y / BRICK_SIZE as u32,
            raw_voxel.z / BRICK_SIZE as u32,
        );
        let Some(slot) = self.grid.index.get(coord) else {
            return false;
        };
        let brick = self.storage.bricks.get(slot as usize);
        match stride {
            1 => {
                let voxel_index = voxel_in_brick(local_packed) as usize;
                brick.test_occupancy(voxel_index >> 6, voxel_index & 63)
            }
            2 => {
                let group = brick.get_lod_4x4x4_idx(local_packed);
                (brick.lod_mask_4x4x4() & (1u64 << group)) != 0
            }
            4 => {
                let group = brick.get_lod_2x2x2_idx(local_packed);
                (brick.lod_mask_2x2x2() & (1u8 << group)) != 0
            }

            _ => brick.lod_mask_2x2x2() != 0,
        }
    }

    pub fn brick_slot(&self, raw_voxel: UVec3) -> Option<u32> {
        if raw_voxel.x >= CELL_SIZE as u32
            || raw_voxel.y >= CELL_SIZE as u32
            || raw_voxel.z >= CELL_SIZE as u32
        {
            return None;
        }
        let coord = UVec3::new(
            raw_voxel.x / BRICK_SIZE as u32,
            (BRICKMAP_SIZE as u32 - 1) - raw_voxel.y / BRICK_SIZE as u32,
            raw_voxel.z / BRICK_SIZE as u32,
        );
        self.grid.index.get(coord)
    }

    pub(crate) fn build_from_density(
        &mut self,
        mut sample: impl FnMut(UVec3) -> f32,
        material: MaterialID,
        options: DensityClassifyOptions,
    ) -> MapBuildRanges {
        self.clear();
        self.storage.density.fill_from_fn(&mut sample);
        self.classify_density(material, options)
    }

    pub(crate) fn rebuild_from_current_density(
        &mut self,
        material: MaterialID,
        options: DensityClassifyOptions,
    ) -> MapBuildRanges {
        let density_words = self.storage.density.words().to_vec();
        self.clear();
        self.storage.density.fill_from_words(&density_words);
        self.classify_density(material, options)
    }

    pub(crate) fn classify_density(
        &mut self,
        material: MaterialID,
        options: DensityClassifyOptions,
    ) -> MapBuildRanges {
        let axis = DENSITY_CORNERS_PER_AXIS;
        let axis_sq = axis * axis;
        let mut corners = vec![0.0f32; DENSITY_CORNERS_PER_CELL];
        for (index, value) in corners.iter_mut().enumerate() {
            *value = self.storage.density.corner_value(index);
        }

        let mut brick_count = 0usize;

        for raw_z in 0..BRICKMAP_SIZE as u32 {
            for raw_y in 0..BRICKMAP_SIZE as u32 {
                for raw_x in 0..BRICKMAP_SIZE as u32 {
                    let raw_coord = UVec3::new(raw_x, raw_y, raw_z);
                    let base = raw_coord * BRICK_SIZE as u32;

                    let (minimum, maximum) = brick_corner_min_max(&corners, base, axis, axis_sq);
                    let fill = BrickFill::from_density(minimum, maximum, options.density_threshold);
                    if fill == BrickFill::Empty {
                        continue;
                    }

                    let brick_index = self.storage.bricks.allocate(Brick::default());
                    let material_base = self.storage.materials.alloc_next_block();

                    if fill == BrickFill::Full {
                        self.storage
                            .bricks
                            .get_mut(brick_index)
                            .fill_solid::<index::VoxelKind>(material_base);
                        self.storage.materials.fill_bucket_range(
                            material_base as usize,
                            VOXELS_PER_BRICK,
                            material,
                        );
                    } else {
                        self.storage
                            .bricks
                            .get_mut(brick_index)
                            .set_start_index::<index::VoxelKind>(material_base);

                        for lz in 0..BRICK_SIZE as u32 {
                            let z0 = axis_sq * (base.z + lz) as usize;
                            let z1 = axis_sq * (base.z + lz + 1) as usize;
                            for ly in 0..BRICK_SIZE as u32 {
                                let row_base = axis * (base.y + ly) as usize + base.x as usize;
                                // The voxel's 8 corners span z planes lz, lz+1 and
                                // y rows ly, ly+1.
                                let wide = inside_sign_row(
                                    &corners,
                                    z0 + row_base,
                                    options.density_threshold,
                                ) | inside_sign_row(
                                    &corners,
                                    z0 + row_base + axis,
                                    options.density_threshold,
                                ) | inside_sign_row(
                                    &corners,
                                    z1 + row_base,
                                    options.density_threshold,
                                ) | inside_sign_row(
                                    &corners,
                                    z1 + row_base + axis,
                                    options.density_threshold,
                                );
                                let inside = (wide | (wide >> 1)) & 0x00FF;
                                if inside == 0 {
                                    continue;
                                }

                                let flipped_ly = BRICK_SIZE as u32 - 1 - ly;
                                for lx in 0..BRICK_SIZE as u32 {
                                    if inside & (1 << lx) == 0 {
                                        continue;
                                    }

                                    // Occupancy and material storage use flipped coordinates.
                                    let local_packed = UVec3::new(lx, flipped_ly, lz);
                                    let voxel_index = voxel_in_brick(local_packed) as usize;
                                    let brick = self.storage.bricks.get_mut(brick_index);
                                    brick.set_voxel_occupied(local_packed, voxel_index);
                                    self.storage.materials.write_material_id(
                                        material_base as usize + voxel_index,
                                        material,
                                    );
                                }
                            }
                        }
                    }
                    self.grid.index.set(
                        UVec3::new(raw_x, BRICKMAP_SIZE as u32 - 1 - raw_y, raw_z),
                        brick_index as u32,
                    );
                    self.grid.status.set_active(brick_index);
                    self.grid.index.set_fill_class(raw_coord, fill.bits());

                    if let Some(flag) = options.partial_brick_flag {
                        if fill == BrickFill::Partial {
                            self.grid.index.set_brick_flags(raw_coord, flag);
                        }
                    }
                    brick_count += 1;
                }
            }
        }

        self.active_bricks = brick_count as u32;
        MapBuildRanges {
            brick_count,
            material_count: brick_count * VOXELS_PER_BRICK,
        }
    }

    pub fn fill_solid(&mut self, material: MaterialID) {
        self.clear();
        for z in 0..BRICKMAP_SIZE as u32 {
            for y in 0..BRICKMAP_SIZE as u32 {
                for x in 0..BRICKMAP_SIZE as u32 {
                    let coord = UVec3::new(x, y, z);
                    let brick_index = self.storage.bricks.allocate(Brick::default());
                    let material_base = self.storage.materials.alloc_next_block();

                    self.storage
                        .bricks
                        .get_mut(brick_index)
                        .fill_solid::<index::VoxelKind>(material_base);

                    self.storage.materials.fill_bucket_range(
                        material_base as usize,
                        VOXELS_PER_BRICK,
                        material,
                    );
                    self.grid.index.set(coord, brick_index as u32);
                    self.grid.status.set_active(brick_index);
                }
            }
        }
        self.active_bricks = BRICKS_PER_BRICKMAP as u32;
    }

    pub(crate) fn build_from_sampler(
        &mut self,
        mut sample: impl FnMut(UVec3) -> Option<MaterialID>,
    ) -> MapBuildRanges {
        self.clear();

        for brick_z in 0..BRICKMAP_SIZE as u32 {
            for brick_y in 0..BRICKMAP_SIZE as u32 {
                for brick_x in 0..BRICKMAP_SIZE as u32 {
                    let brick_coord = UVec3::new(brick_x, brick_y, brick_z);
                    let mut samples = [None; VOXELS_PER_BRICK];
                    let mut occupied_count = 0;

                    for local_y in 0..BRICK_SIZE as u32 {
                        for local_z in 0..BRICK_SIZE as u32 {
                            for local_x in 0..BRICK_SIZE as u32 {
                                // Storage local (lx, ly, lz) in the slot row
                                // `7 - brick_y` is world voxel y
                                // `brick_y * 8 + (7 - ly)` — the same packed
                                // layout the GPU's `occupied()` reads.
                                let world_voxel = UVec3::new(
                                    brick_coord.x * BRICK_SIZE as u32 + local_x,
                                    brick_coord.y * BRICK_SIZE as u32
                                        + (BRICK_SIZE as u32 - 1 - local_y),
                                    brick_coord.z * BRICK_SIZE as u32 + local_z,
                                );
                                let voxel_index =
                                    voxel_in_brick(UVec3::new(local_x, local_y, local_z)) as usize;
                                let material = sample(world_voxel);
                                occupied_count += usize::from(material.is_some());
                                samples[voxel_index] = material;
                            }
                        }
                    }

                    if occupied_count == 0 {
                        continue;
                    }

                    let brick_index = self.storage.bricks.allocate(Brick::default());
                    let material_base = self.storage.materials.alloc_next_block();
                    let brick = self.storage.bricks.get_mut(brick_index);
                    if occupied_count == VOXELS_PER_BRICK {
                        brick.fill_solid::<index::VoxelKind>(material_base);
                    } else {
                        brick.set_start_index::<index::VoxelKind>(material_base);
                        for voxel_index in 0..VOXELS_PER_BRICK {
                            if samples[voxel_index].is_some() {
                                brick.set_voxel_occupied(
                                    brick_index_to_voxel(voxel_index as u32),
                                    voxel_index,
                                );
                            }
                        }
                    }

                    for (voxel_index, material) in samples.into_iter().enumerate() {
                        if let Some(material) = material {
                            self.storage
                                .materials
                                .write_material_id(material_base as usize + voxel_index, material);
                        }
                    }

                    // Slots are indexed in packed brick space: the GPU looks up
                    // world brick row `brick_y` at grid row `7 - brick_y`.
                    self.grid.index.set(
                        UVec3::new(
                            brick_x,
                            BRICKMAP_SIZE as u32 - 1 - brick_y,
                            brick_z,
                        ),
                        brick_index as u32,
                    );
                    self.grid.status.set_active(brick_index);
                    self.active_bricks += 1;
                }
            }
        }

        self.derive_blocky_density();
        MapBuildRanges {
            brick_count: self.active_bricks as usize,
            material_count: self.active_bricks as usize * VOXELS_PER_BRICK,
        }
    }

    /// Derives a blocky density field from stored occupancy so cells built through the
    /// occupancy API also render through the density baseline
    fn derive_blocky_density(&mut self) {
        let cell_max = (CELL_SIZE - 1) as u32;
        let corner_count = DENSITY_CORNERS_PER_CELL;
        let mut values = vec![DENSITY_UNSET; corner_count];
        for index in 0..corner_count {
            let corner = corner_position(index);
            let voxel_min = corner.saturating_add(UVec3::splat(1));
            let voxel_max = corner.min(UVec3::splat(cell_max));

            let mut occupied = false;
            for vz in voxel_min.z..=voxel_max.z {
                for vy in voxel_min.y..=voxel_max.y {
                    for vx in voxel_min.x..=voxel_max.x {
                        if self.voxel_is_occupied(UVec3::new(vx, vy, vz)) {
                            occupied = true;
                        }
                    }
                }
            }
            values[index] = if occupied { -1.0 } else { DENSITY_UNSET };
        }
        self.storage.density.fill_from_values(&values);

        let axis = DENSITY_CORNERS_PER_AXIS;
        let axis_sq = axis * axis;
        for raw_z in 0..BRICKMAP_SIZE as u32 {
            for raw_y in 0..BRICKMAP_SIZE as u32 {
                for raw_x in 0..BRICKMAP_SIZE as u32 {
                    let base = UVec3::new(raw_x, raw_y, raw_z) * BRICK_SIZE as u32;
                    let (minimum, maximum) = brick_corner_min_max(&values, base, axis, axis_sq);

                    let fill = BrickFill::from_density(minimum, maximum, 0.0);
                    self.grid
                        .index
                        .set_fill_class(UVec3::new(raw_x, raw_y, raw_z), fill.bits());
                }
            }
        }
    }

    pub fn insert(
        &mut self,
        voxel: BrickID,
        material: MaterialID,
    ) -> SmallVec<[BrickEditEvent; 4]> {
        let mut events = SmallVec::new();
        let flipped_voxel = self.flip_y(voxel);
        let brick_coord = flipped_voxel / BRICK_SIZE as u32;

        let (brick_index, _was_new) = self.get_or_alloc_brick(brick_coord, &mut events);

        let brick = self.storage.bricks.get_mut(brick_index);
        if brick.is_empty() {
            self.active_bricks += 1;
        }

        self.storage
            .allocate_material::<index::VoxelKind>(brick_index, &mut events);

        let voxel_index = voxel_in_brick(flipped_voxel) as usize;
        let local_voxel = flipped_voxel % BRICK_SIZE as u32;

        let voxel_offset = self.storage.get_voxel(brick_index, voxel_index);

        self.storage
            .materials
            .write_material_id(voxel_offset, material);

        events.push(BrickEditEvent::VoxelMaterialChanged {
            index: voxel_offset,
        });

        self.storage
            .add_brick_occupancy(brick_index, local_voxel, voxel_index);

        events
    }

    pub fn remove(&mut self, voxel: BrickID) -> SmallVec<[BrickEditEvent; 4]> {
        let mut events = SmallVec::new();
        let flipped_voxel = self.flip_y(voxel);

        let brick_coord = flipped_voxel / BRICK_SIZE as u32;
        let Some(brick_index) = self.grid.index.get(brick_coord).map(|index| index as usize) else {
            return events;
        };
        let local_voxel = flipped_voxel % BRICK_SIZE as u32;

        let brick = self.storage.bricks.get_mut(brick_index);
        let voxel_index = voxel_in_brick(flipped_voxel) as usize;

        let material_index = brick.get_raw_index().value() as usize + voxel_index;

        let Some(was_only_voxel) =
            self.storage
                .clear_brick_occupancy(brick_index, voxel_index, local_voxel)
        else {
            return events;
        };
        self.storage.materials.remove_bucket_index(material_index);
        events.push(BrickEditEvent::VoxelMaterialChanged {
            index: material_index,
        });

        if was_only_voxel {
            self.grid.index.clear(brick_coord);
            self.grid.status.set_inactive(brick_index);
            events.push(BrickEditEvent::BrickBecameEmpty { brick_index });
            self.active_bricks -= 1;
        }

        events
    }

    /// Material of a single voxel, addressed in world cell coordinates
    /// (y-up, the same space as `insert`/`remove`/`voxel_is_occupied` and the
    /// GPU's packed `(x, 63 - y, z)` occupancy layout).
    pub fn voxel_material(&self, voxel: BrickID) -> Option<MaterialID> {
        let flipped = self.flip_y(voxel);
        let brick_coord = flipped / BRICK_SIZE as u32;
        let slot = self.grid.index.get(brick_coord)? as usize;
        let local = flipped % BRICK_SIZE as u32;
        let voxel_index = voxel_in_brick(local) as usize;
        let brick = self.storage.bricks.get(slot);
        if !brick.test_occupancy(voxel_index >> 6, voxel_index & 63) {
            return None;
        }
        let offset = self.storage.get_voxel(slot, voxel_index);
        self.storage.materials.get_material_id(offset)
    }

    /// Writes the material of a single occupied voxel, addressed in world cell
    /// coordinates (y-up, matching `voxel_material`).
    pub fn set_voxel_material(&mut self, voxel: BrickID, material: MaterialID) -> Option<usize> {
        let flipped = self.flip_y(voxel);
        let brick_coord = flipped / BRICK_SIZE as u32;
        let slot = self.grid.index.get(brick_coord)? as usize;
        let local = flipped % BRICK_SIZE as u32;
        let voxel_index = voxel_in_brick(local) as usize;
        let brick = self.storage.bricks.get(slot);
        if !brick.test_occupancy(voxel_index >> 6, voxel_index & 63) {
            return None;
        }
        let offset = self.storage.get_voxel(slot, voxel_index);
        self.storage.materials.write_material_id(offset, material);
        Some(offset)
    }

    pub fn get_or_alloc_brick(
        &mut self,
        brick_coord: BrickID,
        events: &mut SmallVec<[BrickEditEvent; 4]>,
    ) -> (usize, bool) {
        match self.grid.index.get(brick_coord) {
            Some(idx) => (idx as usize, false),
            None => {
                let idx = self.storage.bricks.allocate(Brick::default());
                events.push(BrickEditEvent::BrickAllocated { brick_index: idx });
                self.grid.index.set(brick_coord, idx as u32);
                self.grid.status.set_active(idx);
                (idx, true)
            }
        }
    }

    pub fn clear(&mut self) {
        self.storage = BrickMapStorage::default();
        self.grid = BrickIndexGrid::default();
        self.active_bricks = 0;
    }

    fn flip_y(&self, voxel: BrickID) -> BrickID {
        let flipped_y = (BRICKMAP_SIZE * BRICK_SIZE) as u32 - 1 - voxel.y;
        UVec3::new(voxel.x, flipped_y, voxel.z)
    }
}

pub(crate) struct MapBuildRanges {
    pub(crate) brick_count: usize,
    pub(crate) material_count: usize,
}

pub enum BrickEditEvent {
    BrickAllocated { brick_index: usize },
    BrickBecameEmpty { brick_index: usize },
    MaterialBlockAllocated { base: u32 },
    VoxelMaterialChanged { index: usize },
}

#[inline]
pub fn oob_cell(point: IVec3) -> bool {
    point.x < 0
        || point.y < 0
        || point.z < 0
        || point.x >= CELL_SIZE as i32
        || point.y >= CELL_SIZE as i32
        || point.z >= CELL_SIZE as i32
}

#[inline]
pub fn past_cell_roof(point: IVec3) -> bool {
    point.x > CELL_SIZE as i32
        || point.y > CELL_SIZE as i32
        || point.z > CELL_SIZE as i32
}

#[inline]
pub fn clamp_to_cell(point: IVec3) -> UVec3 {
    UVec3::new(
        point.x.clamp(0, CELL_SIZE as i32 - 1) as u32,
        point.y.clamp(0, CELL_SIZE as i32 - 1) as u32,
        point.z.clamp(0, CELL_SIZE as i32 - 1) as u32,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    // Regression guard for the storage convention: occupancy and materials are
    // stored at the cell-flipped position ((CELL_SIZE-1-y) within the brick
    // grid), which is what `voxel_is_occupied`, the density classify path and
    // the GPU meshing compute all use for world-coordinate input.

    #[test]
    fn insert_world_coords_is_visible_to_gpu_convention_reads() {
        let mut map = BrickMap::default();
        // Partial brick, y%8 == 7: the mirrored-bit bug is invisible at y%8==0.
        let voxel = UVec3::new(15, 15, 15);
        map.insert(voxel, 5);

        assert!(map.voxel_is_occupied(voxel), "insert must land at the GPU-convention bit");
        assert_eq!(
            map.voxel_material(voxel),
            Some(5),
            "voxel_material must read the same bit insert wrote"
        );
    }

    #[test]
    fn voxel_material_roundtrips_across_a_brick_row() {
        let mut map = BrickMap::default();
        // Two voxels in the same world brick row with different y%8, so a
        // per-brick y-flip would swap their material slots.
        let low = UVec3::new(3, 9, 3);
        let high = UVec3::new(4, 14, 4);
        map.insert(low, 2);
        map.insert(high, 3);

        assert_eq!(map.voxel_material(low), Some(2));
        assert_eq!(map.voxel_material(high), Some(3));
    }

    #[test]
    fn remove_world_coords_clears_the_gpu_convention_bit() {
        let mut map = BrickMap::default();
        let voxel = UVec3::new(15, 15, 15);
        map.insert(voxel, 5);
        map.remove(voxel);

        assert!(!map.voxel_is_occupied(voxel));
        assert_eq!(map.voxel_material(voxel), None);
    }

    #[test]
    fn material_words_pack_two_references_per_word() {
        let mut map = BrickMap::default();
        // The first brick's material block starts at element 512 (block 0 is
        // reserved). Three voxels in that brick: flipped bits 242/243 share
        // one u32 word, bit 244 starts the next word.
        map.insert(UVec3::new(2, 9, 3), 0x2222);
        map.insert(UVec3::new(3, 9, 3), 0x1111);
        map.insert(UVec3::new(4, 9, 3), 0x3333);

        // Word 377 = elements 754|755, word 378 = element 756.
        let words = map.get_material_words(Range::new(754, 757));
        assert_eq!(words, vec![0x1111_2222, 0x0000_3333]);

        // Widening: a single-element range re-uploads its whole word.
        let words = map.get_material_words(Range::new(755, 756));
        assert_eq!(words, vec![0x1111_2222]);
    }
}
