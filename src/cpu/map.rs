use super::index;
use crate::{
    brick::Brick,
    consts::{
        BRICK_SIZE, BRICKMAP_SIZE, BRICKS_PER_BRICKMAP, CELL_SIZE, DENSITY_CORNERS_PER_AXIS,
        DENSITY_CORNERS_PER_CELL, DENSITY_UNSET, MATERIALS_PER_WORD, MaterialID, VOXELS_PER_BRICK,
    },
    cpu::{
        density::{BrickFill, DensityClassifyOptions, DensityField, corner_position},
        index::IndexGrid,
    },
};
use bevy_math::{IVec3, UVec3};
use smallvec::SmallVec;
use sns_helper::prelude::{
    Range, box_dim, flip_y, flip_y_vec, index_to_voxel, past_roof, voxel_to_index,
};
use std::collections::HashSet;

use super::map_inner::*;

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

        for index in 0..BRICKS_PER_BRICKMAP as u32 {
            let coord = index_to_voxel(index, UVec3::splat(BRICK_SIZE as u32));
            let Some(brick_index) = self.grid.index.get(coord) else {
                continue;
            };

            let brick = self.storage.bricks.get(brick_index as usize);
            count += brick.occupied_voxel_count() as usize;
        }
        count
    }

    pub fn is_empty(&self) -> bool {
        self.active_bricks == 0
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
        let dim = box_dim(min, max);
        for d in 0..dim.element_product() {
            let voxel = min + index_to_voxel(d, dim);

            if mode == FillMode::EmptyOnly && self.voxel_material(voxel).is_some() {
                continue;
            }
            let ev = self.insert(voxel, material);
            events.extend(ev);
        }
        events
    }

    pub fn get_brick(&self, range: Range<usize>) -> &[Brick] {
        self.storage.brick(range.start(), range.end())
    }

    pub fn get_material(&self, range: Range<usize>) -> &[MaterialID] {
        self.storage.material(range.start(), range.end())
    }

    pub fn get_material_words(&self, range: Range<usize>) -> Vec<u32> {
        let elements = self.storage.material(0, self.storage.materials.len());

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
        for index in 0..BRICKS_PER_BRICKMAP as u32 {
            let coord = index_to_voxel(index, UVec3::splat(BRICK_SIZE as u32));

            let Some(brick_index) = self.grid.index.get(coord) else {
                continue;
            };
            let brick = self.storage.bricks.get(brick_index as usize);
            let material_base = brick.get_raw_index().value() as usize;

            for voxel_index in brick.occupied_voxel_indices() {
                if let Some(material_id) = self.storage.material_id(material_base + voxel_index) {
                    ids.insert(material_id);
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
    #[allow(dead_code)]
    pub(crate) fn brick_fill(&self, raw_brick: UVec3) -> Option<BrickFill> {
        let word = BRICKS_PER_BRICKMAP + IndexGrid::index(raw_brick) / 16;
        let shift = (IndexGrid::index(raw_brick) % 16) * 2;
        let bits = (self.grid.index.slice_range(word, word + 1)[0] >> shift) & 0b11;
        BrickFill::from_bits(bits)
    }

    pub fn brick_flags(&self, raw_brick: UVec3) -> u32 {
        if past_roof(raw_brick.as_ivec3(), IVec3::splat(CELL_SIZE as i32 - 1)) {
            return 0;
        }
        self.grid.index.brick_flags(raw_brick)
    }

    pub fn set_brick_mesh_flag_box(&mut self, origin: UVec3, count: UVec3, flag: u32) -> usize {
        let mut updated = 0usize;
        for d in 0..count.element_product() {
            let dvec = index_to_voxel(d, count);
            let coord = UVec3::new(origin.x + dvec.x, origin.y + dvec.y, origin.z + dvec.z);

            if past_roof(coord.as_ivec3(), IVec3::splat(BRICKMAP_SIZE as i32)) {
                self.grid.index.set_brick_flags(coord, flag);
                updated += 1;
            }
        }
        updated
    }

    pub fn voxel_is_occupied(&self, raw_voxel: UVec3) -> bool {
        if past_roof(raw_voxel.as_ivec3(), IVec3::splat(CELL_SIZE as i32 - 1)) {
            return false;
        }
        let address = PackedVoxelAddress::new(raw_voxel);
        let Some(slot) = self.grid.index.get(address.brick_coord) else {
            return false;
        };

        let brick = self.storage.bricks.get(slot as usize);
        let voxel_index = address.voxel_index;
        brick.test_occupancy(voxel_index >> 6, voxel_index & 63)
    }

    pub fn block_is_occupied(&self, raw_voxel: UVec3, stride: u32) -> bool {
        if past_roof(raw_voxel.as_ivec3(), IVec3::splat(CELL_SIZE as i32 - 1)) {
            return false;
        }
        let address = PackedVoxelAddress::new(raw_voxel);
        let Some(slot) = self.grid.index.get(address.brick_coord) else {
            return false;
        };

        let brick = self.storage.bricks.get(slot as usize);

        match stride {
            1 => {
                let voxel_index = address.voxel_index;
                brick.test_occupancy(voxel_index >> 6, voxel_index & 63)
            }
            2 => {
                let group = brick.get_lod_4x4x4_idx(address.local_voxel);
                (brick.lod_mask_4x4x4() & (1u64 << group)) != 0
            }
            4 => {
                let group = brick.get_lod_2x2x2_idx(address.local_voxel);
                (brick.lod_mask_2x2x2() & (1u8 << group)) != 0
            }

            _ => brick.lod_mask_2x2x2() != 0,
        }
    }

    pub fn brick_slot(&self, raw_voxel: UVec3) -> Option<u32> {
        if past_roof(raw_voxel.as_ivec3(), IVec3::splat(CELL_SIZE as i32 - 1)) {
            return None;
        }

        self.grid
            .index
            .get(PackedVoxelAddress::new(raw_voxel).brick_coord)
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

        for raw_index in 0..BRICKS_PER_BRICKMAP as u32 {
            let raw_coord = index_to_voxel(raw_index, UVec3::splat(BRICKMAP_SIZE as u32));
            let base = raw_coord * BRICK_SIZE as u32;

            let (minimum, maximum) = brick_corner_min_max(&corners, base, axis, axis_sq);
            let fill = BrickFill::from_density(minimum, maximum, options.density_threshold);
            if fill == BrickFill::Empty {
                continue;
            }

            let (brick_idx, mat_base) = self.storage.allocate();

            if fill == BrickFill::Full {
                self.storage.fill::<index::VoxelKind>(brick_idx, mat_base);
                self.storage.materials.fill_bucket_range(
                    mat_base as usize,
                    VOXELS_PER_BRICK,
                    material,
                );
            } else {
                self.storage
                    .start_idx::<index::VoxelKind>(brick_idx, mat_base);

                for lz in 0..BRICK_SIZE as u32 {
                    let z0 = axis_sq * (base.z + lz) as usize;
                    let z1 = axis_sq * (base.z + lz + 1) as usize;
                    for ly in 0..BRICK_SIZE as u32 {
                        let row_base = axis * (base.y + ly) as usize + base.x as usize;
                        let wide =
                            inside_sign_row(&corners, z0 + row_base, options.density_threshold)
                                | inside_sign_row(
                                    &corners,
                                    z0 + row_base + axis,
                                    options.density_threshold,
                                )
                                | inside_sign_row(
                                    &corners,
                                    z1 + row_base,
                                    options.density_threshold,
                                )
                                | inside_sign_row(
                                    &corners,
                                    z1 + row_base + axis,
                                    options.density_threshold,
                                );
                        let inside = (wide | (wide >> 1)) & 0x00FF;
                        if inside == 0 {
                            continue;
                        }

                        let flipped_ly = flip_y(ly, BRICK_SIZE as u32);
                        for lx in 0..BRICK_SIZE as u32 {
                            if inside & (1 << lx) == 0 {
                                continue;
                            }

                            // Occupancy and material storage use flipped coordinates.
                            let local_packed = UVec3::new(lx, flipped_ly, lz);
                            let voxel_index =
                                voxel_to_index(local_packed, UVec3::splat(BRICK_SIZE as u32));

                            self.storage
                                .voxel_occ(brick_idx, local_packed, voxel_index as usize);
                            self.storage
                                .write_mat((mat_base + voxel_index) as usize, material);
                        }
                    }
                }
            }
            self.grid.index.set(
                flip_y_vec(raw_coord, BRICKMAP_SIZE as u32),
                brick_idx as u32,
            );
            self.grid.status.set_active(brick_idx);
            self.grid.index.set_fill_class(raw_coord, fill.bits());

            if let Some(flag) = options.partial_brick_flag {
                if fill == BrickFill::Partial {
                    self.grid.index.set_brick_flags(raw_coord, flag);
                }
            }
            brick_count += 1;
        }

        self.active_bricks = brick_count as u32;
        MapBuildRanges {
            brick_count,
            material_count: brick_count * VOXELS_PER_BRICK,
        }
    }

    pub fn fill_solid(&mut self, material: MaterialID) {
        self.clear();
        for index in 0..BRICKS_PER_BRICKMAP as u32 {
            let coord = index_to_voxel(index, UVec3::splat(BRICK_SIZE as u32));
            let (brick_idx, mat_base) = self.storage.allocate();

            self.storage.fill::<index::VoxelKind>(brick_idx, mat_base);

            self.storage
                .materials
                .fill_bucket_range(mat_base as usize, VOXELS_PER_BRICK, material);

            self.grid.index.set(coord, brick_idx as u32);
            self.grid.status.set_active(brick_idx);
        }
        self.active_bricks = BRICKS_PER_BRICKMAP as u32;
    }

    pub(crate) fn build_from_sampler(
        &mut self,
        mut sample: impl FnMut(UVec3) -> Option<MaterialID>,
    ) -> MapBuildRanges {
        self.clear();

        for brick_ordinal in 0..BRICKS_PER_BRICKMAP as u32 {
            let brick_coord = index_to_voxel(brick_ordinal, UVec3::splat(BRICK_SIZE as u32));
            let mut samples = [None; VOXELS_PER_BRICK];
            let mut occupied_count = 0;

            for local_idx in 0..BRICKS_PER_BRICKMAP as u32 {
                let local = index_to_voxel(local_idx, UVec3::splat(BRICK_SIZE as u32));
                // Storage local (lx, ly, lz) in the slot row; the
                // flipped y matches the packed layout read by the GPU.

                let world_voxel = brick_coord * UVec3::splat(BRICK_SIZE as u32)
                    + flip_y_vec(local, BRICK_SIZE as u32);

                let voxel_index = voxel_to_index(
                    UVec3::new(local.x, local.y, local.z),
                    UVec3::splat(BRICK_SIZE as u32),
                );

                let material = sample(world_voxel);
                occupied_count += usize::from(material.is_some());
                samples[voxel_index as usize] = material;
            }

            if occupied_count == 0 {
                continue;
            }

            let (brick_idx, mat_base) = self.storage.allocate();

            if occupied_count == VOXELS_PER_BRICK {
                self.storage.fill::<index::VoxelKind>(brick_idx, mat_base);
            } else {
                self.storage
                    .start_idx::<index::VoxelKind>(brick_idx, mat_base);

                for voxel_index in 0..VOXELS_PER_BRICK {
                    if samples[voxel_index].is_some() {
                        self.storage.voxel_occ(
                            brick_idx,
                            index_to_voxel(voxel_index as u32, UVec3::splat(BRICK_SIZE as u32)),
                            voxel_index,
                        );
                    }
                }
            }

            for (voxel_index, material) in samples.into_iter().enumerate() {
                if let Some(material) = material {
                    self.storage
                        .write_mat(mat_base as usize + voxel_index, material);
                }
            }

            // Slots are indexed in packed brick space: the GPU looks up
            // world brick row `y` at grid row `7 - y`.
            self.grid.index.set(
                flip_y_vec(brick_coord, BRICKMAP_SIZE as u32),
                brick_idx as u32,
            );
            self.grid.status.set_active(brick_idx);
            self.active_bricks += 1;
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
            let dim = box_dim(voxel_min, voxel_max);
            for v in 0..dim.element_product() {
                if self.voxel_is_occupied(voxel_min + index_to_voxel(v, dim)) {
                    occupied = true;
                }
            }
            values[index] = if occupied { -1.0 } else { DENSITY_UNSET };
        }
        self.storage.density.fill_from_values(&values);

        let axis = DENSITY_CORNERS_PER_AXIS;
        let axis_sq = axis * axis;

        for index in 0..BRICKS_PER_BRICKMAP as u32 {
            let coord = index_to_voxel(index, UVec3::splat(BRICK_SIZE as u32));
            let base = coord * BRICK_SIZE as u32;
            let (minimum, maximum) = brick_corner_min_max(&values, base, axis, axis_sq);

            let fill = BrickFill::from_density(minimum, maximum, 0.0);
            self.grid.index.set_fill_class(coord, fill.bits());
        }
    }

    pub fn insert(&mut self, voxel: UVec3, material: MaterialID) -> SmallVec<[BrickEditEvent; 4]> {
        let mut events = SmallVec::new();
        let address = PackedVoxelAddress::new(voxel);

        let (brick_idx, _was_new) = self.get_or_alloc_brick(address.brick_coord, &mut events);

        if self.storage.brick_empty(brick_idx) {
            self.active_bricks += 1;
        }

        self.storage
            .allocate_material::<index::VoxelKind>(brick_idx, &mut events);

        let voxel_offset = self.storage.get_voxel(brick_idx, address.voxel_index);

        self.storage.write_mat(voxel_offset, material);

        events.push(BrickEditEvent::VoxelMaterialChanged {
            index: voxel_offset,
        });

        self.storage
            .add_brick_occupancy(brick_idx, address.local_voxel, address.voxel_index);

        events
    }

    pub fn remove(&mut self, voxel: UVec3) -> SmallVec<[BrickEditEvent; 4]> {
        let mut events = SmallVec::new();
        let address = PackedVoxelAddress::new(voxel);

        let Some(brick_index) = self
            .grid
            .index
            .get(address.brick_coord)
            .map(|index| index as usize)
        else {
            return events;
        };

        let brick = self.storage.bricks.get_mut(brick_index);
        let material_index = brick.get_raw_index().value() as usize + address.voxel_index;

        let Some(was_only_voxel) = self.storage.clear_brick_occupancy(
            brick_index,
            address.voxel_index,
            address.local_voxel,
        ) else {
            return events;
        };

        self.storage.materials.remove_bucket_index(material_index);
        events.push(BrickEditEvent::VoxelMaterialChanged {
            index: material_index,
        });

        if was_only_voxel {
            self.grid.index.clear(address.brick_coord);
            self.grid.status.set_inactive(brick_index);
            events.push(BrickEditEvent::BrickBecameEmpty { brick_index });
            self.active_bricks -= 1;
        }

        events
    }

    pub fn voxel_material(&self, voxel: UVec3) -> Option<MaterialID> {
        let address = PackedVoxelAddress::new(voxel);
        let slot = self.grid.index.get(address.brick_coord)? as usize;
        let brick = self.storage.bricks.get(slot);

        if !brick.test_occupancy(address.voxel_index >> 6, address.voxel_index & 63) {
            return None;
        }

        let offset = self.storage.get_voxel(slot, address.voxel_index);
        self.storage.material_id(offset)
    }

    pub fn set_voxel_material(&mut self, voxel: UVec3, material: MaterialID) -> Option<usize> {
        let address = PackedVoxelAddress::new(voxel);
        let slot = self.grid.index.get(address.brick_coord)? as usize;
        let brick = self.storage.bricks.get(slot);

        if !brick.test_occupancy(address.voxel_index >> 6, address.voxel_index & 63) {
            return None;
        }

        let offset = self.storage.get_voxel(slot, address.voxel_index);
        self.storage.write_mat(offset, material);
        Some(offset)
    }

    pub fn get_or_alloc_brick(
        &mut self,
        brick_coord: UVec3,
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

        assert!(
            map.voxel_is_occupied(voxel),
            "insert must land at the GPU-convention bit"
        );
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

    #[test]
    fn used_material_ids_skips_removed_voxels() {
        let mut map = BrickMap::default();
        let retained = UVec3::new(2, 9, 3);
        let duplicate = UVec3::new(3, 9, 3);
        let removed = UVec3::new(10, 11, 12);
        map.insert(retained, 7);
        map.insert(duplicate, 7);
        map.insert(removed, 11);
        map.remove(removed);

        assert_eq!(map.used_material_ids(), vec![7]);
    }
}
