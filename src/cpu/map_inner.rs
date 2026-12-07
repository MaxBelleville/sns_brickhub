use super::material;
use crate::{
    brick::{Brick, BrickStatusGrid},
    consts::{BRICK_SIZE, BRICKS_PER_BRICKMAP, MaterialID, VOXELS_PER_BRICK},
    cpu::{
        density::DensityField,
        index::{IndexGrid, IndexKind},
    },
    flip_y_vec, voxel_to_index,
};

use super::map::BrickEditEvent;
use bevy_math::UVec3;
use smallvec::SmallVec;
use sns_helper::prelude::LinearAllocator;
pub struct BrickMapStorage {
    pub(super) bricks: LinearAllocator<Brick>,
    pub(super) materials: material::MaterialAllocator,
    pub(super) density: DensityField,
}

impl Default for BrickMapStorage {
    fn default() -> Self {
        let brick_capacity = BRICKS_PER_BRICKMAP;
        let bricks = LinearAllocator::new(brick_capacity);

        let materials = material::MaterialAllocator::new((brick_capacity + 1) * VOXELS_PER_BRICK);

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
        brick_idx: usize,
        events: &mut SmallVec<[BrickEditEvent; 4]>,
    ) {
        let brick = self.bricks.get_mut(brick_idx);

        if brick.get_raw_index().is_unset() {
            let base = self.materials.alloc_next_block();
            brick.set_start_index::<K>(base);
            events.push(BrickEditEvent::MaterialBlockAllocated { base });
        }
    }

    pub fn add_brick_occupancy(&mut self, brick_idx: usize, voxel: UVec3, voxel_index: usize) {
        let brick = self.bricks.get_mut(brick_idx);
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

    pub fn get_voxel(&self, brick_idx: usize, voxel_index: usize) -> usize {
        let brick = self.bricks.get(brick_idx);
        brick.get_raw_index().value() as usize + voxel_index
    }

    pub fn brick(&self, from: usize, to: usize) -> &[Brick] {
        self.bricks.slice_range(from, to)
    }

    pub(crate) fn material(&self, from: usize, to: usize) -> &[MaterialID] {
        self.materials.slice_bucket(from, to)
    }

    pub(crate) fn material_id(&self, idx: usize) -> Option<u16> {
        self.materials.get_material_id(idx)
    }

    pub(crate) fn allocate(&mut self) -> (usize, u32) {
        let brick_index = self.bricks.allocate(Brick::default());
        let material_base = self.materials.alloc_next_block();
        (brick_index, material_base)
    }

    pub(crate) fn start_idx<T: IndexKind>(&mut self, brick_idx: usize, mat_base: u32) {
        self.bricks
            .get_mut(brick_idx)
            .set_start_index::<T>(mat_base);
    }

    pub(crate) fn fill<T: IndexKind>(&mut self, brick_idx: usize, mat_base: u32) {
        self.bricks.get_mut(brick_idx).fill_solid::<T>(mat_base);
    }

    pub(crate) fn write_mat(&mut self, index: usize, material: u16) {
        self.materials.write_material_id(index, material);
    }

    pub(crate) fn voxel_occ(&mut self, brick_idx: usize, voxel: UVec3, voxel_index: usize) {
        self.bricks
            .get_mut(brick_idx)
            .set_voxel_occupied(voxel, voxel_index);
    }

    pub(crate) fn brick_empty(&self, brick_idx: usize) -> bool {
        self.bricks.get(brick_idx).is_empty()
    }
}

pub struct BrickIndexGrid {
    pub(super) index: IndexGrid,
    pub(super) status: BrickStatusGrid,
}

impl Default for BrickIndexGrid {
    fn default() -> Self {
        let brick_capacity = BRICKS_PER_BRICKMAP;
        let index = IndexGrid::default();
        let status = BrickStatusGrid::new(brick_capacity);
        Self { index, status }
    }
}

#[derive(Clone, Copy)]
pub struct PackedVoxelAddress {
    pub(super) brick_coord: UVec3,
    pub(super) local_voxel: UVec3,
    pub(super) voxel_index: usize,
}
impl PackedVoxelAddress {
    pub fn new(voxel: UVec3) -> Self {
        let flipped = flip_y_vec(voxel, (BRICK_SIZE * BRICK_SIZE) as u32);
        let local_voxel = flipped % BRICK_SIZE as u32;
        PackedVoxelAddress {
            brick_coord: flipped / BRICK_SIZE as u32,
            local_voxel,
            voxel_index: voxel_to_index(local_voxel, UVec3::splat(BRICK_SIZE as u32)) as usize,
        }
    }
}
