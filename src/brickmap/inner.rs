use crate::material::allocator as material;
use crate::{
    brickmap::brick::{Brick, BrickStatusGrid},
    brickmap::index_grid::{IndexGrid, IndexKind},
    consts::{BRICK_SIZE, BRICKS_PER_BRICKMAP, MaterialID, VOXELS_PER_BRICK},
    generation::density::DensityField,
};

use super::storage::BrickEditEvent;
use bevy_math::UVec3;
use smallvec::SmallVec;
use sns_helper::prelude::{flip_y_vec, voxel_to_index};
pub struct BrickMapStorage {
    /// Brick records in sector-major packed order: one record per occupied
    /// brick coord, at the rank its sector mask derives. Records are never
    /// shared between coords (material buckets are the shared layer).
    pub(super) bricks: Vec<Brick>,
    pub(super) materials: material::MaterialAllocator,
    pub(super) density: DensityField,
    /// Reference count per material bucket block (index = base /
    /// VOXELS_PER_BRICK; block 0 is the reserved placeholder). Buckets with
    /// refcount > 1 are shared between records and must be cloned before a
    /// divergent material write; refcount 0 blocks are orphans reclaimed by
    /// the intern pass's bucket compaction.
    pub(super) bucket_refs: Vec<u32>,
}

impl Default for BrickMapStorage {
    fn default() -> Self {
        let brick_capacity = BRICKS_PER_BRICKMAP;
        let bricks = Vec::with_capacity(brick_capacity);

        let materials = material::MaterialAllocator::new((brick_capacity + 1) * VOXELS_PER_BRICK);

        Self {
            bricks,
            materials,
            density: DensityField::default(),
            bucket_refs: vec![0],
        }
    }
}

impl BrickMapStorage {
    // Records are per-coord and never shared, so occupancy writes need no
    // clone; only material-bucket writes COW (at the BrickMap layer, by
    // refcount) before calling write_mat/copy paths here.
    pub fn add_brick_occupancy(&mut self, brick_idx: usize, voxel: UVec3, voxel_index: usize) {
        let brick = &mut self.bricks[brick_idx];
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
        let brick = &mut self.bricks[brick_index];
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

    pub(crate) fn voxel_occ(&mut self, brick_idx: usize, voxel: UVec3, voxel_index: usize) {
        self.bricks[brick_idx].set_voxel_occupied(voxel, voxel_index);
    }

    pub(crate) fn brick_empty(&self, brick_idx: usize) -> bool {
        self.bricks[brick_idx].is_empty()
    }

    pub fn get_voxel(&self, brick_idx: usize, voxel_index: usize) -> usize {
        let brick = &self.bricks[brick_idx];
        brick.get_raw_index().value() as usize + voxel_index
    }
    pub(crate) fn fill<T: IndexKind>(&mut self, brick_idx: usize, mat_base: u32) {
        self.bricks[brick_idx].fill_solid::<T>(mat_base);
    }
    pub fn brick(&self, from: usize, to: usize) -> &[Brick] {
        &self.bricks[from..to]
    }

    pub(crate) fn start_idx<T: IndexKind>(&mut self, brick_idx: usize, mat_base: u32) {
        self.bricks[brick_idx].set_start_index::<T>(mat_base);
    }

    /// Inserts a brick record at its sector rank `pos`, shifting following
    /// records up. Returns `pos`.
    pub(super) fn insert_brick(&mut self, pos: usize, brick: Brick) -> usize {
        self.bricks.insert(pos, brick);
        pos
    }

    /// Removes the brick record at rank `pos`, shifting following records down.
    pub(super) fn remove_brick(&mut self, pos: usize) -> Brick {
        self.bricks.remove(pos)
    }

    /// Allocates a fresh material bucket (refcount 1) and returns its base.
    pub(super) fn alloc_bucket(&mut self) -> u32 {
        let base = self.materials.alloc_next_block();
        let block = (base / VOXELS_PER_BRICK as u32) as usize;
        if self.bucket_refs.len() <= block {
            self.bucket_refs.resize(block + 1, 0);
        }
        self.bucket_refs[block] = 1;
        base
    }

    pub(super) fn bucket_refs(&self, base: u32) -> u32 {
        self.bucket_refs
            .get((base / VOXELS_PER_BRICK as u32) as usize)
            .copied()
            .unwrap_or(0)
    }

    pub(super) fn release_bucket_ref(&mut self, base: u32) {
        let block = (base / VOXELS_PER_BRICK as u32) as usize;
        if let Some(refs) = self.bucket_refs.get_mut(block) {
            *refs = refs.saturating_sub(1);
        }
    }

    pub fn allocate_material<K: IndexKind>(
        &mut self,
        brick_idx: usize,
        events: &mut SmallVec<[BrickEditEvent; 4]>,
    ) {
        if !self.bricks[brick_idx].get_raw_index().is_unset() {
            return;
        }
        let new_base = self.alloc_bucket();
        self.bricks[brick_idx].set_start_index::<K>(new_base);
        events.push(BrickEditEvent::MaterialBlockAllocated { base: new_base });
    }

    pub(crate) fn material(&self, from: usize, to: usize) -> &[MaterialID] {
        self.materials.slice_bucket(from, to)
    }

    pub(crate) fn material_id(&self, idx: usize) -> Option<u16> {
        self.materials.get_material_id(idx)
    }

    pub(crate) fn write_mat(&mut self, index: usize, material: u16) {
        self.materials.write_material_id(index, material);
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
