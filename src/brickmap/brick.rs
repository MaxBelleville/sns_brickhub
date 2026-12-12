use crate::brickmap::index_grid::{IndexKind, RawIndex, StartIndex, UNSET_RAW_INDEX};
use bevy_math::prelude::*;
use bytemuck;
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Brick {
    /// 1 bit per voxel (512 bits)
    occupancy: [u64; 8], // 8 * 64 = 512 bits
    lod_mask_4x4x4: u64,
    lod_mask_2x2x2: u8,
    lod_mask_1x1x1: u8,
    pub _pad: [u8; 2],

    raw_index: RawIndex,
}
impl Default for Brick {
    fn default() -> Self {
        Self {
            occupancy: [0; 8],
            lod_mask_4x4x4: 0,
            lod_mask_2x2x2: 0,
            lod_mask_1x1x1: 0,
            _pad: [0; 2],
            raw_index: UNSET_RAW_INDEX,
        }
    }
}

impl Brick {
    pub fn is_empty(&self) -> bool {
        self.occupancy.iter().all(|&m| m == 0)
    }
    pub fn test_occupancy(&self, word: usize, bit: usize) -> bool {
        (self.occupancy[word] & (1 << bit)) != 0
    }
    pub fn clear_occupancy(&mut self, word: usize, bit: usize) {
        self.occupancy[word] &= !(1 << bit);
    }
    pub fn occupied_voxel_count(&self) -> usize {
        self.occupancy
            .iter()
            .map(|&m| m.count_ones() as usize)
            .sum()
    }
    pub(crate) fn occupied_voxel_indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.occupancy
            .iter()
            .enumerate()
            .flat_map(|(word_index, word)| {
                let mut remaining = *word;
                std::iter::from_fn(move || {
                    if remaining == 0 {
                        return None;
                    }
                    let bit = remaining.trailing_zeros() as usize;
                    remaining &= remaining - 1;
                    Some(word_index * u64::BITS as usize + bit)
                })
            })
    }

    pub fn get_raw_index(&self) -> RawIndex {
        self.raw_index
    }

    /// Clears occupancy, LOD masks, and the material index for an in-place
    /// reclassify of this record (incremental density rebuild). The bucket
    /// allocation is untouched; callers reattach one via fill/start_idx.
    pub(crate) fn reset_occupancy(&mut self) {
        self.occupancy = [0; 8];
        self.lod_mask_4x4x4 = 0;
        self.lod_mask_2x2x2 = 0;
        self.lod_mask_1x1x1 = 0;
        self.raw_index = UNSET_RAW_INDEX;
    }

    pub fn set_start_index<K: IndexKind>(&mut self, start_index: u32) {
        self.raw_index = StartIndex::<K>::new(start_index).get_raw();
    }
    pub fn set_occupancy(&mut self, word: usize, mask: u64) {
        self.occupancy[word] |= mask;
    }

    pub(crate) fn set_voxel_occupied(&mut self, voxel: UVec3, voxel_index: usize) {
        let word = voxel_index >> 6;
        let bit = voxel_index & 63;
        self.set_occupancy(word, 1u64 << bit);
        self.set_lod(voxel);
    }

    pub fn fill_solid<K: IndexKind>(&mut self, mat_base: u32) {
        self.occupancy = [u64::MAX; 8];
        self.lod_mask_4x4x4 = u64::MAX;
        self.lod_mask_2x2x2 = u8::MAX;
        self.lod_mask_1x1x1 = 1;
        self.set_start_index::<K>(mat_base);
    }

    pub fn get_lod_4x4x4_idx(&self, coord: UVec3) -> usize {
        (coord.x as usize >> 1) + ((coord.y as usize >> 1) << 2) + ((coord.z as usize >> 1) << 4)
    }
    pub fn get_lod_2x2x2_idx(&self, coord: UVec3) -> usize {
        (coord.x as usize >> 2) + ((coord.y as usize >> 2) << 1) + ((coord.z as usize >> 2) << 2)
    }

    pub fn lod_mask_4x4x4(&self) -> u64 {
        self.lod_mask_4x4x4
    }

    pub fn lod_mask_2x2x2(&self) -> u8 {
        self.lod_mask_2x2x2
    }

    pub fn any_voxel_lod_4x4x4(&self, coord: UVec3) -> bool {
        let bx = (coord.x >> 1) << 1;
        let by = (coord.y >> 1) << 1;
        let bz = (coord.z >> 1) << 1;

        for z in bz..bz + 2 {
            for y in by..by + 2 {
                for x in bx..bx + 2 {
                    let idx = x + y * 8 + z * 64;
                    let word = (idx >> 6) as usize;
                    let bit = idx & 63;
                    if (self.occupancy[word] & (1u64 << bit)) != 0 {
                        return true;
                    }
                }
            }
        }
        false
    }
    pub fn any_voxel_2x2x2(&self, coord: UVec3) -> bool {
        let bx = (coord.x >> 2) << 2;
        let by = (coord.y >> 2) << 2;
        let bz = (coord.z >> 2) << 2;

        for z in bz..bz + 4 {
            for y in by..by + 4 {
                for x in bx..bx + 4 {
                    let idx = x + y * 8 + z * 64;
                    let word = (idx >> 6) as usize;
                    let bit = idx & 63;
                    if (self.occupancy[word] & (1u64 << bit)) != 0 {
                        return true;
                    }
                }
            }
        }
        false
    }

    pub fn set_lod(&mut self, coord: UVec3) {
        self.lod_mask_4x4x4 |= 1u64 << self.get_lod_4x4x4_idx(coord);
        self.lod_mask_2x2x2 |= 1u8 << self.get_lod_2x2x2_idx(coord);
        self.lod_mask_1x1x1 = 1;
    }

    pub fn clear_lod(&mut self, coord: UVec3) {
        if !self.any_voxel_lod_4x4x4(coord) {
            self.lod_mask_4x4x4 &= !(1u64 << self.get_lod_4x4x4_idx(coord));
            if self.lod_mask_4x4x4 == 0 {
                self.lod_mask_2x2x2 = 0;
                self.lod_mask_1x1x1 = 0;
            } else if !self.any_voxel_2x2x2(coord) {
                self.lod_mask_2x2x2 &= !(1u8 << self.get_lod_2x2x2_idx(coord));
                if self.lod_mask_2x2x2 == 0 {
                    self.lod_mask_1x1x1 = 0;
                }
            }
        }
    }
}

#[repr(transparent)]
#[derive(Clone, Copy, Default)]
pub struct BrickStatusMask {
    pub bits: u32,
}

impl BrickStatusMask {
    pub fn set_loaded(&mut self, bit: u8) {
        self.bits |= 1 << bit;
    }

    pub fn clear_loaded(&mut self, bit: u8) {
        self.bits &= !(1 << bit);
    }
}

#[derive(Clone, Default)]
pub struct BrickStatusGrid {
    /// 1 bit per brick
    masks: Vec<BrickStatusMask>, // each u32 = 32 bricks
}

impl BrickStatusGrid {
    pub fn new(brick_count: usize) -> Self {
        let mask_count = (brick_count + 31) / 32;
        Self {
            masks: vec![BrickStatusMask::default(); mask_count],
        }
    }

    pub fn set_active(&mut self, brick_idx: usize) {
        let word = brick_idx >> 5;
        let bit = brick_idx & 31;
        self.masks[word].set_loaded(bit as u8);
    }

    /// Inserts a set bit at `pos`, shifting bits at/after `pos` up by one
    /// (for a positional record insert at the same rank; bits past the last
    /// valid slot must be zero, which holds while records ≤ capacity).
    pub fn insert_at(&mut self, pos: usize) {
        let word_idx = pos >> 5;
        let bit = (pos & 31) as u32;
        let low = self.masks[word_idx].bits & ((1u32 << bit) - 1);
        for i in (word_idx..self.masks.len()).rev() {
            let carry = if i > word_idx {
                (self.masks[i - 1].bits >> 31) & 1
            } else {
                0
            };
            self.masks[i].bits = (self.masks[i].bits << 1) | carry;
        }
        self.masks[word_idx].bits |= low;
        self.set_active(pos);
    }

    /// Removes the bit at `pos`, shifting higher bits down by one.
    pub fn remove_at(&mut self, pos: usize) {
        let word_idx = pos >> 5;
        let bit = (pos & 31) as u32;
        let low = self.masks[word_idx].bits & ((1u32 << bit) - 1);
        for i in word_idx..self.masks.len() {
            let carry = if i + 1 < self.masks.len() {
                (self.masks[i + 1].bits & 1) << 31
            } else {
                0
            };
            self.masks[i].bits = (self.masks[i].bits >> 1) | carry;
        }
        self.masks[word_idx].bits |= low;
        let last = self.masks.len() - 1;
        self.masks[last].clear_loaded(31);
    }
}
