use crate::consts::{
    BRICK_FLAG_MASK, BRICK_INDEX_ENCODING_BIAS, BRICKMAP_SIZE, BRICKS_PER_BRICKMAP,
    EMPTY_BRICK_INDEX, FILL_CLASS_WORDS_PER_CELL, INDEX_WORDS_PER_CELL,
};
use bevy_math::*;
use bytemuck::{self, Pod, Zeroable};
use std::marker::PhantomData;

#[repr(C)]
pub struct IndexGrid {
    indices: [u32; INDEX_WORDS_PER_CELL],
}

impl Default for IndexGrid {
    fn default() -> Self {
        Self {
            indices: [0; INDEX_WORDS_PER_CELL],
        }
    }
}

impl IndexGrid {
    pub fn index(coord: UVec3) -> usize {
        let cell_size = BRICKMAP_SIZE as u32;
        (coord.x + coord.y * cell_size + coord.z * cell_size * cell_size) as usize
    }

    fn fill_class_index(coord: UVec3) -> usize {
        BRICKS_PER_BRICKMAP + Self::index(coord) / 16
    }

    pub fn get(&self, coord: UVec3) -> Option<u32> {
        let v = self.indices[Self::index(coord)];

        if v == EMPTY_BRICK_INDEX {
            None
        } else {
            Some(v - BRICK_INDEX_ENCODING_BIAS)
        }
    }

    pub fn set(&mut self, coord: UVec3, brick_idx: u32) {
        self.indices[Self::index(coord)] = brick_idx
            .checked_add(BRICK_INDEX_ENCODING_BIAS)
            .expect("brick index cannot use the empty sentinel");
    }

    pub fn clear(&mut self, coord: UVec3) {
        self.indices[Self::index(coord)] = EMPTY_BRICK_INDEX;
    }

    pub fn set_fill_class(&mut self, coord: UVec3, class: u32) {
        debug_assert!(class < 4);
        let word = Self::fill_class_index(coord);
        let shift = (Self::index(coord) % 16) * 2;
        self.indices[word] = (self.indices[word] & !(0b11 << shift)) | (class << shift);
    }

    fn flag_index(coord: UVec3) -> usize {
        BRICKS_PER_BRICKMAP + FILL_CLASS_WORDS_PER_CELL + Self::index(coord) / 32
    }

    pub fn brick_flags(&self, coord: UVec3) -> u32 {
        let word = self.indices[Self::flag_index(coord)];
        (word >> (Self::index(coord) % 32)) & BRICK_FLAG_MASK
    }

    pub fn set_brick_flags(&mut self, coord: UVec3, flags: u32) {
        let word = Self::flag_index(coord);
        let shift = Self::index(coord) % 32;
        self.indices[word] = (self.indices[word] & !(BRICK_FLAG_MASK << shift))
            | ((flags & BRICK_FLAG_MASK) << shift);
    }

    pub fn slice_range(&self, from: usize, to: usize) -> &[u32] {
        &self.indices[from..to]
    }

    pub(crate) fn words(&self) -> &[u32] {
        &self.indices
    }

    pub(crate) fn fill_from_words(&mut self, words: &[u32]) {
        assert_eq!(words.len(), INDEX_WORDS_PER_CELL);
        self.indices.copy_from_slice(words);
    }
}

#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct RawIndex(pub u32);

impl RawIndex {
    pub fn is_lod(&self) -> bool {
        self.0 & 0x8000_0000 != 0
    }
    pub fn is_unset(&self) -> bool {
        self.0 == 0
    }
    pub fn value(&self) -> u32 {
        self.0 & 0x7FFF_FFFF
    }
}

pub trait IndexKind: Copy + 'static {
    const FLAG: u32;
}

#[derive(Copy, Clone, Default, Debug, PartialEq, Eq)]
pub struct VoxelKind;
impl IndexKind for VoxelKind {
    const FLAG: u32 = 0x0;
}

#[derive(Copy, Clone, Default, Debug, PartialEq, Eq)]
pub struct LodKind;
impl IndexKind for LodKind {
    const FLAG: u32 = 0x8000_0000;
}

#[repr(transparent)]
pub struct StartIndex<K: IndexKind> {
    pub raw: RawIndex,
    _marker: PhantomData<K>,
}

impl<K: IndexKind> StartIndex<K> {
    pub fn new(value: u32) -> Self {
        debug_assert!(value & 0x8000_0000 == 0, "Index value too large!");
        Self {
            raw: RawIndex((value & 0x7FFF_FFFF) | K::FLAG),
            _marker: PhantomData,
        }
    }
    pub fn get_raw(&self) -> RawIndex {
        self.raw
    }
}

pub const UNSET_RAW_INDEX: RawIndex = RawIndex(0);
