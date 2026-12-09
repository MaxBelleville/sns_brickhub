use crate::consts::{
    BRICK_FLAG_MASK, BRICKMAP_SIZE, FILL_CLASS_WORD_OFFSET, INDEX_WORDS_PER_CELL,
    SECTOR_MASK_WORD_OFFSET,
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
        FILL_CLASS_WORD_OFFSET + Self::index(coord) / 16
    }

    /// Slot of a packed brick coord: `bases[sector] + popcount(mask &
    /// below-bit)`, or `None` when the coord's sector-mask bit is clear.
    pub fn get(&self, coord: UVec3) -> Option<u32> {
        let sector = Self::sector_of(coord);
        let bit = Self::bit_in_sector(coord);
        let mask = self.sector_mask(sector);
        if (mask >> bit) & 1 == 0 {
            return None;
        }
        Some(self.indices[sector] + popcount_below(mask, bit))
    }

    /// Sector (0..8) of a packed brick coord: 2x2x2 blocks of 4x4x4 bricks.
    pub(crate) fn sector_of(coord: UVec3) -> usize {
        (coord.x >= 4) as usize
            | (((coord.y >= 4) as usize) << 1)
            | (((coord.z >= 4) as usize) << 2)
    }

    /// Bit position of a packed brick coord within its sector mask.
    pub(crate) fn bit_in_sector(coord: UVec3) -> u32 {
        (coord.x & 3) | ((coord.y & 3) << 2) | ((coord.z & 3) << 4)
    }

    /// Inverse of `sector_of`/`bit_in_sector`: the packed brick coord at a
    /// sector-local bit position. Builders iterate in this (sector-major)
    /// order so packed records append at their rank.
    pub(crate) fn sector_bit_coord(sector: u32, bit: u32) -> UVec3 {
        UVec3::new(
            ((sector & 1) << 2) + (bit & 3),
            (((sector >> 1) & 1) << 2) + ((bit >> 2) & 3),
            (((sector >> 2) & 1) << 2) + ((bit >> 4) & 3),
        )
    }

    /// Occupancy mask of one sector: bit `b` is set iff that brick coord is
    /// present. Presence lives only in the masks (there is no per-coord grid
    /// entry); bases are derived state recomputed from the masks.
    pub(crate) fn sector_mask(&self, sector: usize) -> u64 {
        debug_assert!(sector < 8);
        let lo = self.indices[SECTOR_MASK_WORD_OFFSET + sector * 2] as u64;
        let hi = self.indices[SECTOR_MASK_WORD_OFFSET + sector * 2 + 1] as u64;
        lo | (hi << 32)
    }

    fn set_mask_bit(&mut self, sector: usize, bit: u32, present: bool) {
        let word = SECTOR_MASK_WORD_OFFSET + sector * 2 + (bit >> 5) as usize;
        let mask = 1u32 << (bit & 31);
        if present {
            self.indices[word] |= mask;
        } else {
            self.indices[word] &= !mask;
        }
    }

    /// Marks a coord present and returns its rank (the slot the caller must
    /// insert the brick record at). Following sectors' bases increase by one.
    pub(crate) fn insert_presence(&mut self, coord: UVec3) -> u32 {
        debug_assert!(
            (self.sector_mask(Self::sector_of(coord)) >> Self::bit_in_sector(coord)) & 1 == 0,
            "coord already present"
        );
        let sector = Self::sector_of(coord);
        let bit = Self::bit_in_sector(coord);
        let rank = self.indices[sector] + popcount_below(self.sector_mask(sector), bit);
        self.set_mask_bit(sector, bit, true);
        for base in &mut self.indices[sector + 1..8] {
            *base += 1;
        }
        rank
    }

    /// Clears a present coord and returns its rank before removal (the slot
    /// the caller must remove the brick record from).
    pub(crate) fn clear_presence(&mut self, coord: UVec3) -> u32 {
        let sector = Self::sector_of(coord);
        let bit = Self::bit_in_sector(coord);
        debug_assert!(
            (self.sector_mask(sector) >> bit) & 1 == 1,
            "coord already absent"
        );
        let rank = self.indices[sector] + popcount_below(self.sector_mask(sector), bit);
        self.set_mask_bit(sector, bit, false);
        for base in &mut self.indices[sector + 1..8] {
            *base -= 1;
        }
        rank
    }

    /// Bases are derived from mask popcounts; rebuilt after bulk word loads
    /// (snapshots) so stored base words can never drift from the masks.
    fn recompute_bases(&mut self) {
        let mut acc = 0u32;
        for sector in 0..8 {
            self.indices[sector] = acc;
            acc += self.sector_mask(sector).count_ones();
        }
    }

    pub fn set_fill_class(&mut self, coord: UVec3, class: u32) {
        debug_assert!(class < 4);
        let word = Self::fill_class_index(coord);
        let shift = (Self::index(coord) % 16) * 2;
        self.indices[word] = (self.indices[word] & !(0b11 << shift)) | (class << shift);
    }

    fn flag_index(coord: UVec3) -> usize {
        crate::consts::BRICK_FLAG_WORD_OFFSET + Self::index(coord) / 32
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
        assert_eq!(
            words.len(),
            INDEX_WORDS_PER_CELL,
            "index words length mismatch: CellSnapshot layout is version-locked \
             to the current sector index layout (72 words) and is not persisted"
        );
        self.indices.copy_from_slice(words);
        // Bases are derived from the masks: rebuild them so bulk word loads
        // (snapshots) stay consistent even if stored bases ever drift.
        self.recompute_bases();
    }
}

fn popcount_below(mask: u64, bit: u32) -> u32 {
    (mask & ((1u64 << bit) - 1)).count_ones()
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
