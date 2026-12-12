use super::index_grid as index;
use crate::{
    brickmap::brick::Brick,
    brickmap::index_grid::IndexGrid,
    consts::{
        BRICK_SIZE, BRICKMAP_SIZE, BRICKS_PER_BRICKMAP, CELL_SIZE, MATERIALS_PER_WORD, MaterialID,
        VOXELS_PER_BRICK,
    },
    generation::density::{BrickFill, DensityField},
};
use bevy_math::{IVec3, UVec3};
use smallvec::SmallVec;
use sns_helper::prelude::{Range, box_dim, index_to_voxel, past_roof};
use std::collections::HashMap;

use super::inner::*;

pub enum BrickEditEvent {
    /// A brick record was inserted at `brick_index`, shifting records in
    /// `[brick_index, brick_to)` up by one. `indices_from` is the first
    /// index-buffer word that may have changed (the sector's base word).
    BrickAllocated {
        brick_index: usize,
        brick_to: usize,
        indices_from: usize,
    },
    /// A brick record was removed at `brick_index`, shifting records in
    /// `[brick_index, brick_to)` down by one.
    BrickBecameEmpty {
        brick_index: usize,
        brick_to: usize,
        indices_from: usize,
    },
    /// An existing record's raw index was rewritten (bucket COW clone).
    BrickRecordChanged {
        brick_index: usize,
    },
    MaterialBlockAllocated {
        base: u32,
    },
    VoxelMaterialChanged {
        index: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FillMode {
    Overwrite,
    EmptyOnly,
}

/// Outcome of a bucket-intern pass: record count (unchanged by interning),
/// distinct material buckets before/after compaction, and how many
/// surviving buckets are referenced by more than one record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BrickInternStats {
    pub records: usize,
    pub buckets_before: usize,
    pub buckets_after: usize,
    pub shared_buckets: usize,
}

#[derive(Default)]
pub struct BrickMap {
    pub(super) storage: BrickMapStorage,
    pub(super) grid: BrickIndexGrid,
    pub(super) active_bricks: u32,
}

impl BrickMap {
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

    pub fn clear(&mut self) {
        self.storage = BrickMapStorage::default();
        self.grid = BrickIndexGrid::default();
        self.active_bricks = 0;
    }

    pub fn active_brick_count(&self) -> u32 {
        self.active_bricks
    }

    /// Physical brick slots allocated in storage, including slots whose grid
    /// entry was cleared when their last voxel was removed. Snapshot/upload
    /// ranges must span this, not the occupied count: live slots can sit
    /// above `active_brick_count` after removals.
    pub fn physical_brick_count(&self) -> usize {
        self.storage.bricks.as_slice().len()
    }

    /// Material elements in use (high-water mark of the bucket allocator,
    /// including the reserved block 0). Upload ranges must cover this.
    pub(crate) fn material_element_count(&self) -> usize {
        self.storage.materials.len()
    }

    /// Per-sector (occupied, full) brick counts in packed grid space, for
    /// the sector-layout decision metrics. Sectors are the 2x2x2 blocks of
    /// 4x4x4 bricks a sector-packed layout would group by.
    #[allow(dead_code)] // measurement harness only
    pub(crate) fn sector_occupancy(&self) -> [(u32, u32); 8] {
        let mut out = [(0u32, 0u32); 8];
        for linear in 0..BRICKS_PER_BRICKMAP as u32 {
            let coord = index_to_voxel(linear, UVec3::splat(BRICKMAP_SIZE as u32));
            let Some(slot) = self.grid.index.get(coord) else {
                continue;
            };
            let sector = (coord.x >= 4) as usize
                | (((coord.y >= 4) as usize) << 1)
                | (((coord.z >= 4) as usize) << 2);
            out[sector].0 += 1;
            if self.storage.bricks[slot as usize].occupied_voxel_count() == VOXELS_PER_BRICK {
                out[sector].1 += 1;
            }
        }
        out
    }

    /// Number of distinct material-bucket contents among occupied brick
    /// coords (the dedup potential of bucket-level interning: shared-bucket
    /// count vs occupied-coord count). Equality-verified, collision-safe.
    #[allow(dead_code)] // measurement harness only
    pub(crate) fn distinct_bucket_count(&self) -> usize {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let mut representatives: HashMap<u64, Vec<&[MaterialID]>> = HashMap::new();
        let mut distinct = 0usize;
        for linear in 0..BRICKS_PER_BRICKMAP as u32 {
            let coord = index_to_voxel(linear, UVec3::splat(BRICKMAP_SIZE as u32));
            let Some(slot) = self.grid.index.get(coord) else {
                continue;
            };
            let base = self.storage.bricks[slot as usize].get_raw_index().value() as usize;
            let bucket = self.storage.materials.slice_bucket(base, VOXELS_PER_BRICK);
            let mut hasher = DefaultHasher::new();
            bucket.hash(&mut hasher);
            let entry = representatives.entry(hasher.finish()).or_default();
            if !entry.iter().any(|&rep| rep == bucket) {
                entry.push(bucket);
                distinct += 1;
            }
        }
        distinct
    }

    /// Hash-conses material buckets within the cell: records whose buckets
    /// are content-identical are rewritten to the lowest canonical bucket
    /// base, and the bucket store is compacted to referenced buckets only
    /// (orphans from removals/COW clones are dropped). Records themselves
    /// are per-coord, sector-ordered, and never move here; bucket refcounts
    /// are rebuilt. Deterministic: canonical choice depends only on bucket
    /// base order, never on hash iteration order.
    pub(crate) fn intern_bricks(&mut self) -> BrickInternStats {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let records = self.storage.bricks.len();
        let buckets_before = self.storage.bucket_refs.len().saturating_sub(1);

        // Canonical (lowest) base per distinct bucket content, scanning
        // records in slot order.
        let mut canonical_of_base: HashMap<u32, u32> = HashMap::new();
        let mut canonical_bases: Vec<u32> = Vec::new();
        let mut candidates: HashMap<u64, Vec<u32>> = HashMap::new();
        for record in &self.storage.bricks {
            let raw = record.get_raw_index();
            if raw.is_unset() {
                continue;
            }
            let base = raw.value();
            if canonical_of_base.contains_key(&base) {
                continue;
            }
            let bucket = self
                .storage
                .materials
                .slice_bucket(base as usize, VOXELS_PER_BRICK);
            let mut hasher = DefaultHasher::new();
            bucket.hash(&mut hasher);
            let hash = hasher.finish();
            let canonical = candidates.get(&hash).and_then(|cands| {
                cands.iter().copied().find(|&c| {
                    c == base
                        || self
                            .storage
                            .materials
                            .slice_bucket(c as usize, VOXELS_PER_BRICK)
                            == bucket
                })
            });
            match canonical {
                Some(c) => {
                    canonical_of_base.insert(base, c);
                }
                None => {
                    canonical_of_base.insert(base, base);
                    canonical_bases.push(base);
                    candidates.entry(hash).or_default().push(base);
                }
            }
        }

        // Compacted base per canonical base, in ascending old-base order.
        canonical_bases.sort_unstable();
        let mut new_base_of: HashMap<u32, u32> = HashMap::new();
        for (i, &can) in canonical_bases.iter().enumerate() {
            new_base_of.insert(can, ((i as u32) + 1) * VOXELS_PER_BRICK as u32);
        }

        // Refcounts in the compacted store, counted from the records.
        let mut new_refs = vec![0u32; canonical_bases.len() + 1];
        for record in &self.storage.bricks {
            let raw = record.get_raw_index();
            if raw.is_unset() {
                continue;
            }
            let can = canonical_of_base[&raw.value()];
            new_refs[(new_base_of[&can] / VOXELS_PER_BRICK as u32) as usize] += 1;
        }
        let shared_buckets = new_refs.iter().filter(|&&r| r > 1).count();
        let stats = BrickInternStats {
            records,
            buckets_before,
            buckets_after: canonical_bases.len(),
            shared_buckets,
        };

        let needs_compaction = canonical_bases.len() != buckets_before
            || self.storage.bricks.iter().any(|record| {
                let raw = record.get_raw_index();
                !raw.is_unset() && new_base_of[&canonical_of_base[&raw.value()]] != raw.value()
            });
        if !needs_compaction {
            if self.storage.bucket_refs != new_refs {
                self.storage.bucket_refs = new_refs;
            }
            return stats;
        }

        // Rebuild the bucket store with canonical buckets in ascending order.
        let mut fresh = crate::material::allocator::MaterialAllocator::new(
            (canonical_bases.len() + 1) * VOXELS_PER_BRICK,
        );
        for &can in &canonical_bases {
            let new_base = new_base_of[&can];
            let allocated = fresh.alloc_next_block();
            debug_assert_eq!(allocated, new_base);
            fresh.copy_block_from(
                new_base as usize,
                self.storage
                    .materials
                    .slice_bucket(can as usize, VOXELS_PER_BRICK),
            );
        }
        self.storage.materials = fresh;

        // Rewrite record raw indexes to their compacted canonical bases.
        for record in &mut self.storage.bricks {
            let raw = record.get_raw_index();
            if raw.is_unset() {
                continue;
            }
            let new_base = new_base_of[&canonical_of_base[&raw.value()]];
            if raw.is_lod() {
                record.set_start_index::<index::LodKind>(new_base);
            } else {
                record.set_start_index::<index::VoxelKind>(new_base);
            }
        }
        self.storage.bucket_refs = new_refs;
        stats
    }

    /// Clones a shared bucket for one record before a divergent material
    /// write: allocates a fresh bucket, copies contents, rewrites the
    /// record's raw index, and adjusts refcounts. Returns the new base.
    pub(super) fn cow_clone_bucket(
        &mut self,
        slot: usize,
        events: &mut SmallVec<[BrickEditEvent; 4]>,
    ) -> u32 {
        let old_base = self.storage.bricks[slot].get_raw_index().value();
        debug_assert!(self.storage.bucket_refs(old_base) > 1);
        let new_base = self.storage.alloc_bucket();
        self.storage
            .materials
            .copy_block(new_base as usize, old_base as usize);
        self.storage.release_bucket_ref(old_base);
        let is_lod = self.storage.bricks[slot].get_raw_index().is_lod();
        if is_lod {
            self.storage.bricks[slot].set_start_index::<index::LodKind>(new_base);
        } else {
            self.storage.bricks[slot].set_start_index::<index::VoxelKind>(new_base);
        }
        events.push(BrickEditEvent::MaterialBlockAllocated { base: new_base });
        events.push(BrickEditEvent::BrickRecordChanged { brick_index: slot });
        new_base
    }

    pub fn get_brick(&self, range: Range<usize>) -> &[Brick] {
        self.storage.brick(range.start(), range.end())
    }

    #[allow(dead_code)]
    pub(crate) fn brick_fill(&self, raw_brick: UVec3) -> Option<BrickFill> {
        let word = crate::consts::FILL_CLASS_WORD_OFFSET + IndexGrid::index(raw_brick) / 16;
        let shift = (IndexGrid::index(raw_brick) % 16) * 2;
        let bits = (self.grid.index.slice_range(word, word + 1)[0] >> shift) & 0b11;
        BrickFill::from_bits(bits)
    }

    pub fn brick_flags(&self, raw_brick: UVec3) -> u32 {
        if past_roof(raw_brick.as_ivec3(), IVec3::splat(BRICKMAP_SIZE as i32)) {
            return 0;
        }
        self.grid.index.brick_flags(raw_brick)
    }

    pub fn set_brick_mesh_flag_box(&mut self, origin: UVec3, count: UVec3, flag: u32) -> usize {
        let mut updated = 0usize;
        for d in 0..count.element_product() {
            let dvec = index_to_voxel(d, count);
            let coord = UVec3::new(origin.x + dvec.x, origin.y + dvec.y, origin.z + dvec.z);

            if !past_roof(coord.as_ivec3(), IVec3::splat(BRICKMAP_SIZE as i32)) {
                self.grid.index.set_brick_flags(coord, flag);
                updated += 1;
            }
        }
        updated
    }

    pub fn voxel_is_occupied(&self, raw_voxel: UVec3) -> bool {
        // past_roof takes dimensions (count), so the roof is CELL_SIZE: valid
        // voxel coords are 0..CELL_SIZE (63 is the last valid index).
        if past_roof(raw_voxel.as_ivec3(), IVec3::splat(CELL_SIZE as i32)) {
            return false;
        }

        let address = PackedVoxelAddress::new(raw_voxel);
        let Some(slot) = self.grid.index.get(address.brick_coord) else {
            return false;
        };

        let brick = self.storage.bricks[slot as usize];
        let voxel_index = address.voxel_index;
        brick.test_occupancy(voxel_index >> 6, voxel_index & 63)
    }

    pub fn block_is_occupied(&self, raw_voxel: UVec3, stride: u32) -> bool {
        if past_roof(raw_voxel.as_ivec3(), IVec3::splat(CELL_SIZE as i32)) {
            return false;
        }
        let address = PackedVoxelAddress::new(raw_voxel);
        let Some(slot) = self.grid.index.get(address.brick_coord) else {
            return false;
        };

        let brick = self.storage.bricks[slot as usize];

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
        if past_roof(raw_voxel.as_ivec3(), IVec3::splat(CELL_SIZE as i32)) {
            return None;
        }

        self.grid
            .index
            .get(PackedVoxelAddress::new(raw_voxel).brick_coord)
    }

    pub fn get_or_alloc_brick(
        &mut self,
        brick_coord: UVec3,
        events: &mut SmallVec<[BrickEditEvent; 4]>,
    ) -> (usize, bool) {
        match self.grid.index.get(brick_coord) {
            Some(idx) => (idx as usize, false),
            None => {
                let pos = self.grid.index.insert_presence(brick_coord) as usize;
                let idx = self.storage.insert_brick(pos, Brick::default());
                debug_assert_eq!(idx, pos);
                events.push(BrickEditEvent::BrickAllocated {
                    brick_index: idx,
                    brick_to: self.storage.bricks.len(),
                    indices_from: IndexGrid::sector_of(brick_coord),
                });
                self.grid.status.insert_at(idx);
                (idx, true)
            }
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

        // Bucket-only COW: records are per-coord, so only a divergent
        // material write into a shared bucket needs a clone.
        let base = self.storage.bricks[brick_idx].get_raw_index().value();
        if self.storage.bucket_refs(base) > 1
            && self
                .storage
                .material_id(base as usize + address.voxel_index)
                != Some(material)
        {
            self.cow_clone_bucket(brick_idx, &mut events);
        }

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

        let raw = self.storage.bricks[brick_index].get_raw_index();
        let material_index = raw.value() as usize + address.voxel_index;
        let bucket_shared = !raw.is_unset() && self.storage.bucket_refs(raw.value()) > 1;

        let Some(was_only_voxel) = self.storage.clear_brick_occupancy(
            brick_index,
            address.voxel_index,
            address.local_voxel,
        ) else {
            return events;
        };

        // Zeroing the bucket element is only safe when the bucket is
        // private; a shared bucket's element may be read through a sibling
        // record whose occupancy bit for it is set.
        if !bucket_shared {
            self.storage.materials.remove_bucket_index(material_index);
        }
        events.push(BrickEditEvent::VoxelMaterialChanged {
            index: material_index,
        });

        if was_only_voxel {
            let pos = self.grid.index.clear_presence(address.brick_coord) as usize;
            debug_assert_eq!(pos, brick_index);
            let removed = self.storage.remove_brick(pos);
            if !removed.get_raw_index().is_unset() {
                self.storage
                    .release_bucket_ref(removed.get_raw_index().value());
            }
            self.grid.status.remove_at(pos);
            events.push(BrickEditEvent::BrickBecameEmpty {
                brick_index: pos,
                brick_to: self.storage.bricks.len(),
                indices_from: IndexGrid::sector_of(address.brick_coord),
            });
            self.active_bricks -= 1;
        }

        events
    }

    pub fn get_indices(&self, range: Range<usize>) -> &[u32] {
        self.grid.index.slice_range(range.start(), range.end())
    }

    pub(crate) fn index_words(&self) -> &[u32] {
        self.grid.index.words()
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
        // Bitset over the u16 material-id space: a HashSet insert per
        // occupied voxel (up to 262k per cell) cost ~3.7 ms/cell on the
        // commit path; the bitset is O(1) array access per voxel and
        // yields sorted output by construction.
        let mut seen = [0u64; 1024];
        for index in 0..BRICKS_PER_BRICKMAP as u32 {
            let coord = index_to_voxel(index, UVec3::splat(BRICK_SIZE as u32));

            let Some(brick_index) = self.grid.index.get(coord) else {
                continue;
            };
            let brick = self.storage.bricks[brick_index as usize];
            let material_base = brick.get_raw_index().value() as usize;

            for voxel_index in brick.occupied_voxel_indices() {
                if let Some(material_id) = self.storage.material_id(material_base + voxel_index) {
                    seen[(material_id >> 6) as usize] |= 1u64 << (material_id & 63);
                }
            }
        }
        let mut ids = Vec::new();
        for (word_index, word) in seen.iter().enumerate() {
            let mut remaining = *word;
            while remaining != 0 {
                let bit = remaining.trailing_zeros() as usize;
                remaining &= remaining - 1;
                ids.push((word_index * 64 + bit) as MaterialID);
            }
        }
        ids
    }

    pub fn voxel_material(&self, voxel: UVec3) -> Option<MaterialID> {
        let address = PackedVoxelAddress::new(voxel);
        let slot = self.grid.index.get(address.brick_coord)? as usize;
        let brick = self.storage.bricks[slot];

        if !brick.test_occupancy(address.voxel_index >> 6, address.voxel_index & 63) {
            return None;
        }

        let offset = self.storage.get_voxel(slot, address.voxel_index);
        self.storage.material_id(offset)
    }

    /// Writes one occupied voxel's material, appending any COW-clone
    /// allocation events (shared-slot clone before a divergent write) to
    /// `events` so delta-tracking callers register the cloned brick/bucket
    /// ranges. Returns the material element offset written.
    pub fn set_voxel_material(
        &mut self,
        voxel: UVec3,
        material: MaterialID,
        events: &mut SmallVec<[BrickEditEvent; 4]>,
    ) -> Option<usize> {
        let address = PackedVoxelAddress::new(voxel);
        let slot = self.grid.index.get(address.brick_coord)? as usize;

        if !self.storage.bricks[slot]
            .test_occupancy(address.voxel_index >> 6, address.voxel_index & 63)
        {
            return None;
        }

        let base = self.storage.bricks[slot].get_raw_index().value();
        // Same-value writes need no clone: the shared bucket already holds
        // exactly this material at this voxel.
        if self.storage.bucket_refs(base) > 1
            && self
                .storage
                .material_id(base as usize + address.voxel_index)
                != Some(material)
        {
            self.cow_clone_bucket(slot, events);
        }

        let offset = self.storage.get_voxel(slot, address.voxel_index);
        self.storage.write_mat(offset, material);
        Some(offset)
    }

    pub fn density(&self) -> &DensityField {
        &self.storage.density
    }

    pub fn density_mut(&mut self) -> &mut DensityField {
        &mut self.storage.density
    }

    pub fn voxel_count(&self) -> usize {
        let mut count = 0usize;

        for index in 0..BRICKS_PER_BRICKMAP as u32 {
            let coord = index_to_voxel(index, UVec3::splat(BRICK_SIZE as u32));
            let Some(brick_index) = self.grid.index.get(coord) else {
                continue;
            };

            let brick = self.storage.bricks[brick_index as usize];
            count += brick.occupied_voxel_count() as usize;
        }
        count
    }

    pub fn is_empty(&self) -> bool {
        self.active_bricks == 0
    }
}
