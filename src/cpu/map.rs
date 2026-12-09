use super::index;
use crate::{
    brick::{Brick, BrickStatusGrid},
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
use std::collections::{HashMap, HashSet};

use super::map_inner::*;

#[inline]
fn inside_sign_row(density: &DensityField, start: usize, density_threshold: f32) -> u16 {
    let mut mask = 0u16;

    for bit in 0..=BRICK_SIZE as usize {
        mask |= u16::from(density.corner_value(start + bit) <= density_threshold) << bit;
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

/// Same 9^3 corner-block min/max as `brick_corner_min_max`, read straight
/// from the quantized density words (used by incremental reclassify, where
/// building the full corner vec for a handful of bricks would dominate).
fn brick_min_max_from_density(density: &DensityField, base: UVec3) -> (f32, f32) {
    let axis = DENSITY_CORNERS_PER_AXIS;
    let axis_sq = axis * axis;
    let mut minimum = f32::MAX;
    let mut maximum = f32::MIN;
    for cz in 0..=BRICK_SIZE as u32 {
        let z_plane = axis_sq * (base.z + cz) as usize;
        for cy in 0..=BRICK_SIZE as u32 {
            let start = z_plane + axis * (base.y + cy) as usize + base.x as usize;
            for cx in 0..=BRICK_SIZE as usize {
                let value = density.corner_value(start + cx);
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

/// Point-in-time map state for undo (see `capture_before_image`). The
/// material allocator clone is the bulk of the size (one `MaterialID` per
/// allocated bucket slot, ~105k elements for a typical terrain cell);
/// density words are present only for density-writing edits.
pub(crate) struct BrickMapBeforeImage {
    index_words: Vec<u32>,
    bricks: Vec<Brick>,
    materials: super::material::MaterialAllocator,
    bucket_refs: Vec<u32>,
    status: BrickStatusGrid,
    active_bricks: u32,
    density_words: Option<Vec<u32>>,
}

impl BrickMapBeforeImage {
    pub(crate) fn has_density(&self) -> bool {
        self.density_words.is_some()
    }

    /// Approximate heap bytes held by this image, for history bounding.
    pub(crate) fn byte_size(&self) -> usize {
        let words = |len: usize| len * std::mem::size_of::<u32>();
        words(self.index_words.len())
            + self.bricks.len() * std::mem::size_of::<Brick>()
            + self.materials.len() * std::mem::size_of::<MaterialID>()
            + words(self.bucket_refs.len())
            + self
                .density_words
                .as_ref()
                .map_or(0, |words| words.len() * std::mem::size_of::<u32>())
    }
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

#[derive(Default)]
pub struct BrickMap {
    storage: BrickMapStorage,
    grid: BrickIndexGrid,
    active_bricks: u32,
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
            // Chunks arrive in sector-major record order; give each record
            // a freshly allocated bucket (snapshot buckets are not stored —
            // restore fills them with the snapshot's single material, the
            // pre-existing limitation) and rewrite its raw index to match.
            let base = self.storage.alloc_bucket();
            let mut brick = *brick;
            if brick.get_raw_index().is_lod() {
                brick.set_start_index::<index::LodKind>(base);
            } else {
                brick.set_start_index::<index::VoxelKind>(base);
            }
            let index = self.storage.insert_brick(self.storage.bricks.len(), brick);
            self.storage
                .materials
                .fill_bucket_range(base as usize, VOXELS_PER_BRICK, material);
            self.grid.status.set_active(index);
        }

        // Occupied count comes from the restored sector masks (records may
        // in principle outnumber present coords in hand-built snapshots).
        self.active_bricks = (0..8)
            .map(|sector| self.grid.index.sector_mask(sector).count_ones())
            .sum();
        // Normalize (older snapshots are uncompacted) and drop husks.
        self.intern_bricks();
        MapBuildRanges {
            brick_count: self.physical_brick_count(),
            material_count: self.material_element_count(),
        }
    }

    /// Captures the map state a later [`Self::restore_before_image`] needs
    /// to reproduce this exact state, including per-voxel materials (unlike
    /// the disk `CellSnapshot`, which stores only one material). Brick
    /// records keep their raw bucket bases, which stay valid because the
    /// whole material allocator (storage + next-block index) and the
    /// bucket refcounts are cloned alongside. Density words are captured
    /// only when `include_density` is set (density-writing edits); voxel
    /// edits never touch the density field, so their capture skips the
    /// ~275 KB word copy.
    pub(crate) fn capture_before_image(&self, include_density: bool) -> BrickMapBeforeImage {
        BrickMapBeforeImage {
            index_words: self.grid.index.words().to_vec(),
            bricks: self.storage.bricks.clone(),
            materials: self.storage.materials.clone(),
            bucket_refs: self.storage.bucket_refs.clone(),
            status: self.grid.status.clone(),
            active_bricks: self.active_bricks,
            density_words: include_density.then(|| self.storage.density.words().to_vec()),
        }
    }

    /// Restores a [`Self::capture_before_image`] state wholesale. The
    /// caller registers dirty ranges for GPU re-upload.
    pub(crate) fn restore_before_image(&mut self, image: BrickMapBeforeImage) {
        self.storage.bricks = image.bricks;
        self.storage.materials = image.materials;
        self.storage.bucket_refs = image.bucket_refs;
        self.grid.index.fill_from_words(&image.index_words);
        self.grid.status = image.status;
        self.active_bricks = image.active_bricks;
        if let Some(words) = &image.density_words {
            self.storage.density.fill_from_words(words);
        }
    }

    pub fn fill_solid(&mut self, material: MaterialID) {
        self.clear();
        for sector in 0..8u32 {
            for bit in 0..64u32 {
                let coord = IndexGrid::sector_bit_coord(sector, bit);
                let pos = self.grid.index.insert_presence(coord) as usize;
                let mat_base = self.storage.alloc_bucket();
                let brick_idx = self.storage.insert_brick(pos, Brick::default());
                debug_assert_eq!(brick_idx, pos);

                self.storage.fill::<index::VoxelKind>(brick_idx, mat_base);

                self.storage.materials.fill_bucket_range(
                    mat_base as usize,
                    VOXELS_PER_BRICK,
                    material,
                );

                self.grid.status.insert_at(brick_idx);
            }
        }
        self.active_bricks = BRICKS_PER_BRICKMAP as u32;
        self.intern_bricks();
    }

    pub(crate) fn build_from_sampler(
        &mut self,
        mut sample: impl FnMut(UVec3) -> Option<MaterialID>,
    ) -> MapBuildRanges {
        self.clear();

        // Sector-major packed iteration: records append at their rank.
        let mut packed_coords = [UVec3::ZERO; BRICKS_PER_BRICKMAP];
        for sector in 0..8u32 {
            for bit in 0..64u32 {
                packed_coords[(sector * 64 + bit) as usize] =
                    IndexGrid::sector_bit_coord(sector, bit);
            }
        }
        for packed_coord in packed_coords {
            let brick_coord = flip_y_vec(packed_coord, BRICKMAP_SIZE as u32);
            let mut samples = [None; VOXELS_PER_BRICK];
            let mut occupied_count = 0;

            for local_idx in 0..BRICKS_PER_BRICKMAP as u32 {
                let local = index_to_voxel(local_idx, UVec3::splat(BRICK_SIZE as u32));
                // Storage local (lx, ly, lz) in the slot row; the flipped y matches the packed layout..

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

            let pos = self.grid.index.insert_presence(packed_coord) as usize;
            let mat_base = self.storage.alloc_bucket();
            let brick_idx = self.storage.insert_brick(pos, Brick::default());
            debug_assert_eq!(brick_idx, pos);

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

            self.grid.status.insert_at(brick_idx);
            self.active_bricks += 1;
        }

        self.derive_blocky_density();
        self.intern_bricks();
        MapBuildRanges {
            brick_count: self.physical_brick_count(),
            material_count: self.material_element_count(),
        }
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
        let mut fresh = crate::cpu::material::MaterialAllocator::new(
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
    fn cow_clone_bucket(&mut self, slot: usize, events: &mut SmallVec<[BrickEditEvent; 4]>) -> u32 {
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
        let mut ids = HashSet::new();
        for index in 0..BRICKS_PER_BRICKMAP as u32 {
            let coord = index_to_voxel(index, UVec3::splat(BRICK_SIZE as u32));

            let Some(brick_index) = self.grid.index.get(coord) else {
                continue;
            };
            let brick = self.storage.bricks[brick_index as usize];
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

    /// Reclassifies only the listed raw brick coords from the current
    /// density field, preserving records, buckets, and voxel work in all
    /// other bricks. Touched coords are processed in sector-major packed
    /// order so positional inserts/removals stay stable. Fill classes and
    /// flags are rewritten for touched coords (flags cleared unless the
    /// brick reclassifies Partial with a flag policy, matching whole-cell
    /// rebuild on a cleared grid).
    pub(crate) fn rebuild_bricks_from_density(
        &mut self,
        touched_raw: &[UVec3],
        material: MaterialID,
        options: DensityClassifyOptions,
        intern_after: bool,
    ) -> MapBuildRanges {
        let mut packed: Vec<UVec3> = touched_raw
            .iter()
            .map(|&raw| flip_y_vec(raw, BRICKMAP_SIZE as u32))
            .collect();
        packed.sort_by_key(|c| (IndexGrid::sector_of(*c), IndexGrid::bit_in_sector(*c)));
        packed.dedup();

        for packed_coord in packed {
            let raw_coord = flip_y_vec(packed_coord, BRICKMAP_SIZE as u32);
            let base = raw_coord * BRICK_SIZE as u32;
            let (minimum, maximum) = brick_min_max_from_density(&self.storage.density, base);
            let fill = BrickFill::from_density(minimum, maximum, options.density_threshold);

            self.grid.index.set_fill_class(raw_coord, fill.bits());
            self.grid.index.set_brick_flags(
                raw_coord,
                if fill == BrickFill::Partial {
                    options.partial_brick_flag.unwrap_or(0)
                } else {
                    0
                },
            );

            match (fill, self.grid.index.get(packed_coord)) {
                (BrickFill::Empty, Some(slot)) => {
                    let pos = self.grid.index.clear_presence(packed_coord) as usize;
                    debug_assert_eq!(pos, slot as usize);
                    let removed = self.storage.remove_brick(pos);
                    if !removed.get_raw_index().is_unset() {
                        self.storage
                            .release_bucket_ref(removed.get_raw_index().value());
                    }
                    self.grid.status.remove_at(pos);
                    self.active_bricks -= 1;
                }
                (BrickFill::Empty, None) => {}
                (_, Some(slot)) => {
                    let slot = slot as usize;
                    let old_raw = self.storage.bricks[slot].get_raw_index();
                    let mat_base = if old_raw.is_unset() {
                        self.storage.alloc_bucket()
                    } else if self.storage.bucket_refs(old_raw.value()) > 1 {
                        let fresh = self.storage.alloc_bucket();
                        self.storage.release_bucket_ref(old_raw.value());
                        fresh
                    } else {
                        old_raw.value()
                    };
                    self.storage.bricks[slot].reset_occupancy();
                    self.write_classified_brick(
                        slot,
                        mat_base,
                        fill,
                        base,
                        material,
                        options.density_threshold,
                    );
                }
                (_, None) => {
                    let pos = self.grid.index.insert_presence(packed_coord) as usize;
                    let mat_base = self.storage.alloc_bucket();
                    let slot = self.storage.insert_brick(pos, Brick::default());
                    debug_assert_eq!(slot, pos);
                    self.grid.status.insert_at(slot);
                    self.write_classified_brick(
                        slot,
                        mat_base,
                        fill,
                        base,
                        material,
                        options.density_threshold,
                    );
                    self.active_bricks += 1;
                }
            }
        }

        if intern_after {
            self.intern_bricks();
        }
        MapBuildRanges {
            brick_count: self.physical_brick_count(),
            material_count: self.material_element_count(),
        }
    }

    /// Bulk-fills every brick in the inclusive packed brick range with a
    /// solid brick of one material: present records are refilled in place
    /// (fresh bucket when the current one is shared), absent coords get a
    /// positional insert. Ends with a bucket-intern pass so uniform fills
    /// collapse to one bucket. Whole-brick aligned regions only — callers
    /// handle unaligned shells per voxel.
    pub(crate) fn fill_aligned_bricks(
        &mut self,
        packed_min: UVec3,
        packed_max: UVec3,
        material: MaterialID,
    ) {
        for sector in 0..8u32 {
            for bit in 0..64u32 {
                let coord = IndexGrid::sector_bit_coord(sector, bit);
                if coord.x < packed_min.x
                    || coord.x > packed_max.x
                    || coord.y < packed_min.y
                    || coord.y > packed_max.y
                    || coord.z < packed_min.z
                    || coord.z > packed_max.z
                {
                    continue;
                }
                match self.grid.index.get(coord) {
                    Some(slot) => {
                        let slot = slot as usize;
                        let raw = self.storage.bricks[slot].get_raw_index();
                        let mat_base = if raw.is_unset() {
                            self.storage.alloc_bucket()
                        } else if self.storage.bucket_refs(raw.value()) > 1 {
                            let fresh = self.storage.alloc_bucket();
                            self.storage.release_bucket_ref(raw.value());
                            fresh
                        } else {
                            raw.value()
                        };
                        self.storage.fill::<index::VoxelKind>(slot, mat_base);
                        self.storage.materials.fill_bucket_range(
                            mat_base as usize,
                            VOXELS_PER_BRICK,
                            material,
                        );
                    }
                    None => {
                        let pos = self.grid.index.insert_presence(coord) as usize;
                        let mat_base = self.storage.alloc_bucket();
                        let slot = self.storage.insert_brick(pos, Brick::default());
                        debug_assert_eq!(slot, pos);
                        self.grid.status.insert_at(slot);
                        self.storage.fill::<index::VoxelKind>(slot, mat_base);
                        self.storage.materials.fill_bucket_range(
                            mat_base as usize,
                            VOXELS_PER_BRICK,
                            material,
                        );
                        self.active_bricks += 1;
                    }
                }
            }
        }
        self.intern_bricks();
    }

    pub(crate) fn classify_density(
        &mut self,
        material: MaterialID,
        options: DensityClassifyOptions,
    ) -> MapBuildRanges {
        let axis = DENSITY_CORNERS_PER_AXIS;

        // Single-pass per-brick min/max summaries over the density words:
        // each corner folds into its 1-8 owner bricks (boundary corners
        // belong to both neighbors). Replaces the dequantized f32 corner
        // vec plus per-brick 9^3 re-reads with one sequential pass.
        let mut brick_min = [f32::INFINITY; BRICKS_PER_BRICKMAP];
        let mut brick_max = [f32::NEG_INFINITY; BRICKS_PER_BRICKMAP];
        {
            let mut axis_owners = [[0u8; 2]; 65];
            let mut axis_owner_count = [1u8; 65];
            for (v, owners) in axis_owners.iter_mut().enumerate() {
                let hi = (v / 8) as u8;
                owners[0] = hi;
                if v % 8 == 0 && v > 0 {
                    owners[1] = hi - 1;
                    axis_owner_count[v] = 2;
                }
            }
            let (mut cx, mut cy, mut cz) = (0usize, 0usize, 0usize);
            for index in 0..DENSITY_CORNERS_PER_CELL {
                let value = self.storage.density.corner_value(index);
                for &bz in &axis_owners[cz][..axis_owner_count[cz] as usize] {
                    if bz >= 8 {
                        continue;
                    }
                    for &by in &axis_owners[cy][..axis_owner_count[cy] as usize] {
                        if by >= 8 {
                            continue;
                        }
                        for &bx in &axis_owners[cx][..axis_owner_count[cx] as usize] {
                            if bx >= 8 {
                                continue;
                            }
                            let idx = bx as usize + (by as usize) * 8 + (bz as usize) * 64;
                            if value < brick_min[idx] {
                                brick_min[idx] = value;
                            }
                            if value > brick_max[idx] {
                                brick_max[idx] = value;
                            }
                        }
                    }
                }
                cx += 1;
                if cx == axis {
                    cx = 0;
                    cy += 1;
                    if cy == axis {
                        cy = 0;
                        cz += 1;
                    }
                }
            }
        }

        let mut brick_count = 0usize;

        // Sector-major packed iteration: records append at their rank.
        let mut packed_coords = [UVec3::ZERO; BRICKS_PER_BRICKMAP];
        for sector in 0..8u32 {
            for bit in 0..64u32 {
                packed_coords[(sector * 64 + bit) as usize] =
                    IndexGrid::sector_bit_coord(sector, bit);
            }
        }
        for packed_coord in packed_coords {
            let raw_coord = flip_y_vec(packed_coord, BRICKMAP_SIZE as u32);
            let base = raw_coord * BRICK_SIZE as u32;

            let raw_linear = IndexGrid::index(raw_coord);
            let (minimum, maximum) = (brick_min[raw_linear], brick_max[raw_linear]);
            let fill = BrickFill::from_density(minimum, maximum, options.density_threshold);
            if fill == BrickFill::Empty {
                continue;
            }

            let pos = self.grid.index.insert_presence(packed_coord) as usize;
            let mat_base = self.storage.alloc_bucket();
            let brick_idx = self.storage.insert_brick(pos, Brick::default());
            debug_assert_eq!(brick_idx, pos);

            self.write_classified_brick(
                brick_idx,
                mat_base,
                fill,
                base,
                material,
                options.density_threshold,
            );
            self.grid.status.insert_at(brick_idx);
            self.grid.index.set_fill_class(raw_coord, fill.bits());

            if let Some(flag) = options.partial_brick_flag {
                if fill == BrickFill::Partial {
                    self.grid.index.set_brick_flags(raw_coord, flag);
                }
            }
            brick_count += 1;
        }

        self.active_bricks = brick_count as u32;
        self.intern_bricks();
        MapBuildRanges {
            brick_count: self.physical_brick_count(),
            material_count: self.material_element_count(),
        }
    }

    /// Writes one classified brick's occupancy and materials into the
    /// record at `brick_idx` with bucket base `mat_base`. Shared by the
    /// whole-cell classify and incremental reclassify; `base` is the raw
    /// brick's corner origin in density space.
    fn write_classified_brick(
        &mut self,
        brick_idx: usize,
        mat_base: u32,
        fill: BrickFill,
        base: UVec3,
        material: MaterialID,
        density_threshold: f32,
    ) {
        let axis = DENSITY_CORNERS_PER_AXIS;
        let axis_sq = axis * axis;

        if fill == BrickFill::Full {
            self.storage.fill::<index::VoxelKind>(brick_idx, mat_base);
            self.storage
                .materials
                .fill_bucket_range(mat_base as usize, VOXELS_PER_BRICK, material);
            return;
        }

        self.storage
            .start_idx::<index::VoxelKind>(brick_idx, mat_base);

        for lz in 0..BRICK_SIZE as u32 {
            let z0 = axis_sq * (base.z + lz) as usize;
            let z1 = axis_sq * (base.z + lz + 1) as usize;
            for ly in 0..BRICK_SIZE as u32 {
                let row_base = axis * (base.y + ly) as usize + base.x as usize;
                let wide = inside_sign_row(&self.storage.density, z0 + row_base, density_threshold)
                    | inside_sign_row(
                        &self.storage.density,
                        z0 + row_base + axis,
                        density_threshold,
                    )
                    | inside_sign_row(&self.storage.density, z1 + row_base, density_threshold)
                    | inside_sign_row(
                        &self.storage.density,
                        z1 + row_base + axis,
                        density_threshold,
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
                    let voxel_index = voxel_to_index(local_packed, UVec3::splat(BRICK_SIZE as u32));

                    self.storage
                        .voxel_occ(brick_idx, local_packed, voxel_index as usize);
                    self.storage
                        .write_mat((mat_base + voxel_index) as usize, material);
                }
            }
        }
    }

    fn derive_blocky_density(&mut self) {
        let cell_max = (CELL_SIZE - 1) as u32;
        let corner_count = DENSITY_CORNERS_PER_CELL;
        let mut values = vec![DENSITY_UNSET; corner_count];

        for index in 0..corner_count {
            let corner = corner_position(index);
            let voxel_min = corner.saturating_add(UVec3::splat(1));
            let voxel_max = corner.min(UVec3::splat(cell_max));

            // Corners on the far boundary (index 64) have no voxel past them:
            // voxel_min > voxel_max there and box_dim would underflow.
            let mut occupied = false;
            if voxel_min.x <= voxel_max.x
                && voxel_min.y <= voxel_max.y
                && voxel_min.z <= voxel_max.z
            {
                let dim = box_dim(voxel_min, voxel_max);
                for v in 0..dim.element_product() {
                    if self.voxel_is_occupied(voxel_min + index_to_voxel(v, dim)) {
                        occupied = true;
                    }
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
