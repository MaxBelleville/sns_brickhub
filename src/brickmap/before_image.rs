use super::index_grid as index;
use crate::{
    brickmap::brick::{Brick, BrickStatusGrid},
    consts::{MaterialID, VOXELS_PER_BRICK},
};

use super::classify::MapBuildRanges;
use super::storage::BrickMap;

impl BrickMap {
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
}

/// Point-in-time map state for undo (see `capture_before_image`). The
/// material allocator clone is the bulk of the size (one `MaterialID` per
/// allocated bucket slot, ~105k elements for a typical terrain cell);
/// density words are present only for density-writing edits.
pub(crate) struct BrickMapBeforeImage {
    index_words: Vec<u32>,
    bricks: Vec<Brick>,
    materials: crate::material::MaterialAllocator,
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
