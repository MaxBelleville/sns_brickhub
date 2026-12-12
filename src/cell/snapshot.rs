use super::cell::{BrickHubCell, CellDirtyRanges, CellSnapshot};
use super::delta::StorageType;
use crate::consts::{DENSITY_WORDS_PER_CELL, INDEX_WORDS_PER_CELL};
use bytemuck;

impl BrickHubCell {
    pub fn dirty_ranges(&self) -> CellDirtyRanges {
        CellDirtyRanges {
            density: self.delta.peek(StorageType::Density),
            indices: self.delta.peek(StorageType::Indices),
            bricks: self.delta.peek(StorageType::Brick),
            material: self.delta.peek(StorageType::Material),
        }
    }

    pub fn clear_dirty_ranges(&mut self) {
        self.delta.clear();
    }

    /// Captures a before-image of this cell for undo (see
    /// `BrickMap::capture_before_image`). `include_density` snapshots the
    /// density words too — required for density-writing edits, skipped for
    /// voxel-only edits.
    pub(crate) fn capture_before_image(
        &self,
        include_density: bool,
    ) -> crate::brickmap::before_image::BrickMapBeforeImage {
        self.map.capture_before_image(include_density)
    }

    /// Restores a captured before-image and registers full dirty ranges so
    /// the next GPU flush re-uploads the restored state. Density is
    /// re-registered only when the image carries density words.
    pub(crate) fn restore_before_image(
        &mut self,
        image: crate::brickmap::before_image::BrickMapBeforeImage,
    ) {
        let restore_density = image.has_density();
        self.map.restore_before_image(image);
        self.delta
            .register_range(StorageType::Indices, 0, INDEX_WORDS_PER_CELL);
        if restore_density {
            self.delta
                .register_range(StorageType::Density, 0, DENSITY_WORDS_PER_CELL);
        }
        let brick_count = self.map.physical_brick_count();
        if brick_count > 0 {
            self.delta
                .register_range(StorageType::Brick, 0, brick_count);
            self.delta
                .register_range(StorageType::Material, 0, self.map.material_element_count());
        }
    }

    pub fn snapshot(&self) -> CellSnapshot {
        let density = self.map.density();
        // Physical slots, not the occupied count: after removals a live brick
        // can sit at a slot index >= active_brick_count, and restore expects
        // brick words in slot order (grid words reference slot indices).
        let brick_count = self.map.physical_brick_count();
        let bricks = self
            .map
            .get_brick(sns_helper::prelude::Range::new(0, brick_count));
        let material = if bricks.is_empty() {
            0
        } else {
            self.map
                .get_material(sns_helper::prelude::Range::new(0, 1))
                .first()
                .copied()
                .unwrap_or(0)
        };
        CellSnapshot {
            density_words: density.words().to_vec(),
            index_words: self.map.index_words().to_vec(),

            brick_words: bricks
                .iter()
                .flat_map(|brick| {
                    bytemuck::bytes_of(brick)
                        .chunks_exact(4)
                        .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
                })
                .collect(),
            material,
        }
    }

    pub fn from_snapshot(snapshot: &CellSnapshot) -> Self {
        let mut cell = Self::default();
        let ranges = cell.map.restore_parts(
            &snapshot.density_words,
            &snapshot.index_words,
            &snapshot.brick_words,
            snapshot.material,
        );
        cell.delta
            .register_range(StorageType::Indices, 0, INDEX_WORDS_PER_CELL);
        cell.delta
            .register_range(StorageType::Density, 0, DENSITY_WORDS_PER_CELL);
        if ranges.brick_count > 0 {
            cell.delta
                .register_range(StorageType::Brick, 0, ranges.brick_count);
            cell.delta
                .register_range(StorageType::Material, 0, ranges.material_count);
        }
        cell
    }
}
