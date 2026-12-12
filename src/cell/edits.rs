use super::cell::BrickHubCell;
use super::delta::StorageType;
use crate::brickmap::storage as map;
use crate::consts::{
    INDEX_WORDS_PER_CELL, MaterialID, SECTOR_MASK_WORD_OFFSET, SECTOR_MASK_WORDS_PER_CELL,
    VOXELS_PER_BRICK,
};
use crate::generation::density::{DensityClassifyOptions, DensityField};
use crate::material::allocator::{voxel_mesh_flag, with_voxel_mesh_flag};
use bevy_math::prelude::*;

impl BrickHubCell {
    pub fn insert(&mut self, voxel: UVec3, material: MaterialID) {
        let events = self.map.insert(voxel, material);
        for event in events {
            self.apply_event(event);
        }
    }
    pub fn remove(&mut self, voxel: UVec3) {
        let events = self.map.remove(voxel);

        for event in events {
            self.apply_event(event);
        }
    }

    pub(super) fn apply_event(&mut self, event: map::BrickEditEvent) {
        match event {
            map::BrickEditEvent::BrickAllocated {
                brick_index,
                brick_to,
                indices_from,
            } => {
                // Records from the insertion point shifted up one slot.
                self.delta
                    .register_range(StorageType::Brick, brick_index, brick_to);
                if indices_from < SECTOR_MASK_WORD_OFFSET + SECTOR_MASK_WORDS_PER_CELL {
                    self.delta.register_range(
                        StorageType::Indices,
                        indices_from,
                        SECTOR_MASK_WORD_OFFSET + SECTOR_MASK_WORDS_PER_CELL,
                    );
                }
            }

            map::BrickEditEvent::BrickRecordChanged { brick_index } => {
                self.delta.register(StorageType::Brick, brick_index);
            }

            map::BrickEditEvent::MaterialBlockAllocated { base } => {
                self.delta.register_range(
                    StorageType::Material,
                    base as usize,
                    base as usize + VOXELS_PER_BRICK,
                );
            }

            map::BrickEditEvent::VoxelMaterialChanged { index } => {
                self.delta.register(StorageType::Material, index);
            }

            map::BrickEditEvent::BrickBecameEmpty {
                brick_index,
                brick_to,
                indices_from,
            } => {
                self.delta
                    .register_range(StorageType::Brick, brick_index, brick_to);
                if indices_from < SECTOR_MASK_WORD_OFFSET + SECTOR_MASK_WORDS_PER_CELL {
                    self.delta.register_range(
                        StorageType::Indices,
                        indices_from,
                        SECTOR_MASK_WORD_OFFSET + SECTOR_MASK_WORDS_PER_CELL,
                    );
                }
            }
        }
    }

    pub fn rebuild_from_current_density(
        &mut self,
        material: MaterialID,
        options: DensityClassifyOptions,
    ) {
        let ranges = self.map.rebuild_from_current_density(material, options);
        self.register_build_ranges(ranges);
    }

    pub fn apply_density_edit(
        &mut self,
        edit: impl FnOnce(&mut DensityField),
        material: MaterialID,
        options: DensityClassifyOptions,
    ) {
        edit(self.map.density_mut());
        self.rebuild_from_current_density(material, options);
    }

    /// Writes density corners without reclassifying (first half of an
    /// incremental/batched density edit; pair with
    /// `rebuild_from_density_bricks`).
    pub(crate) fn apply_density_writes(&mut self, edit: impl FnOnce(&mut DensityField)) {
        edit(self.map.density_mut());
    }

    /// Reclassifies only the listed raw brick coords from the current
    /// density field, preserving voxel work in untouched bricks (second
    /// half of an incremental/batched density edit). With
    /// `intern_after = false` the caller owns bucket compaction (the hub
    /// batch flush interns once for all pending density edits on the cell).
    pub(crate) fn rebuild_from_density_bricks(
        &mut self,
        touched_raw: &[UVec3],
        material: MaterialID,
        options: DensityClassifyOptions,
        intern_after: bool,
    ) {
        let ranges =
            self.map
                .rebuild_bricks_from_density(touched_raw, material, options, intern_after);
        self.register_build_ranges(ranges);
    }

    pub(crate) fn intern_bricks(&mut self) {
        self.map.intern_bricks();
    }

    /// Bulk-fills a brick-aligned packed brick range solid with one
    /// material (see `BrickMap::fill_aligned_bricks`), registering
    /// full-cell ranges for the delta (positional shifts make precise
    /// ranges span most of the vec anyway).
    pub(crate) fn fill_aligned_bricks(
        &mut self,
        packed_min: UVec3,
        packed_max_incl: UVec3,
        material: MaterialID,
    ) {
        self.map
            .fill_aligned_bricks(packed_min, packed_max_incl, material);
        self.delta
            .register_range(StorageType::Brick, 0, self.map.physical_brick_count());
        self.delta
            .register_range(StorageType::Material, 0, self.map.material_element_count());
        self.delta
            .register_range(StorageType::Indices, 0, INDEX_WORDS_PER_CELL);
    }

    pub fn set_brick_mesh_flag_box(&mut self, origin: UVec3, count: UVec3, flag: u32) {
        self.map.set_brick_mesh_flag_box(origin, count, flag);
        self.delta
            .register_range(StorageType::Indices, 0, INDEX_WORDS_PER_CELL);
    }

    pub fn set_voxel_mesh_flag(&mut self, voxel: UVec3, enabled: bool) -> bool {
        let Some(material) = self.map.voxel_material(voxel) else {
            return false;
        };
        if voxel_mesh_flag(material) == enabled {
            return true;
        }
        let updated = with_voxel_mesh_flag(material, enabled);
        let mut events = Default::default();
        let Some(offset) = self.map.set_voxel_material(voxel, updated, &mut events) else {
            return false;
        };
        for event in events {
            self.apply_event(event);
        }
        self.delta.register(StorageType::Material, offset);
        true
    }
}
