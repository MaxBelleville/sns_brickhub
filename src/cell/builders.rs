use super::cell::BrickHubCell;
use super::delta::StorageType;
use crate::brickmap::storage as map;
use crate::consts::{CELL_SIZE, DENSITY_WORDS_PER_CELL, INDEX_WORDS_PER_CELL, MaterialID};
use crate::error::CellBuildError;
use crate::generation::density::DensityClassifyOptions;
use bevy_math::prelude::*;
use std::ops::Range;

impl BrickHubCell {
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn solid(material: MaterialID) -> Self {
        let mut cell = Self::default();
        cell.map.fill_solid(material);
        cell.delta
            .register_range(StorageType::Brick, 0, cell.map.physical_brick_count());

        cell.delta
            .register_range(StorageType::Material, 0, cell.map.material_element_count());

        cell.delta
            .register_range(StorageType::Indices, 0, INDEX_WORDS_PER_CELL);
        cell.delta
            .register_range(StorageType::Density, 0, DENSITY_WORDS_PER_CELL);
        cell
    }

    /// Builds a cell from a per-voxel sampler. The sampler receives world cell
    /// coordinates (y-up: `y = 0` is the bottom of the cell, matching the
    /// density field and `voxel_is_occupied`), and returns the voxel's
    /// material, or `None` for empty space.
    pub fn from_voxel_sampler(sample: impl FnMut(UVec3) -> Option<MaterialID>) -> Self {
        let mut cell = Self::default();
        let ranges = cell.map.build_from_sampler(sample);
        if ranges.brick_count > 0 {
            cell.delta
                .register_range(StorageType::Brick, 0, ranges.brick_count);
            cell.delta
                .register_range(StorageType::Material, 0, ranges.material_count);
        }

        cell.delta
            .register_range(StorageType::Density, 0, DENSITY_WORDS_PER_CELL);
        cell
    }

    pub fn from_density(
        &mut self,
        sample: impl FnMut(UVec3) -> f32,
        material: MaterialID,
        options: DensityClassifyOptions,
    ) {
        let ranges = self.map.build_from_density(sample, material, options);
        self.delta
            .register_range(StorageType::Indices, 0, INDEX_WORDS_PER_CELL);

        self.delta
            .register_range(StorageType::Density, 0, DENSITY_WORDS_PER_CELL);

        if ranges.brick_count > 0 {
            self.delta
                .register_range(StorageType::Brick, 0, ranges.brick_count);
            self.delta
                .register_range(StorageType::Material, 0, ranges.material_count);
        }
    }

    pub fn fill_density(&mut self, sample: impl FnMut(UVec3) -> f32) {
        self.map.density_mut().fill_from_fn(sample);
        self.delta
            .register_range(StorageType::Density, 0, DENSITY_WORDS_PER_CELL);
    }

    pub fn classify_from_density(&mut self, material: MaterialID, options: DensityClassifyOptions) {
        let ranges = self.map.classify_density(material, options);
        self.register_build_ranges(ranges);
    }

    pub fn layered(layers: &[(Range<u32>, MaterialID)]) -> Result<Self, CellBuildError> {
        let mut materials_by_y = [None; CELL_SIZE];

        for (index, (range, material)) in layers.iter().enumerate() {
            if range.start >= range.end || range.end > CELL_SIZE as u32 {
                return Err(CellBuildError::InvalidLayerRange);
            }
            for (other_range, _) in &layers[..index] {
                if range.start < other_range.end && other_range.start < range.end {
                    return Err(CellBuildError::OverlappingLayers);
                }
            }
            materials_by_y[range.start as usize..range.end as usize].fill(Some(*material));
        }

        Ok(Self::from_voxel_sampler(|voxel| {
            materials_by_y[voxel.y as usize]
        }))
    }

    pub fn fill_box(&mut self, min: UVec3, max: UVec3, material: MaterialID, mode: map::FillMode) {
        let events = self.map.fill_box(min, max, material, mode);
        for event in events {
            self.apply_event(event);
        }
    }
}
