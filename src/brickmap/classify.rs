use super::index_grid as index;
use crate::{
    brickmap::brick::Brick,
    brickmap::index_grid::IndexGrid,
    consts::{
        BRICK_SIZE, BRICKMAP_SIZE, BRICKS_PER_BRICKMAP, CELL_SIZE, DENSITY_CORNERS_PER_AXIS,
        DENSITY_CORNERS_PER_CELL, DENSITY_UNSET, MaterialID, VOXELS_PER_BRICK,
    },
    generation::density::{BrickFill, DensityClassifyOptions, DensityField},
};
use bevy_math::UVec3;
use sns_helper::prelude::{box_dim, flip_y, flip_y_vec, index_to_voxel, voxel_to_index};

use super::storage::BrickMap;

fn inside_sign_row(density: &DensityField, start: usize, density_threshold: f32) -> u16 {
    let mut mask = 0u16;

    for bit in 0..=BRICK_SIZE as usize {
        mask |= u16::from(density.corner_value(start + bit) <= density_threshold) << bit;
    }
    mask
}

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

impl BrickMap {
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
                            // Brick index in the 8³ brickmap; shifts instead of
                            // `voxel_to_index`'s per-axis `%` (hot classify loop,
                            // bx/by/bz < 8 guaranteed by the checks above).
                            let idx = bx as usize + ((by as usize) << 3) + ((bz as usize) << 6);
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

    pub(super) fn derive_blocky_density(&mut self) {
        let cell_max = (CELL_SIZE - 1) as u32;
        let corner_count = DENSITY_CORNERS_PER_CELL;
        let mut values = vec![DENSITY_UNSET; corner_count];

        for index in 0..corner_count {
            let corner =
                index_to_voxel(index as u32, UVec3::splat(DENSITY_CORNERS_PER_AXIS as u32));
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
}
