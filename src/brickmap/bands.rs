use crate::consts::{BRICK_SIZE, BRICKMAP_SIZE, CELL_SIZE, MaterialID, VOXELS_PER_BRICK};
use bevy_math::UVec3;
use smallvec::SmallVec;

use super::storage::{BrickEditEvent, BrickMap};

impl BrickMap {
    /// Bulk form of per-voxel material banding (see
    /// `BrickHubCell::assign_material_bands` for the semantics): for every
    /// occupied voxel, band by depth below `nearest_surface` (per-column
    /// minimum surface height over the 3x3 neighbourhood, indexed
    /// `x + z * CELL_SIZE` in world-oriented local coordinates), writing the
    /// first band whose limit exceeds the depth; voxels above the surface
    /// or deeper than every band keep their current material.
    ///
    /// Semantics are identical to calling `set_voxel_material` per voxel,
    /// but the work is organized per brick: bricks with no record are
    /// skipped outright, bricks whose whole depth interval falls in the
    /// keep-current region are skipped, full bricks in a single band get
    /// one bucket fill, and remaining bricks write only occupied voxels
    /// whose material actually changes (COW-cloning a shared bucket once,
    /// only on a divergent write — the same rule `set_voxel_material`
    /// applies per voxel).
    ///
    /// With `coarse_snap`, depth is evaluated at 2×2×2-snapped
    /// coordinates (even column and even y), so band material is constant
    /// per 2-block — an approximation for coarse-LOD cells (boundary
    /// shifts ≤1 voxel), not bit-identical to the per-voxel rule.
    pub(crate) fn assign_material_bands_bulk(
        &mut self,
        cell_base_y: f32,
        nearest_surface: &[f32; CELL_SIZE * CELL_SIZE],
        coarse_snap: bool,
        bands: &[(u32, MaterialID)],
    ) {
        fn band_for_depth(depth: f32, bands: &[(u32, MaterialID)]) -> Option<MaterialID> {
            if depth < 0.0 {
                return None;
            }
            bands
                .iter()
                .find(|(max_depth, _)| depth < *max_depth as f32)
                .map(|(_, material)| *material)
        }

        /// `Some(band)` when every depth in `[depth_min, depth_max]` resolves
        /// to the same band (`None` band = keep current material): the
        /// endpoints must agree and no band boundary (0.0 or a band limit)
        /// may fall in `(depth_min, depth_max]`.
        fn uniform_band(
            depth_min: f32,
            depth_max: f32,
            bands: &[(u32, MaterialID)],
        ) -> Option<Option<MaterialID>> {
            let lo = band_for_depth(depth_min, bands);
            if lo != band_for_depth(depth_max, bands) {
                return None;
            }
            let crosses = (depth_min < 0.0 && 0.0 <= depth_max)
                || bands
                    .iter()
                    .any(|(limit, _)| depth_min < *limit as f32 && *limit as f32 <= depth_max);
            if crosses {
                return None;
            }
            Some(lo)
        }

        for packed_by in 0..BRICKMAP_SIZE as u32 {
            let world_by = BRICKMAP_SIZE as u32 - 1 - packed_by;
            for packed_bx in 0..BRICKMAP_SIZE as u32 {
                for packed_bz in 0..BRICKMAP_SIZE as u32 {
                    let Some(slot) = self
                        .grid
                        .index
                        .get(UVec3::new(packed_bx, packed_by, packed_bz))
                    else {
                        continue;
                    };
                    let slot = slot as usize;
                    if self.storage.bricks[slot].get_raw_index().is_unset() {
                        continue;
                    }

                    // Depth interval over this brick's voxels: nearest
                    // surface extremes over its columns, y extremes of the
                    // brick itself. With coarse snapping only even-offset
                    // columns/y values are evaluated (brick origins are
                    // even-aligned, so snapped coords stay in-brick).
                    let step = if coarse_snap { 2 } else { 1 };
                    let mut min_surface = f32::MAX;
                    let mut max_surface = f32::MIN;
                    for lz in (0..BRICK_SIZE as u32).step_by(step) {
                        for lx in (0..BRICK_SIZE as u32).step_by(step) {
                            let surface = nearest_surface[(packed_bx * BRICK_SIZE as u32 + lx)
                                as usize
                                + (packed_bz * BRICK_SIZE as u32 + lz) as usize * CELL_SIZE];
                            min_surface = min_surface.min(surface);
                            max_surface = max_surface.max(surface);
                        }
                    }
                    let y0 = world_by * BRICK_SIZE as u32;
                    let y_top = if coarse_snap {
                        y0 + BRICK_SIZE as u32 - 2
                    } else {
                        y0 + BRICK_SIZE as u32 - 1
                    };
                    let depth_min = min_surface - (cell_base_y + y_top as f32);
                    let depth_max = max_surface - (cell_base_y + y0 as f32);
                    let uniform = uniform_band(depth_min, depth_max, bands);

                    if matches!(uniform, Some(None)) {
                        continue;
                    }

                    let is_full =
                        self.storage.bricks[slot].occupied_voxel_count() == VOXELS_PER_BRICK;
                    if let Some(Some(material)) = uniform {
                        if is_full {
                            let base = self.storage.bricks[slot].get_raw_index().value();
                            if self.storage.bucket_refs(base) > 1
                                && self
                                    .storage
                                    .materials
                                    .slice_bucket(base as usize, VOXELS_PER_BRICK)
                                    .iter()
                                    .all(|&existing| existing == material)
                            {
                                continue;
                            }
                            if self.storage.bucket_refs(base) > 1 {
                                let mut events: SmallVec<[BrickEditEvent; 4]> = SmallVec::new();
                                self.cow_clone_bucket(slot, &mut events);
                            }
                            let base = self.storage.bricks[slot].get_raw_index().value();
                            self.storage.materials.fill_bucket_range(
                                base as usize,
                                VOXELS_PER_BRICK,
                                material,
                            );
                            continue;
                        }
                    }

                    // Partial brick (or non-uniform full brick): rewrite
                    // only occupied voxels whose band material differs.
                    let mut indices = [0usize; VOXELS_PER_BRICK];
                    let mut count = 0usize;
                    for idx in self.storage.bricks[slot].occupied_voxel_indices() {
                        indices[count] = idx;
                        count += 1;
                    }
                    let desired_at = |idx: usize| -> Option<MaterialID> {
                        let lx = (idx % BRICK_SIZE) as u32;
                        let ly_packed = ((idx / BRICK_SIZE) % BRICK_SIZE) as u32;
                        let lz = (idx / (BRICK_SIZE * BRICK_SIZE)) as u32;
                        let local_x = packed_bx * BRICK_SIZE as u32 + lx;
                        let local_z = packed_bz * BRICK_SIZE as u32 + lz;
                        let local_y =
                            world_by * BRICK_SIZE as u32 + (BRICK_SIZE as u32 - 1 - ly_packed);
                        let (snap_x, snap_y, snap_z) = if coarse_snap {
                            (local_x & !1, local_y & !1, local_z & !1)
                        } else {
                            (local_x, local_y, local_z)
                        };
                        let depth = nearest_surface[snap_x as usize + snap_z as usize * CELL_SIZE]
                            - (cell_base_y + snap_y as f32);
                        band_for_depth(depth, bands)
                    };
                    let base = self.storage.bricks[slot].get_raw_index().value() as usize;
                    let divergent = indices[..count].iter().any(|&idx| {
                        matches!(desired_at(idx), Some(material)
                            if self.storage.material_id(base + idx) != Some(material))
                    });
                    if !divergent {
                        continue;
                    }
                    if self.storage.bucket_refs(base as u32) > 1 {
                        let mut events: SmallVec<[BrickEditEvent; 4]> = SmallVec::new();
                        self.cow_clone_bucket(slot, &mut events);
                    }
                    let base = self.storage.bricks[slot].get_raw_index().value() as usize;
                    for &idx in &indices[..count] {
                        if let Some(material) = desired_at(idx) {
                            if self.storage.material_id(base + idx) != Some(material) {
                                self.storage.write_mat(base + idx, material);
                            }
                        }
                    }
                }
            }
        }
    }
}
