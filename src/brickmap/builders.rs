use super::index_grid as index;
use crate::{
    brickmap::brick::Brick,
    brickmap::index_grid::IndexGrid,
    consts::{BRICK_SIZE, BRICKMAP_SIZE, BRICKS_PER_BRICKMAP, MaterialID, VOXELS_PER_BRICK},
};
use bevy_math::UVec3;
use sns_helper::prelude::{flip_y_vec, index_to_voxel, voxel_to_index};

use super::classify::MapBuildRanges;
use super::storage::BrickMap;

impl BrickMap {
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
}
