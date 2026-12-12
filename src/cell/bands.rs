use super::cell::BrickHubCell;
use super::delta::StorageType;
use crate::consts::{CELL_SIZE, DENSITY_WORDS_PER_CELL, INDEX_WORDS_PER_CELL, MaterialID};
use bevy_math::prelude::*;

impl BrickHubCell {
    /// Assigns per-voxel materials by depth below a height surface. For each
    /// column (local x, z), a voxel at world y sits `height(x, z) - y` below
    /// the surface; the first band whose `max_depth` exceeds that depth wins.
    /// Voxels left uncovered (deeper than every band) and unoccupied voxels
    /// keep their current material. Registers the cell's material storage as
    /// dirty so the next upload flush sends the changed references.
    ///
    /// Implemented as a per-brick bulk pass (see
    /// `BrickMap::assign_material_bands_bulk`): air bricks and provably
    /// uniform bricks/voxels are skipped without heightfield sampling or
    /// per-voxel writes, with results identical to assigning every voxel
    /// through `set_voxel_material`.
    ///
    /// Variants: `assign_material_bands_from_snapshot` samples the
    /// already-built [`crate::generation::sources::CellHeightfield`] snapshot for
    /// in-cell lattice points (identical bilinear values, no shared-cache
    /// lock traffic) and falls back to the heightfield only for the
    /// outside border row/column; `assign_material_bands_coarse` adds
    /// 2×2×2 block snapping of the depth computation for coarse-LOD
    /// cells (band boundaries shift by ≤1 voxel, invisible at mesh
    /// stride ≥2; roughly halves band cost).
    pub fn assign_material_bands(
        &mut self,
        cell_id: IVec3,
        height: &crate::generation::sources::Heightfield,
        bands: &[(u32, MaterialID)],
    ) {
        self.assign_material_bands_impl(
            cell_id,
            |world_x, world_z| height.height_at(world_x, world_z),
            false,
            bands,
        );
    }

    /// Snapshot variant of [`Self::assign_material_bands`] (see above).
    pub fn assign_material_bands_from_snapshot(
        &mut self,
        cell_id: IVec3,
        snapshot: &crate::generation::sources::CellHeightfield,
        height: &crate::generation::sources::Heightfield,
        bands: &[(u32, MaterialID)],
    ) {
        self.assign_material_bands_snapshot_impl(cell_id, snapshot, height, false, bands);
    }

    /// Coarse variant: snapshot sampling plus 2×2×2-snapped depth (see
    /// above). Intended for coarse-LOD generation cells only.
    pub fn assign_material_bands_coarse(
        &mut self,
        cell_id: IVec3,
        snapshot: &crate::generation::sources::CellHeightfield,
        height: &crate::generation::sources::Heightfield,
        bands: &[(u32, MaterialID)],
    ) {
        self.assign_material_bands_snapshot_impl(cell_id, snapshot, height, true, bands);
    }

    fn assign_material_bands_snapshot_impl(
        &mut self,
        cell_id: IVec3,
        snapshot: &crate::generation::sources::CellHeightfield,
        height: &crate::generation::sources::Heightfield,
        coarse_snap: bool,
        bands: &[(u32, MaterialID)],
    ) {
        let cell_base = cell_id.as_vec3() * CELL_SIZE as f32;
        self.assign_material_bands_impl(
            cell_id,
            |world_x, world_z| {
                let local_x = world_x - cell_base.x;
                let local_z = world_z - cell_base.z;
                if (0.0..=CELL_SIZE as f32).contains(&local_x)
                    && (0.0..=CELL_SIZE as f32).contains(&local_z)
                {
                    snapshot.height_at_local(local_x, local_z)
                } else {
                    height.height_at(world_x, world_z)
                }
            },
            coarse_snap,
            bands,
        );
    }

    fn assign_material_bands_impl(
        &mut self,
        cell_id: IVec3,
        sample_height: impl Fn(f32, f32) -> f32,
        coarse_snap: bool,
        bands: &[(u32, MaterialID)],
    ) {
        if bands.is_empty() {
            return;
        }
        let cell_base = cell_id.as_vec3() * CELL_SIZE as f32;
        // COW clone events during the loop are discarded; the full-range
        // registrations after the intern pass below cover the final layout.
        // Sample the heightfield once per lattice point on the cell's
        // (+2)-bordered grid, then reduce each column to the minimum height
        // over its 3x3 neighbourhood. Sampling at integer lattice points
        // (not +0.5 voxel centers) is load-bearing: density corners (and
        // therefore the mesher's surface) sit at integer local coordinates,
        // and on steep terrain a half-voxel offset shifts the measured
        // surface by whole bands. The 3x3 minimum (rather than own-column
        // depth) saturates at 0 where a voxel pokes out beside a lower
        // column, so cliff faces band as surface instead of interior and
        // every corner a mesher probe can reach near the surface agrees on
        // the band; on flat ground it equals own-column depth. This shares
        // each height sample between the nine columns that used to each
        // re-sample it (9x fewer heightfield evaluations), and the bulk
        // assignment in the map then skips air bricks, uniform-band full
        // bricks (one bucket fill), and voxels already holding the band
        // material — see `BrickMap::assign_material_bands_bulk`.
        const GRID_SIDE: usize = CELL_SIZE + 2;
        let mut lattice = [0.0f32; GRID_SIDE * GRID_SIDE];
        for gz in -1..=CELL_SIZE as i32 {
            for gx in -1..=CELL_SIZE as i32 {
                lattice[(gx + 1) as usize + (gz + 1) as usize * GRID_SIDE] =
                    sample_height(cell_base.x + gx as f32, cell_base.z + gz as f32);
            }
        }
        let mut nearest_surface = [0.0f32; CELL_SIZE * CELL_SIZE];
        for z in 0..CELL_SIZE {
            for x in 0..CELL_SIZE {
                let mut nearest = f32::MAX;
                for dz in -1i32..=1 {
                    for dx in -1i32..=1 {
                        nearest = nearest.min(
                            lattice[(x as i32 + 1 + dx) as usize
                                + (z as i32 + 1 + dz) as usize * GRID_SIDE],
                        );
                    }
                }
                nearest_surface[x + z * CELL_SIZE] = nearest;
            }
        }
        self.map
            .assign_material_bands_bulk(cell_base.y, &nearest_surface, coarse_snap, bands);
        // Bands diverge interned bricks via COW clones; re-dedup so identical
        // post-band payloads (e.g. deep stone) collapse again, then register
        // covering ranges for the final compacted layout.
        self.map.intern_bricks();
        self.delta
            .register_range(StorageType::Brick, 0, self.map.physical_brick_count());
        self.delta
            .register_range(StorageType::Indices, 0, INDEX_WORDS_PER_CELL);
        self.delta
            .register_range(StorageType::Material, 0, self.map.material_element_count());
    }

    pub(super) fn register_build_ranges(
        &mut self,
        ranges: crate::brickmap::classify::MapBuildRanges,
    ) {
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
}

#[cfg(test)]
mod material_band_tests {
    use super::*;
    use crate::generation::density::DensityClassifyOptions;
    use crate::generation::sources::{CellHeightfield, ComposeOp, DensityComposer, Heightfield};
    use crate::material::allocator::{color_index, solid_material};
    use sns_helper::prelude::NoiseSettings;

    /// Same heightfield construction as the demo terrain in `src/terrain.rs`
    /// (renderer crate): seed, scale, base and lattice step must match so the
    /// fixture exercises the real world's terrain shape.
    fn fixture_heightfield() -> Heightfield {
        Heightfield::new(
            NoiseSettings::new(0.05, 2, 0.5, 2.0),
            0 as i32,
            31.5 * 12.0,
            20.0,
            2,
        )
    }

    /// CPU replica of the deferred terrain's per-vertex material resolution:
    /// `terrain_voxel_material` + `block_material_probe` + `voxel_packed_material`
    /// in `assets/shaders/share.wesl` (iso branch). Probes the eight corners of
    /// the unit cube at `floor(local - 0.001)` (dx innermost, then dy, then dz,
    /// matching the shader's loop nesting) and returns the first *occupied*
    /// corner's packed material. Occupied grass (packed 0) must win over deeper
    /// corners: packed 0 is a valid reference, not "unoccupied" — the shader
    /// distinguishes that with its MATERIAL_UNSET sentinel.
    fn probe_iso_fragment(cell: &BrickHubCell, local: Vec3) -> u16 {
        let base = (local - Vec3::splat(0.001))
            .floor()
            .clamp(Vec3::ZERO, Vec3::splat((CELL_SIZE - 2) as f32));
        let base = UVec3::new(base.x as u32, base.y as u32, base.z as u32);
        for dz in 0..2u32 {
            for dy in 0..2u32 {
                for dx in 0..2u32 {
                    let corner = base + UVec3::new(dx, dy, dz);
                    if cell.map.voxel_is_occupied(corner) {
                        return cell.map.voxel_material(corner).unwrap_or(0);
                    }
                }
            }
        }
        0
    }

    /// Every visible iso surface fragment must shade with the surface (grass)
    /// material: the fragment sits at depth 0 of the depth-banded materials,
    /// and its probe cube always contains the fragment's own column just below
    /// the surface. Regression for the dirt-patch bug on iso slopes.
    #[test]
    fn iso_surface_fragments_probe_surface_material() {
        let heightfield = fixture_heightfield();
        let grass = solid_material(0).unwrap();
        let dirt = solid_material(1).unwrap();
        let stone = solid_material(2).unwrap();
        let grass_depth = 3u32; // renderer's TERRAIN_GRASS_DEPTH
        let bands = [(grass_depth, grass), (12, dirt), (u32::MAX, stone)];

        let mut steep_columns = 0usize;
        let mut failures: Vec<String> = Vec::new();

        for cell_id in [
            IVec3::new(0, 0, 0),
            IVec3::new(1, 0, 0),
            IVec3::new(2, 0, 2),
        ] {
            let cell_base = cell_id.as_vec3() * CELL_SIZE as f32;
            let composer = DensityComposer::new().with_source(
                CellHeightfield::new(heightfield.clone(), cell_id),
                ComposeOp::Union,
                0.0,
            );
            let mut cell = BrickHubCell::default();
            cell.from_density(
                |corner| composer.sample_cell(cell_id, corner),
                grass,
                DensityClassifyOptions::none(0.0),
            );
            cell.assign_material_bands(cell_id, &heightfield, &bands);

            for x in 1..CELL_SIZE - 1 {
                for z in 1..CELL_SIZE - 1 {
                    // Aligned with density corners: voxels and marching-cubes
                    // vertices live at integer local coordinates, so the
                    // surface height above column (x, z) is the heightfield at
                    // the integer point (a +0.5 "voxel center" offset places
                    // synthetic vertices underground on steep terrain).
                    let world_x = cell_base.x + x as f32;
                    let world_z = cell_base.z + z as f32;
                    let surface_local = heightfield.height_at(world_x, world_z) - cell_base.y;
                    if !(2.0..(CELL_SIZE - 2) as f32).contains(&surface_local) {
                        continue;
                    }
                    let neighbor_drop = (heightfield.height_at(world_x + 1.0, world_z)
                        - heightfield.height_at(world_x, world_z))
                    .abs()
                    .max(
                        (heightfield.height_at(world_x, world_z + 1.0)
                            - heightfield.height_at(world_x, world_z))
                        .abs(),
                    );
                    // A column is only diagnostic when the surface drops fast
                    // enough for neighbouring probe corners to reach the dirt
                    // band (depth >= grass depth).
                    let is_steep = neighbor_drop >= grass_depth as f32;
                    if is_steep {
                        steep_columns += 1;
                    }
                    // Probe the three real marching-cubes vertex types around
                    // this column: y-edge (x, z exact), x-edge (y, z exact,
                    // crossing between this column and the next), z-edge. Two
                    // of the three coordinates are exact integers, which makes
                    // the shader's floor(local - 0.001) shift the probe cube a
                    // full voxel behind on those axes — the case fractional
                    // fragment samples never exercise. Plus one fractional
                    // fragment position off the surface.
                    let mut positions = vec![Vec3::new(x as f32, surface_local, z as f32)];
                    let next_x = heightfield.height_at(world_x + 1.0, world_z);
                    let next_z = heightfield.height_at(world_x, world_z + 1.0);
                    let x_edge_lo = surface_local.min(next_x - cell_base.y).ceil() as i32;
                    let x_edge_hi = surface_local.max(next_x - cell_base.y).floor() as i32;
                    for edge_y in x_edge_lo..=x_edge_hi {
                        positions.push(Vec3::new(x as f32 + 0.5, edge_y as f32, z as f32));
                    }
                    let z_edge_lo = surface_local.min(next_z - cell_base.y).ceil() as i32;
                    let z_edge_hi = surface_local.max(next_z - cell_base.y).floor() as i32;
                    for edge_y in z_edge_lo..=z_edge_hi {
                        positions.push(Vec3::new(x as f32, edge_y as f32, z as f32 + 0.5));
                    }
                    positions.push(Vec3::new(x as f32 + 0.3, surface_local, z as f32 + 0.7));
                    for local in positions {
                        let material = probe_iso_fragment(&cell, local);
                        if color_index(material) != 0 {
                            failures.push(format!(
                                "cell {cell_id} local {local}: probed color {} (packed {material:#06x}), expected grass",
                                color_index(material)
                            ));
                        }
                    }
                }
            }
        }

        assert!(
            steep_columns > 0,
            "fixture lost its steep terrain; the test no longer exercises the slope case"
        );
        assert!(
            failures.is_empty(),
            "{} surface fragment(s) on steep terrain probed a non-surface material, first few: {:#?}",
            failures.len(),
            &failures[..failures.len().min(8)]
        );
    }

    /// The bulk band assignment must reproduce the per-voxel depth rule
    /// exactly: grass above the dirt threshold, dirt above the stone
    /// threshold, stone deeper, and the classify material kept above the
    /// surface. A flat heightfield (scale 0 => constant height 20) makes
    /// the expected band at every depth computable by hand, including the
    /// boundary depths themselves (bands are `depth < max_depth`).
    #[test]
    fn bands_assign_expected_materials_at_depth_boundaries() {
        let flat = Heightfield::new(NoiseSettings::new(0.05, 2, 0.5, 2.0), 0, 0.0, 20.0, 2);
        let grass = solid_material(0).unwrap();
        let dirt = solid_material(1).unwrap();
        let stone = solid_material(2).unwrap();
        let bands = [(3, grass), (12, dirt), (u32::MAX, stone)];

        // Fully solid cell: every voxel's band overwrites the classify
        // material except above the surface (depth < 0 keeps it).
        let mut cell = BrickHubCell::solid(grass);
        cell.assign_material_bands(IVec3::ZERO, &flat, &bands);
        let material_at = |y: u32| cell.map.voxel_material(UVec3::new(0, y, 0));
        assert_eq!(
            material_at(25),
            Some(grass),
            "above surface keeps classify material"
        );
        assert_eq!(material_at(19), Some(grass), "depth 1 is grass");
        assert_eq!(material_at(18), Some(grass), "depth 2 is grass");
        assert_eq!(material_at(17), Some(dirt), "depth 3 reaches the dirt band");
        assert_eq!(material_at(9), Some(dirt), "depth 11 is dirt");
        assert_eq!(
            material_at(8),
            Some(stone),
            "depth 12 reaches the stone band"
        );
        assert_eq!(material_at(0), Some(stone), "deepest voxel is stone");

        // Partial cell: unoccupied voxels above the solid slab stay empty,
        // occupied ones band normally (partial bricks take the per-voxel
        // path, not the full-brick fill).
        let mut slab = BrickHubCell::layered(&[(0..16, grass)]).unwrap();
        slab.assign_material_bands(IVec3::ZERO, &flat, &bands);
        assert_eq!(
            slab.map.voxel_material(UVec3::new(0, 15, 0)),
            Some(dirt),
            "depth 5 in the slab is dirt"
        );
        assert_eq!(
            slab.map.voxel_material(UVec3::new(0, 0, 0)),
            Some(stone),
            "depth 20 in the slab is stone"
        );
        assert_eq!(
            slab.map.voxel_material(UVec3::new(0, 16, 0)),
            None,
            "unoccupied voxel above the slab stays empty"
        );

        // Empty cell: no bricks to visit, no materials invented.
        let mut empty = BrickHubCell::empty();
        empty.assign_material_bands(IVec3::ZERO, &flat, &bands);
        assert!(empty.is_empty());
    }

    /// The snapshot path must produce byte-identical materials to the
    /// heightfield path (same bilinear lattice values; only the
    /// sampling route differs), including border columns.
    #[test]
    fn snapshot_bands_match_heightfield_bands() {
        let heightfield = fixture_heightfield();
        let grass = solid_material(0).unwrap();
        let dirt = solid_material(1).unwrap();
        let stone = solid_material(2).unwrap();
        let bands = [(3, grass), (12, dirt), (u32::MAX, stone)];
        let cell_id = IVec3::new(1, 0, 1);

        let mut via_heightfield = BrickHubCell::solid(grass);
        via_heightfield.assign_material_bands(cell_id, &heightfield, &bands);

        let snapshot = CellHeightfield::new(heightfield.clone(), cell_id);
        let mut via_snapshot = BrickHubCell::solid(grass);
        via_snapshot.assign_material_bands_from_snapshot(cell_id, &snapshot, &heightfield, &bands);

        let mut mismatches = 0usize;
        for z in 0..CELL_SIZE as u32 {
            for y in 0..CELL_SIZE as u32 {
                for x in 0..CELL_SIZE as u32 {
                    let voxel = UVec3::new(x, y, z);
                    if via_heightfield.map.voxel_material(voxel)
                        != via_snapshot.map.voxel_material(voxel)
                    {
                        mismatches += 1;
                    }
                }
            }
        }
        assert_eq!(
            mismatches, 0,
            "snapshot bands diverge from heightfield bands"
        );
    }

    /// Coarse snapping evaluates depth at even coordinates: with a flat
    /// surface at y=21, voxel y=19 (depth 2, grass band) snaps to y=18
    /// (depth 3, dirt band) — the documented ≤1-voxel approximation,
    /// constant per 2-block.
    #[test]
    fn coarse_bands_snap_depth_to_even_blocks() {
        use crate::generation::sources::Heightfield;
        use sns_helper::prelude::NoiseSettings;

        let flat = Heightfield::new(NoiseSettings::new(0.05, 2, 0.5, 2.0), 0, 0.0, 21.0, 2);
        let grass = solid_material(0).unwrap();
        let dirt = solid_material(1).unwrap();
        let stone = solid_material(2).unwrap();
        let bands = [(3, grass), (12, dirt), (u32::MAX, stone)];

        let mut full = BrickHubCell::solid(grass);
        full.assign_material_bands(IVec3::ZERO, &flat, &bands);
        assert_eq!(
            full.map.voxel_material(UVec3::new(0, 19, 0)),
            Some(grass),
            "full path: depth 2 is grass"
        );

        let snapshot = CellHeightfield::new(flat.clone(), IVec3::ZERO);
        let mut coarse = BrickHubCell::solid(grass);
        coarse.assign_material_bands_coarse(IVec3::ZERO, &snapshot, &flat, &bands);
        assert_eq!(
            coarse.map.voxel_material(UVec3::new(0, 19, 0)),
            Some(dirt),
            "coarse path: y=19 snaps to y=18, depth 3 is dirt"
        );
        assert_eq!(
            coarse.map.voxel_material(UVec3::new(0, 18, 0)),
            Some(dirt),
            "coarse path: y=18 is dirt (same block)"
        );
        assert_eq!(
            coarse.map.voxel_material(UVec3::new(1, 19, 1)),
            Some(dirt),
            "coarse path: odd column snaps to the even column's band"
        );
    }
}
