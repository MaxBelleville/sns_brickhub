//! World-space edits: one [`Edit`] trait the hub dispatches as a batch
//! ([`crate::BrickHub::apply_edits`]). Mutation spaces stay separate types —
//! a density edit reclassifies a cell from its density field and destroys
//! voxel-level work, while voxel edits never touch density — so ordering is
//! the caller's explicit choice.

use crate::cell::BrickHubCell;
use crate::consts::{CELL_SIZE, MaterialID};
use crate::cpu::density::{DensityClassifyOptions, DensityField};
use bevy_math::{IVec3, UVec3, Vec3};

/// A world-space mutation applicable to one [`Cell`](crate::cell::BrickHubCell).
/// `apply` returns whether the cell was actually touched; the hub folds that
/// into its dirty tracking and the batch report.
pub trait Edit: Send + Sync {
    /// Cells the edit may cover. The hub skips the ones that are not resident.
    fn covered_cells(&self) -> Vec<IVec3>;
    /// Applies the edit to one cell. Returns `true` when the cell's contents
    /// changed (or at least its covered region overlapped, for region edits).
    fn apply(&self, cell_id: IVec3, cell: &mut BrickHubCell) -> bool;
}

/// Outcome of a [`crate::BrickHub::apply_edits`] batch. `touched` holds every
/// cell the edits applied to (duplicated when several edits hit one cell);
/// `missing` holds covered cells that were not resident — generate them
/// through the normal pipeline and re-apply.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EditReport {
    pub touched: Vec<IVec3>,
    pub missing: Vec<IVec3>,
}

#[derive(Clone, Copy, Debug)]
pub struct WorldEdit {
    pub min: Vec3,
    pub max: Vec3,
}

impl WorldEdit {
    pub fn new(min: Vec3, max: Vec3) -> Self {
        Self {
            min: min.min(max),
            max: min.max(max),
        }
    }

    pub fn cells(&self) -> Vec<IVec3> {
        let size = CELL_SIZE as f32;
        let min_cell = (self.min / size).floor().as_ivec3();
        let max_cell = (self.max / size).floor().as_ivec3();
        let mut cells = Vec::new();

        for z in min_cell.z..=max_cell.z {
            for y in min_cell.y..=max_cell.y {
                for x in min_cell.x..=max_cell.x {
                    cells.push(IVec3::new(x, y, z));
                }
            }
        }
        cells
    }

    /// Whether the box reaches any density corner of the cell, using the same
    /// clipping [`WorldEdit::apply_to_cell`] performs.
    pub fn overlaps_cell(&self, cell_id: IVec3) -> bool {
        let origin = cell_id.as_vec3() * CELL_SIZE as f32;
        let last = Vec3::splat(CELL_SIZE as f32 - 1.0);
        let min_local = self.min - origin;
        let max_local = self.max - origin;
        if min_local.x >= last.x
            || min_local.y >= last.y
            || min_local.z >= last.z
            || max_local.x < 0.0
            || max_local.y < 0.0
            || max_local.z < 0.0
        {
            return false;
        }
        let lo = min_local.max(Vec3::ZERO).ceil();
        let hi = max_local.max(Vec3::ZERO).min(last).floor();
        lo.x <= hi.x && lo.y <= hi.y && lo.z <= hi.z
    }

    pub fn apply_to_cell(
        &self,
        cell_id: IVec3,
        density: &mut DensityField,
        mut edit: impl FnMut(UVec3, &mut DensityField),
    ) {
        let origin = cell_id.as_vec3() * CELL_SIZE as f32;
        let last = CELL_SIZE as u32;
        let min_local = (self.min - origin).ceil().as_uvec3();
        let max_local = (self.max - origin).floor().as_uvec3();

        for z in min_local.z.min(last)..=max_local.z.min(last) {
            for y in min_local.y.min(last)..=max_local.y.min(last) {
                for x in min_local.x.min(last)..=max_local.x.min(last) {
                    edit(UVec3::new(x, y, z), density);
                }
            }
        }
    }
}

/// A density-space edit: writes the covered corners of the cell's
/// [`DensityField`], then reclassifies the whole cell from density. The
/// reclassification regenerates all bricks and materials, so any voxel-level
/// work in the cell (per-voxel materials, mesh flags) is destroyed — apply
/// voxel edits after density edits.
pub struct DensityEdit {
    region: WorldEdit,
    material: MaterialID,
    options: DensityClassifyOptions,
    op: Box<dyn Fn(UVec3, &mut DensityField) + Send + Sync>,
}

impl DensityEdit {
    pub fn new(
        region: WorldEdit,
        material: MaterialID,
        options: DensityClassifyOptions,
        op: impl Fn(UVec3, &mut DensityField) + Send + Sync + 'static,
    ) -> Self {
        Self {
            region,
            material,
            options,
            op: Box::new(op),
        }
    }
}

impl Edit for DensityEdit {
    fn covered_cells(&self) -> Vec<IVec3> {
        self.region.cells()
    }

    fn apply(&self, cell_id: IVec3, cell: &mut BrickHubCell) -> bool {
        if !self.region.overlaps_cell(cell_id) {
            return false;
        }
        let region = self.region;
        let op = &*self.op;
        cell.apply_density_edit(
            |density| {
                region.apply_to_cell(cell_id, density, |corner, field| op(corner, field));
            },
            self.material,
            self.options,
        );
        true
    }
}

/// A voxel-space edit: fills a world-space box with a material, either as
/// per-voxel mesh-selection flags or as a brick-level mesh flag over the
/// touched bricks. Never touches the cell's density field.
#[derive(Clone, Copy, Debug)]
pub struct VoxelBoxEdit {
    pub min: Vec3,
    pub max: Vec3,
    pub material: MaterialID,
    pub mesh_flag: u32,
    pub voxel_mesh_flags: bool,
}

impl VoxelBoxEdit {
    pub fn new(min: Vec3, max: Vec3, material: MaterialID, mesh_flag: u32) -> Self {
        Self {
            min: min.min(max),
            max: min.max(max),
            material,
            mesh_flag,
            voxel_mesh_flags: false,
        }
    }

    pub fn with_voxel_mesh_flags(mut self) -> Self {
        self.voxel_mesh_flags = true;
        self
    }

    pub fn cells(&self) -> Vec<IVec3> {
        WorldEdit::new(self.min, self.max).cells()
    }

    pub fn apply_to_cell(&self, cell_id: IVec3, cell: &mut BrickHubCell) {
        let size = CELL_SIZE as f32;
        let origin = cell_id.as_vec3() * size;
        let min_local = self.min - origin;
        let max_local = self.max - origin;
        if min_local.x >= size
            || min_local.y >= size
            || min_local.z >= size
            || max_local.x < 0.0
            || max_local.y < 0.0
            || max_local.z < 0.0
        {
            return;
        }

        let edge = Vec3::splat(size - 1.0);
        let lo = min_local.max(Vec3::ZERO).min(edge).ceil().as_uvec3();
        let hi = max_local.max(Vec3::ZERO).min(edge).floor().as_uvec3();
        if lo.x > hi.x || lo.y > hi.y || lo.z > hi.z {
            return;
        }
        let material = if self.voxel_mesh_flags {
            crate::cpu::material::with_voxel_mesh_flag(self.material, true)
        } else {
            self.material
        };
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                for z in lo.z..=hi.z {
                    // `insert` takes world cell coordinates (y-up) directly.
                    cell.insert(UVec3::new(x, y, z), material);
                }
            }
        }
        if !self.voxel_mesh_flags {
            let brick_min = UVec3::new(lo.x / 8, lo.y / 8, lo.z / 8);
            let brick_max = UVec3::new(hi.x / 8, hi.y / 8, hi.z / 8);
            cell.set_brick_mesh_flag_box(
                brick_min,
                brick_max - brick_min + UVec3::ONE,
                self.mesh_flag,
            );
        }
    }
}

impl Edit for VoxelBoxEdit {
    fn covered_cells(&self) -> Vec<IVec3> {
        self.cells()
    }

    fn apply(&self, cell_id: IVec3, cell: &mut BrickHubCell) -> bool {
        if !WorldEdit::new(self.min, self.max).overlaps_cell(cell_id) {
            return false;
        }
        self.apply_to_cell(cell_id, cell);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sources::{ComposeOp, DensityComposer, Heightfield};
    use sns_helper::prelude::NoiseSettings;
    use std::collections::HashSet;

    const ISOLEVEL: f32 = 0.0;
    const BRICK_MESH_FLAG: u32 = 1;

    fn base_composer() -> DensityComposer {
        DensityComposer::new().with_source(
            Heightfield::new(
                NoiseSettings::new(0.05, 2, 0.5, 2.0),
                1122,
                31.5 * 12.0,
                20.0,
                2,
            ),
            ComposeOp::Union,
            0.0,
        )
    }

    fn build_cell(composer: &DensityComposer, origin: IVec3) -> BrickHubCell {
        let mut cell = BrickHubCell::default();
        cell.from_density(
            |corner| composer.sample_cell(origin, corner),
            MaterialID::default(),
            DensityClassifyOptions::with_partial_brick_flag(ISOLEVEL, BRICK_MESH_FLAG),
        );
        cell
    }

    fn admit_grid(hub: &mut crate::BrickHub, ids: &[IVec3]) {
        for cell_id in ids {
            let handle = hub.get_or_admit_cell(*cell_id, *cell_id, 0).unwrap();
            handle
                .with_mut(|cell| *cell = build_cell(&base_composer(), *cell_id))
                .unwrap();
            handle.with_mut(|cell| cell.clear_dirty_ranges()).unwrap();
        }
    }

    #[test]
    fn world_edit_maps_to_overlapping_cells_and_local_corners() {
        let region = WorldEdit::new(Vec3::new(60.0, 10.0, 60.0), Vec3::new(70.0, 20.0, 70.0));
        let cells = region.cells();
        assert!(cells.contains(&IVec3::ZERO));
        assert!(cells.contains(&IVec3::X));

        let mut density = DensityField::default();
        region.apply_to_cell(IVec3::ZERO, &mut density, |corner, field| {
            field.set_corner(corner, 1.0);
        });
        assert_eq!(density.corner(UVec3::new(64, 10, 64)), 1.0);
    }

    #[test]
    fn apply_edits_dirties_only_overlapping_cells() {
        let mut hub = crate::BrickHub::new();
        let ids: Vec<IVec3> = (-1..=1)
            .flat_map(|x| (-1..=1).map(move |z| IVec3::new(x, 0, z)))
            .collect();
        admit_grid(&mut hub, &ids);

        // Carve a region centred on the origin: it spans four x/z cells.
        let region = WorldEdit::new(Vec3::new(-8.0, 8.0, -8.0), Vec3::new(8.0, 24.0, 8.0));
        let touched: HashSet<IVec3> = region.cells().into_iter().collect();
        assert_eq!(touched.len(), 4);

        let edit = DensityEdit::new(
            region,
            1,
            DensityClassifyOptions::with_partial_brick_flag(ISOLEVEL, BRICK_MESH_FLAG),
            |corner, field| {
                field.set_corner(corner, 1.0);
            },
        );
        let report = hub.apply_edits(&[Box::new(edit)]).unwrap();
        assert_eq!(report.touched.len(), 4);
        assert_eq!(
            report.touched.iter().copied().collect::<HashSet<_>>(),
            touched
        );
        assert!(report.missing.is_empty());

        for cell_id in &ids {
            let handle = hub.get_or_admit_cell(*cell_id, *cell_id, 0).unwrap();
            let dirty = handle
                .with(|cell| cell.dirty_ranges().density.is_some())
                .unwrap();
            assert_eq!(dirty, touched.contains(cell_id), "cell {cell_id:?}");
        }
    }

    #[test]
    fn apply_edits_reports_missing_cells_without_admitting_them() {
        let mut hub = crate::BrickHub::new();
        let region = WorldEdit::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(70.0, 8.0, 8.0));
        let edit = DensityEdit::new(
            region,
            1,
            DensityClassifyOptions::with_partial_brick_flag(ISOLEVEL, BRICK_MESH_FLAG),
            |corner, field| {
                field.set_corner(corner, 1.0);
            },
        );
        let report = hub.apply_edits(&[Box::new(edit)]).unwrap();
        assert_eq!(report.touched.len(), 0);
        assert_eq!(report.missing.len(), region.cells().len());
        for id in region.cells() {
            assert!(
                hub.cell_key(id).is_none(),
                "cell {id:?} must not be admitted"
            );
        }
    }

    #[test]
    fn voxel_box_edit_stamps_voxel_material_through_the_trait() {
        let mut hub = crate::BrickHub::new();
        admit_grid(&mut hub, &[IVec3::ZERO]);

        let origin = Vec3::ZERO;
        let edit = VoxelBoxEdit::new(
            origin + Vec3::new(10.0, 10.0, 10.0),
            origin + Vec3::new(20.0, 20.0, 20.0),
            2,
            0,
        )
        .with_voxel_mesh_flags();
        let report = hub.apply_edits(&[Box::new(edit)]).unwrap();
        assert_eq!(report.touched, vec![IVec3::ZERO]);
        assert!(report.missing.is_empty());

        let handle = hub.get_or_admit_cell(IVec3::ZERO, IVec3::ZERO, 0).unwrap();
        // The stamp must land at the world coordinates the edit named, read
        // back through the GPU-convention occupancy query...
        let occupied = handle
            .with(|cell| cell.map().voxel_is_occupied(UVec3::new(15, 15, 15)))
            .unwrap();
        assert!(
            occupied,
            "stamped voxel must be occupied at its world position"
        );
        // ...and the material must roundtrip through the same convention.
        let material = handle
            .with(|cell| cell.map().voxel_material(UVec3::new(15, 15, 15)))
            .unwrap();
        assert_eq!(
            material,
            Some(crate::cpu::material::with_voxel_mesh_flag(2, true))
        );
    }
}
