//! World-space edits: one [`Edit`] trait the hub dispatches as a batch
//! ([`crate::BrickHub::apply_edits`]). Mutation spaces stay separate types —
//! a density edit reclassifies the bricks its region touches from its
//! density field (destroying voxel-level work there, preserving it
//! elsewhere), while voxel edits never touch density — so ordering is
//! the caller's explicit choice.

use crate::cell::BrickHubCell;
use crate::consts::{CELL_SIZE, MaterialID};
use crate::generation::density::{DensityClassifyOptions, DensityField};
use bevy_math::{IVec2, IVec3, UVec3, Vec3};
use sns_helper::prelude::oob_range;

/// A world-space mutation applicable to one [`Cell`](crate::cell::BrickHubCell).
/// `apply` returns whether the cell was actually touched; the hub folds that
/// into its dirty tracking and the batch report.
pub trait Edit: Send + Sync {
    /// Cells the edit may cover. The hub skips the ones that are not resident.
    fn covered_cells(&self) -> Vec<IVec3>;
    /// Applies the edit to one cell. Returns `true` when the cell's contents
    /// changed (or at least its covered region overlapped, for region edits).
    fn apply(&self, cell_id: IVec3, cell: &mut BrickHubCell) -> bool;

    /// Whether this edit only writes density corners and defers its
    /// reclassify to `finish_batched` (see `DensityEdit`). The hub flushes
    /// a pending finish before the next non-density edit on the same cell
    /// and at the end of that cell's edit list, preserving slice order.
    fn is_density_write(&self) -> bool {
        false
    }

    /// Batched apply used by the hub's per-cell grouping. Defaults to
    /// `apply`; density writes override to skip the rebuild (deferred to
    /// `finish_batched`) so consecutive density edits on one cell rebuild
    /// once instead of once per edit.
    fn apply_batched(&self, cell_id: IVec3, cell: &mut BrickHubCell) -> bool {
        self.apply(cell_id, cell)
    }

    /// Flushes deferred work from `apply_batched` for one cell. Called by
    /// the hub before the next non-density edit on that cell and at the
    /// end of its edit list. Default: nothing deferred.
    fn finish_batched(&self, _cell_id: IVec3, _cell: &mut BrickHubCell) {}

    /// World-space bounding box the edit may touch, if it has one. The hub
    /// uses it to prune covered-cell enumeration through the residency
    /// summary tree (see `CellStore::resident_cells_in_region`); edits
    /// without a region fall back to full `covered_cells` enumeration.
    fn region(&self) -> Option<(Vec3, Vec3)> {
        None
    }
}

/// A rectangular range of covered cells that were not resident: section
/// (x/z) range inclusive × y-cell range inclusive. Pruned enumeration
/// aggregates missing volume into these regions instead of listing every
/// cell (a world-scale brush would otherwise materialize millions).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MissingRegion {
    pub section_min: IVec2,
    pub section_max: IVec2,
    pub y_cell_min: i32,
    pub y_cell_max: i32,
}

impl MissingRegion {
    pub fn cell_count(&self) -> u64 {
        let sections = (self.section_max.x - self.section_min.x + 1) as i64
            * (self.section_max.y - self.section_min.y + 1) as i64;
        let layers = (self.y_cell_max - self.y_cell_min + 1) as i64;
        (sections.max(0) * layers.max(0)) as u64
    }

    pub fn contains_cell(&self, cell: IVec3) -> bool {
        let s = IVec2::new(cell.x, cell.z);
        s.x >= self.section_min.x
            && s.x <= self.section_max.x
            && s.y >= self.section_min.y
            && s.y <= self.section_max.y
            && cell.y >= self.y_cell_min
            && cell.y <= self.y_cell_max
    }

    /// The single-cell region for one missing cell.
    pub fn single(cell: IVec3) -> Self {
        let section = IVec2::new(cell.x, cell.z);
        Self {
            section_min: section,
            section_max: section,
            y_cell_min: cell.y,
            y_cell_max: cell.y,
        }
    }
}

/// Outcome of a [`crate::BrickHub::apply_edits`] batch. `touched` holds every
/// cell the edits applied to (duplicated when several edits hit one cell),
/// in the original edit-major order. `missing_count`/`missing_regions`
/// describe covered cells that were not resident — generate them through
/// the normal pipeline and re-apply. For region edits the missing volume
/// is aggregated into [`MissingRegion`]s (summed `cell_count` equals
/// `missing_count`); for region-less edits each missing cell is its own
/// single-cell region, so the count matches the old per-cell listing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EditReport {
    pub touched: Vec<IVec3>,
    pub missing_count: u64,
    pub missing_regions: Vec<MissingRegion>,
    /// Covered cells that were not resident (and not admitted tile
    /// cells) whose edits were queued in the pending-edit journal
    /// instead of being dropped; they replay on generation/admission.
    /// `missing_count` still counts them (they were not applied now).
    pub journaled_count: u64,
    /// Journal entries dropped by the pending-edit bound during this
    /// call (oldest-first eviction, or immediate drop when the bound
    /// is 0). Each unit is one (cell, edit) pair that will never apply.
    pub journal_evicted_count: u64,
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
        if oob_range(min_local.as_ivec3(), max_local.as_ivec3(), last.as_ivec3()) {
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
/// [`DensityField`], then reclassifies only the bricks the region touches
/// from density. Voxel-level work (per-voxel materials, mesh flags) inside
/// touched bricks is regenerated from density and destroyed; work in
/// untouched bricks is preserved — apply voxel edits after density edits
/// when they target the same bricks.
pub struct DensityEdit {
    region: WorldEdit,
    material: MaterialID,
    options: DensityClassifyOptions,
    op: Box<dyn Fn(UVec3, &mut DensityField) + Send + Sync>,
}

impl DensityEdit {
    fn write_corners(&self, cell_id: IVec3, cell: &mut BrickHubCell) {
        let region = self.region;
        let op = &*self.op;
        cell.apply_density_writes(|density| {
            region.apply_to_cell(cell_id, density, |corner, field| op(corner, field));
        });
    }

    /// Raw brick coords whose 9^3 corner blocks intersect this edit's
    /// clamped local corner range in `cell_id` — the bricks an incremental
    /// reclassify must rebuild (a corner on a brick boundary belongs to
    /// both neighbors, so boundary bricks are included).
    fn touched_bricks(&self, cell_id: IVec3) -> Vec<UVec3> {
        use crate::consts::BRICKMAP_SIZE;
        let origin = cell_id.as_vec3() * CELL_SIZE as f32;
        let last = Vec3::splat(CELL_SIZE as f32 - 1.0);
        let lo = (self.region.min - origin).max(Vec3::ZERO).ceil();
        let hi = (self.region.max - origin).max(Vec3::ZERO).min(last).floor();
        let mut touched = Vec::new();
        for bz in 0..BRICKMAP_SIZE as u32 {
            for by in 0..BRICKMAP_SIZE as u32 {
                for bx in 0..BRICKMAP_SIZE as u32 {
                    let (b, b_hi) = (
                        UVec3::new(bx, by, bz) * 8,
                        UVec3::new(bx, by, bz) * 8 + UVec3::splat(8),
                    );
                    if b.x as f32 <= hi.x
                        && b_hi.x as f32 >= lo.x
                        && b.y as f32 <= hi.y
                        && b_hi.y as f32 >= lo.y
                        && b.z as f32 <= hi.z
                        && b_hi.z as f32 >= lo.z
                    {
                        touched.push(UVec3::new(bx, by, bz));
                    }
                }
            }
        }
        touched
    }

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
        self.write_corners(cell_id, cell);
        let touched = self.touched_bricks(cell_id);
        cell.rebuild_from_density_bricks(&touched, self.material, self.options, true);
        true
    }

    fn is_density_write(&self) -> bool {
        true
    }

    fn apply_batched(&self, cell_id: IVec3, cell: &mut BrickHubCell) -> bool {
        if !self.region.overlaps_cell(cell_id) {
            return false;
        }
        self.write_corners(cell_id, cell);
        true
    }

    fn finish_batched(&self, cell_id: IVec3, cell: &mut BrickHubCell) {
        if !self.region.overlaps_cell(cell_id) {
            return;
        }
        let touched = self.touched_bricks(cell_id);
        // Interning is deferred: the hub flush interns once after all
        // pending density finishes for the cell.
        cell.rebuild_from_density_bricks(&touched, self.material, self.options, false);
    }

    fn region(&self) -> Option<(Vec3, Vec3)> {
        Some((self.region.min, self.region.max))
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
        if oob_range(
            min_local.as_ivec3(),
            max_local.as_ivec3(),
            IVec3::splat(size as i32),
        ) {
            return;
        }

        let edge = Vec3::splat(size - 1.0);
        let lo = min_local.max(Vec3::ZERO).min(edge).ceil().as_uvec3();
        let hi = max_local.max(Vec3::ZERO).min(edge).floor().as_uvec3();
        // Empty only when lo is strictly beyond hi on some axis; a box one
        // voxel thick (lo == hi) is a valid edit and must apply.
        if lo.x > hi.x || lo.y > hi.y || lo.z > hi.z {
            return;
        }
        let material = if self.voxel_mesh_flags {
            crate::material::allocator::with_voxel_mesh_flag(self.material, true)
        } else {
            self.material
        };

        // Brick-aligned interior: bricks fully inside [lo, hi] get the bulk
        // solid-fill path; the unaligned shell goes per-voxel below.
        let aligned_axis = |lo: u32, hi: u32| -> Option<(u32, u32)> {
            let first = lo.div_ceil(8);
            let last = hi.checked_sub(7)? / 8;
            (first <= last).then_some((first, last))
        };
        let aligned = match (
            aligned_axis(lo.x, hi.x),
            aligned_axis(lo.y, hi.y),
            aligned_axis(lo.z, hi.z),
        ) {
            (Some((x0, x1)), Some((y0, y1)), Some((z0, z1))) => {
                Some((UVec3::new(x0, y0, z0), UVec3::new(x1, y1, z1)))
            }
            _ => None,
        };
        if let Some((b_lo, b_hi)) = aligned {
            // World(raw) brick range -> packed (flip the y range).
            let packed_min = UVec3::new(b_lo.x, 7 - b_hi.y, b_lo.z);
            let packed_max = UVec3::new(b_hi.x, 7 - b_lo.y, b_hi.z);
            cell.fill_aligned_bricks(packed_min, packed_max, material);
        }

        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                for z in lo.z..=hi.z {
                    if let Some((b_lo, b_hi)) = aligned
                        && (b_lo.x..=b_hi.x).contains(&(x / 8))
                        && (b_lo.y..=b_hi.y).contains(&(y / 8))
                        && (b_lo.z..=b_hi.z).contains(&(z / 8))
                    {
                        continue;
                    }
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

/// A voxel-space removal edit: deletes every voxel in a world-space box
/// (the destructible-terrain primitive — no physics, just removal).
/// Mirrors [`VoxelBoxEdit`]'s bounds handling; never touches density.
#[derive(Clone, Copy, Debug)]
pub struct VoxelRemoveEdit {
    pub min: Vec3,
    pub max: Vec3,
}

impl VoxelRemoveEdit {
    pub fn new(min: Vec3, max: Vec3) -> Self {
        Self {
            min: min.min(max),
            max: min.max(max),
        }
    }

    pub fn cells(&self) -> Vec<IVec3> {
        WorldEdit::new(self.min, self.max).cells()
    }

    pub fn apply_to_cell(&self, cell_id: IVec3, cell: &mut BrickHubCell) {
        let size = CELL_SIZE as f32;
        let origin = cell_id.as_vec3() * size;
        let min_local = self.min - origin;
        let max_local = self.max - origin;
        if oob_range(
            min_local.as_ivec3(),
            max_local.as_ivec3(),
            IVec3::splat(size as i32),
        ) {
            return;
        }
        let edge = Vec3::splat(size - 1.0);
        let lo = min_local.max(Vec3::ZERO).min(edge).ceil().as_uvec3();
        let hi = max_local.max(Vec3::ZERO).min(edge).floor().as_uvec3();
        if lo.x > hi.x || lo.y > hi.y || lo.z > hi.z {
            return;
        }
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                for z in lo.z..=hi.z {
                    cell.remove(UVec3::new(x, y, z));
                }
            }
        }
    }
}

impl Edit for VoxelRemoveEdit {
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

    fn region(&self) -> Option<(Vec3, Vec3)> {
        Some((self.min, self.max))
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

    fn region(&self) -> Option<(Vec3, Vec3)> {
        Some((self.min, self.max))
    }
}
