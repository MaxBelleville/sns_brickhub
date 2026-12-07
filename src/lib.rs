mod brick;
mod cell;
mod consts;
mod cpu;
pub mod edit;
mod gpu;
mod palette;
pub mod sources;

use bevy_math::{IVec2, IVec3, UVec3, Vec3};
use cpu::CellStore;
use cpu::density::{DensityClassifyOptions, DensityField};
use cpu::residency::{SECTION_CELL_LAYERS, Section, section_of_cell};
use gpu::GpuStore;
use palette::{InvalidMaterialReference, MaterialPalette};
use std::collections::HashSet;

use cell::{
    BrickHubCell, CellAccessError, CellHandle, CellKey, GeneratedCell, GeneratedCellResult,
    GeneratedCellStatus, GenerationToken,
};

use sns_helper::prelude::{GpuCompletion, GpuDevice, GpuError};

use consts::MaterialID;
use edit::{Edit, EditReport};
use gpu::allocators::CellAllocation;
use gpu::device::GpuBufferHandles;

pub mod prelude {
    pub use crate::cell::{
        BrickHubCell, CellAccessError, CellBuildError, CellDirtyRanges, CellHandle, CellKey,
        CellSnapshot, GeneratedCell, GeneratedCellResult, GeneratedCellStatus, GenerationToken,
    };
    pub use crate::consts::*;
    pub use crate::cpu::density::{DensityClassifyOptions, DensityField};
    pub use crate::cpu::index::LodKind;
    pub use crate::edit::{DensityEdit, Edit, EditReport, VoxelBoxEdit, WorldEdit};
    pub use crate::sources::{
        CellHeightfield, ComposeOp, DensityComposer, DensitySource, Heightfield, NoiseCaves,
        box_sdf, noise_fbm, sphere,
    };
    pub use crate::{BrickHub, BrickHubError, BrickhubError, Error, SectionGeneration};

    pub use crate::cpu::residency::{
        CLIPMAP_RINGS, ClipmapRing, SECTION_CELL_LAYERS, Section, SectionResidencyDecision,
        classify_ring, classify_section, section_cell, section_of_cell,
    };

    pub use crate::cpu::map::{BrickMap, FillMode};
    pub use crate::cpu::material::{
        MaterialKind, color_index, encode_material, material_kind, property_index, solid_material,
        voxel_mesh_flag, with_voxel_mesh_flag,
    };
    pub use crate::gpu::allocators::CellAllocation;
    pub use crate::gpu::device::{BufferGrowthSnapshot, GpuBufferHandles, buffer_growth_snapshot};
    pub use crate::gpu::grid::{
        CellDescriptor, CellGridBounds, CellGridError, CellGridTable, serialize_cell_allocation,
        serialize_cell_allocations,
    };
    pub use crate::gpu::scheduler::{MigrationBuffer, MigrationResolveError};
    pub use crate::palette::{
        InvalidMaterialReference, MaterialPalette, MaterialPaletteError, MaterialReferenceError,
        PaletteMaterials,
    };
}

#[inline]
pub fn voxel_to_index(voxel: UVec3, dimensions: UVec3) -> u32 {
    assert!(dimensions.x > 0 && dimensions.y > 0 && dimensions.z > 0);

    let x = voxel.x % dimensions.x;
    let y = voxel.y % dimensions.y;
    let z = voxel.z % dimensions.z;

    x + dimensions.x * y + dimensions.x * dimensions.y * z
}

#[inline]
pub fn index_to_voxel(index: u32, dimensions: UVec3) -> UVec3 {
    assert!(dimensions.x > 0 && dimensions.y > 0 && dimensions.z > 0);

    let plane = dimensions.x * dimensions.y;
    UVec3::new(
        index % dimensions.x,
        (index / dimensions.x) % dimensions.y,
        index / plane,
    )
}

pub fn flip_y_vec(vec: UVec3, scale: u32) -> UVec3 {
    UVec3::new(vec.x, flip_y(vec.y, scale), vec.z)
}

#[inline]
pub fn flip_y(y: u32, height: u32) -> u32 {
    assert!(height > 0 && y < height);
    height - 1 - y
}

#[inline]
pub fn box_dim(min: UVec3, max: UVec3) -> UVec3 {
    UVec3::new(max.x - min.x + 1, max.y - min.y + 1, max.z - min.z + 1)
}

#[inline]
pub fn oob(point: IVec3, dimensions: IVec3) -> bool {
    point.x < 0
        || point.y < 0
        || point.z < 0
        || point.x >= dimensions.x
        || point.y >= dimensions.y
        || point.z >= dimensions.z
}

#[inline]
pub fn past_roof(point: IVec3, dimensions: IVec3) -> bool {
    // True only when a coordinate is strictly beyond the last valid index.
    point.x >= dimensions.x || point.y >= dimensions.y || point.z >= dimensions.z
}

#[inline]
pub fn clamp_to_pos(point: IVec3, dimensions: IVec3) -> UVec3 {
    assert!(dimensions.x > 0 && dimensions.y > 0 && dimensions.z > 0);

    UVec3::new(
        point.x.clamp(0, dimensions.x - 1) as u32,
        point.y.clamp(0, dimensions.y - 1) as u32,
        point.z.clamp(0, dimensions.z - 1) as u32,
    )
}

#[derive(Debug)]
pub enum BrickHubError {
    Gpu(GpuError),
    Allocation(gpu::allocators::AllocationError),
    MigrationResolve(gpu::scheduler::MigrationResolveError),
    CellGrid(gpu::grid::CellGridError),
    CellPoisoned(IVec3),
    MissingAllocation(IVec3),
    MissingCell(IVec3),
    CellEvicting(IVec3),
    CellAccess(CellAccessError),
    InvalidMaterial {
        material: MaterialID,
        reason: String,
    },
}

struct CompactionFailure {
    error: BrickHubError,
    uncertain_cells: HashSet<IVec3>,
}

impl CompactionFailure {
    fn safe(error: BrickHubError) -> Self {
        Self {
            error,
            uncertain_cells: HashSet::new(),
        }
    }
}

impl From<GpuError> for BrickHubError {
    fn from(error: GpuError) -> Self {
        Self::Gpu(error)
    }
}
impl From<gpu::allocators::AllocationError> for BrickHubError {
    fn from(error: gpu::allocators::AllocationError) -> Self {
        Self::Allocation(error)
    }
}
impl From<gpu::scheduler::MigrationResolveError> for BrickHubError {
    fn from(error: gpu::scheduler::MigrationResolveError) -> Self {
        Self::MigrationResolve(error)
    }
}
impl From<gpu::grid::CellGridError> for BrickHubError {
    fn from(error: gpu::grid::CellGridError) -> Self {
        Self::CellGrid(error)
    }
}
impl From<CellAccessError> for BrickHubError {
    fn from(error: CellAccessError) -> Self {
        Self::CellAccess(error)
    }
}

/// Bundle of generation tokens for every cell in a vertical section. With
/// `SECTION_CELL_LAYERS = 1` it holds a single token; the type is already shaped
/// for sections that own several stacked cells.
#[derive(Clone, Debug)]
pub struct SectionGeneration {
    pub section: Section,
    pub tokens: Vec<GenerationToken>,
}

impl SectionGeneration {
    pub fn primary_token(&self) -> GenerationToken {
        self.tokens[0]
    }
}

pub type Error = BrickHubError;
pub type BrickhubError = BrickHubError;

#[derive(Default)]
pub struct BrickHub {
    cpu: CellStore,
    gpu: GpuStore,
    palette: MaterialPalette,
    allocations_dirty: bool,
    /// Sections whose cells never need a GPU density range (e.g. coarse
    /// heightmap sections driven by compact CPU heights). Populated by the
    /// renderer; checked on each admission.
    no_density_sections: HashSet<IVec2>,
    /// When true, the caller owns wanted-set residency and explicit eviction
    /// (`begin_evict` / `process_evictions`), so `begin_section_generation` and
    /// `commit_generated_sections` skip `classify_section` gating and
    /// `ResidencyManager`'s per-ring LRU auto-eviction.
    external_residency: bool,
}

impl BrickHub {
    pub fn new() -> Self {
        Self::default()
    }

    /// Configures whether the caller manages section residency externally
    /// (wanted-set streaming). When `true`, `begin_section_generation` and
    /// `commit_generated_sections` accept sections at any distance and never
    /// auto-evict resident cells via the internal per-ring LRU.
    pub fn set_external_residency(&mut self, external: bool) {
        self.external_residency = external;
    }

    pub fn external_residency(&self) -> bool {
        self.external_residency
    }

    /// When false, no GPU density range is admitted for newly uploaded cells
    /// and the density buffer is kept at a one-word placeholder. Use this for
    /// consumers that never sample density (e.g. blocky voxel meshing with
    /// compact CPU heightmap heights). The CPU-side density field is unchanged
    /// and remains available for CPU-side classification and queries.
    pub fn set_gpu_density_enabled(&mut self, enabled: bool) {
        self.gpu.set_density_enabled(enabled);
        self.allocations_dirty = true;
    }

    /// Pre-grows the GPU allocation ranges so up to `cells` cells (of which
    /// `density_cells` bear a density range) can be admitted without extending
    /// capacity. Capacity extensions are what make `flush` synchronously grow
    /// (and copy, and wait on) the GPU buffers — hundreds of ms once the
    /// buffers are large — so reserving the known worst case (the populated
    /// clipmap) up front keeps steady-state play free of growth stalls. The
    /// buffers themselves reach the reserved size on the next `flush`; call
    /// this before the first admissions so that growth is a single allocation
    /// instead of a copy ladder.
    pub fn reserve_gpu_capacity(&mut self, cells: usize, density_cells: usize) {
        self.gpu.reserve_cells(cells, density_cells);
    }

    /// Marks sections whose cells do not need a GPU density allocation. Cells
    /// admitted afterwards skip that range; already-admitted cells keep theirs
    /// until evicted/re-admitted. Passing an empty set re-enables density for
    /// every section.
    pub fn set_no_density_sections(&mut self, sections: HashSet<IVec2>) {
        self.no_density_sections = sections;
    }

    fn density_enabled_for(&self, id: IVec3) -> bool {
        self.gpu.density_enabled() && !self.no_density_sections.contains(&section_of_cell(id))
    }

    /// Whether any CPU cells have pending delta uploads.
    pub fn has_pending_uploads(&self) -> bool {
        self.cpu.has_pending_uploads()
    }

    /// True while a generation job for `id` is in flight. Recenter/rotation
    /// fill must skip such cells: starting a second job supersedes the first
    /// token and throws away its result (`GeneratedCellStatus::Stale`).
    pub fn has_pending_generation(&self, id: IVec3) -> bool {
        self.cpu.has_pending_generation(id)
    }

    /// Whether residency or GPU cell allocation ranges changed since last cleared.
    pub fn allocations_dirty(&self) -> bool {
        self.allocations_dirty
    }

    /// True if either uploads or cell allocations need GPU synchronization.
    pub fn is_dirty(&self) -> bool {
        self.has_pending_uploads() || self.allocations_dirty
    }

    /// Clears the allocations dirty flag after reading and serializing them.
    pub fn clear_allocations_dirty(&mut self) {
        self.allocations_dirty = false;
    }

    /// The color and per-kind property buffers packed material references resolve
    /// against; the hub stores and serializes them but never interprets them.
    pub fn material_palette(&self) -> &MaterialPalette {
        &self.palette
    }

    pub fn material_palette_mut(&mut self) -> &mut MaterialPalette {
        &mut self.palette
    }

    /// Validates every material reference used by resident cells against the stored
    /// palette, returning one entry per invalid reference (empty result = all valid).
    pub fn validate_used_materials(&self) -> Result<Vec<InvalidMaterialReference>, BrickHubError> {
        Ok(self
            .cpu
            .used_material_ids()?
            .into_iter()
            .filter_map(|material| {
                self.palette
                    .validate_material(material)
                    .err()
                    .map(|reason| InvalidMaterialReference { material, reason })
            })
            .collect())
    }

    /// Fast path: returns `true` if any used material reference is invalid.
    pub fn has_invalid_materials(&self) -> Result<bool, BrickHubError> {
        Ok(self
            .cpu
            .used_material_ids()?
            .into_iter()
            .any(|material| self.palette.validate_material(material).is_err()))
    }

    pub fn get_or_admit_cell(
        &mut self,
        id: IVec3,
        view_cell: IVec3,
        frame: u64,
    ) -> Option<CellHandle> {
        let ring = self.cpu.classify_ring(id, view_cell)?;

        if !self.cpu.contains(id) {
            match self.cpu.admit(id, ring, frame) {
                cpu::residency::ResidencyDecision::Admit => {
                    self.cpu.finish_generation(id);
                    self.cpu.insert_cell(id, BrickHubCell::default());
                    let density = self.density_enabled_for(id);
                    self.gpu.admit_cell(id, ring, density);
                    self.allocations_dirty = true;
                }

                cpu::residency::ResidencyDecision::EvictAndAdmit(evict_id) => {
                    if !self.unload_cell(evict_id).unwrap_or(false) {
                        self.cpu.restore_admission(id, ring, evict_id, frame);
                        return None;
                    }
                    self.cpu.finish_generation(id);
                    self.cpu.insert_cell(id, BrickHubCell::default());
                    let density = self.density_enabled_for(id);
                    self.gpu.admit_cell(id, ring, density);
                    self.allocations_dirty = true;
                }

                cpu::residency::ResidencyDecision::Reject => {
                    return None;
                }
            }
        } else if self.cell_key(id).is_some() {
            self.cpu.touch(id, ring, frame);
        } else {
            return None;
        }

        self.cpu.cell_handle(id)
    }

    /// Starts a CPU generation job without reserving residency or GPU memory.
    /// A newer request for the same cell invalidates any earlier token.
    pub fn begin_generation(&mut self, id: IVec3, view_cell: IVec3) -> Option<GenerationToken> {
        if self.cpu.contains(id) {
            return None;
        }
        self.cpu.begin_generation(id, view_cell)
    }

    /// Invalidates a queued or running generation job if its token is still current.
    pub fn cancel_generation(&mut self, token: GenerationToken) -> bool {
        self.cpu.cancel_generation(token)
    }

    /// Installs completed worker results serially, updating residency and GPU allocation
    /// metadata on the coordinator thread. Results whose tickets or residency are stale drop.
    pub fn commit_generated_cells(
        &mut self,
        generated: impl IntoIterator<Item = GeneratedCell>,
        view_cell: IVec3,
        frame: u64,
    ) -> Vec<GeneratedCellResult> {
        let mut results = Vec::new();

        for generated in generated {
            let token = generated.token();
            let id = token.id();

            if !self.cpu.generation_is_current(token) {
                results.push(GeneratedCellResult {
                    id,
                    status: GeneratedCellStatus::Stale,
                });
                continue;
            }

            self.cpu.finish_generation(id);

            let Some(ring) = self.cpu.classify_ring(id, view_cell) else {
                results.push(GeneratedCellResult {
                    id,
                    status: GeneratedCellStatus::OutsideResidency,
                });
                continue;
            };

            if self.cell_key(id).is_some() {
                results.push(GeneratedCellResult {
                    id,
                    status: GeneratedCellStatus::AlreadyResident,
                });
                continue;
            }

            if self.cpu.has_pending_eviction(id) {
                results.push(GeneratedCellResult {
                    id,
                    status: GeneratedCellStatus::EvictionPending,
                });
                continue;
            }

            let status = match self.cpu.admit(id, ring, frame) {
                cpu::residency::ResidencyDecision::Admit => GeneratedCellStatus::Committed,
                cpu::residency::ResidencyDecision::EvictAndAdmit(evict_id) => {
                    if !self.unload_cell(evict_id).unwrap_or(false) {
                        self.cpu.restore_admission(id, ring, evict_id, frame);
                        results.push(GeneratedCellResult {
                            id,
                            status: GeneratedCellStatus::EvictionPending,
                        });
                        continue;
                    }
                    GeneratedCellStatus::Committed
                }
                cpu::residency::ResidencyDecision::Reject => {
                    results.push(GeneratedCellResult {
                        id,
                        status: GeneratedCellStatus::RejectedByResidency,
                    });
                    continue;
                }
            };
            let cell = generated.cell();
            // Validate materials against stored palette on admission
            for material in cell.map().used_material_ids() {
                if let Err(reason) = self.palette.validate_material(material) {
                    eprintln!(
                        "Invalid material reference in cell {:?}: material {}, reason: {:?}",
                        id, material, reason
                    );
                }
            }
            self.cpu.insert_cell(id, cell);
            let density = self.density_enabled_for(id);
            self.gpu.admit_cell(id, ring, density);
            self.allocations_dirty = true;
            results.push(GeneratedCellResult { id, status });
        }
        results
    }

    /// Starts a CPU generation job for a whole vertical section. The section is
    /// classified in 2D, so altitude never changes which sections are generated.
    pub fn begin_section_generation(
        &mut self,
        section: Section,
        view_section: IVec2,
        _frame: u64,
    ) -> Option<SectionGeneration> {
        if !self.external_residency {
            self.cpu.classify_section(section.id, view_section)?;
        }
        let mut tokens = Vec::with_capacity(section.cell_count as usize);
        for id in section.cell_ids() {
            if self.cpu.contains(id) {
                return None; // generate/evict the column as a unit
            }
            tokens.push(self.cpu.begin_generation_unchecked(id)?);
        }
        if tokens.is_empty() {
            return None;
        }
        Some(SectionGeneration { section, tokens })
    }

    /// Commits worker results using section residency. Results are still
    /// individual `GeneratedCell`s (the worker API is per cell), but LRU and
    /// eviction decisions are made per x/z section.
    pub fn commit_generated_sections(
        &mut self,
        generated: impl IntoIterator<Item = GeneratedCell>,
        _view_section: IVec2,
        frame: u64,
    ) -> Vec<GeneratedCellResult> {
        let mut results = Vec::new();
        for generated in generated {
            let token = generated.token();
            let id = token.id();
            let section = Section {
                id: section_of_cell(id),
                y_base: id.y,
                cell_count: SECTION_CELL_LAYERS,
            };

            if !self.cpu.generation_is_current(token) {
                results.push(GeneratedCellResult {
                    id,
                    status: GeneratedCellStatus::Stale,
                });
                continue;
            }
            self.cpu.finish_generation(id);

            // Use the ring pre-computed by the generation worker instead of
            // re-classifying under the mutex. `None` means the section was
            // outside residency when generation started (ignored when external
            // residency owns the wanted set).
            let ring = if self.external_residency {
                generated.ring().unwrap_or(0)
            } else {
                let Some(ring) = generated.ring() else {
                    results.push(GeneratedCellResult {
                        id,
                        status: GeneratedCellStatus::OutsideResidency,
                    });
                    continue;
                };
                ring
            };
            if self.cell_key(id).is_some() {
                results.push(GeneratedCellResult {
                    id,
                    status: GeneratedCellStatus::AlreadyResident,
                });
                continue;
            }
            if self.cpu.has_pending_eviction(id) {
                results.push(GeneratedCellResult {
                    id,
                    status: GeneratedCellStatus::EvictionPending,
                });
                continue;
            }

            let status = if self.external_residency {
                GeneratedCellStatus::Committed
            } else {
                match self
                    .cpu
                    .admit_section(section.id, ring, section.cell_count, frame)
                {
                    cpu::residency::SectionResidencyDecision::Admit => {
                        GeneratedCellStatus::Committed
                    }
                    cpu::residency::SectionResidencyDecision::EvictAndAdmit(evicted_id) => {
                        let evicted = Section {
                            id: evicted_id,
                            y_base: 0,
                            cell_count: SECTION_CELL_LAYERS,
                        };
                        if !self.unload_section(evicted) {
                            self.cpu
                                .restore_section_admission(section.id, ring, evicted_id, frame);
                            results.push(GeneratedCellResult {
                                id,
                                status: GeneratedCellStatus::EvictionPending,
                            });
                            continue;
                        }
                        GeneratedCellStatus::Committed
                    }
                    cpu::residency::SectionResidencyDecision::Reject => {
                        results.push(GeneratedCellResult {
                            id,
                            status: GeneratedCellStatus::RejectedByResidency,
                        });
                        continue;
                    }
                }
            };

            let cell = generated.cell();
            for material in cell.map().used_material_ids() {
                if let Err(reason) = self.palette.validate_material(material) {
                    eprintln!(
                        "Invalid material reference in cell {:?}: material {}, reason: {:?}",
                        id, material, reason
                    );
                }
            }
            self.cpu.insert_cell(id, cell);
            let density = self.density_enabled_for(id);
            self.gpu.admit_cell(id, ring, density);
            self.allocations_dirty = true;
            results.push(GeneratedCellResult { id, status });
        }
        results
    }

    /// Reserves (or touches) a whole section and returns one handle per cell.
    pub fn get_or_admit_section(
        &mut self,
        section: Section,
        view_section: IVec2,
        frame: u64,
    ) -> Option<Vec<CellHandle>> {
        let ring = self.cpu.classify_section(section.id, view_section)?;
        if self.cpu.section_resident(section) {
            self.cpu.touch_section(section.id, ring, frame);
        } else {
            match self
                .cpu
                .admit_section(section.id, ring, section.cell_count, frame)
            {
                cpu::residency::SectionResidencyDecision::Admit => {}
                cpu::residency::SectionResidencyDecision::EvictAndAdmit(evicted_id) => {
                    let evicted = Section {
                        id: evicted_id,
                        y_base: 0,
                        cell_count: SECTION_CELL_LAYERS,
                    };
                    if !self.unload_section(evicted) {
                        self.cpu
                            .restore_section_admission(section.id, ring, evicted_id, frame);
                        return None;
                    }
                }
                cpu::residency::SectionResidencyDecision::Reject => return None,
            }
            for id in section.cell_ids() {
                self.cpu.finish_generation(id);
                self.cpu.insert_cell(id, BrickHubCell::default());
                let density = self.density_enabled_for(id);
                self.gpu.admit_cell(id, ring, density);
            }
            self.allocations_dirty = true;
        }
        section
            .cell_ids()
            .iter()
            .map(|&id| self.cpu.cell_handle(id))
            .collect()
    }

    fn unload_section(&mut self, section: Section) -> bool {
        let mut ok = true;
        for id in section.cell_ids() {
            if self.cell_key(id).is_some() && !self.unload_cell(id).unwrap_or(false) {
                ok = false;
            }
        }
        ok
    }

    /// Starts eviction. Logical residency and new work stop immediately; GPU ranges remain
    /// allocated until `process_evictions` observes completion of all tracked submissions.
    pub fn begin_evict(&mut self, id: IVec3) -> Result<CellKey, BrickHubError> {
        let ring = self
            .gpu
            .allocation(id)
            .ok_or(BrickHubError::MissingAllocation(id))?
            .get_ring();
        let key = self.cpu.begin_evict(id, ring)?;
        self.gpu.cancel_cell_migrations(key);
        self.allocations_dirty = true;
        Ok(key)
    }

    /// Completes evictions whose tracked GPU submissions have finished. This never blocks;
    /// cells still referenced by in-flight work remain pending and keep their allocations.
    pub fn process_evictions(&mut self) -> Result<Vec<CellKey>, BrickHubError> {
        let keys = self.cpu.pending_eviction_keys();
        let mut completed = Vec::new();
        let mut first_error = None;
        for key in keys {
            match self.gpu.complete_eviction(key) {
                Ok(false) => continue,
                Err(error) => {
                    first_error.get_or_insert(BrickHubError::Gpu(error));
                    continue;
                }
                Ok(true) => {}
            }
            self.cpu.complete_eviction(key);
            completed.push(key);
        }
        if !completed.is_empty() {
            self.allocations_dirty = true;
        }
        if let Some(error) = first_error {
            return Err(error);
        }
        Ok(completed)
    }

    /// Convenience wrapper: starts eviction and polls completion once. Returns `false` while
    /// submitted GPU work still references the cell.
    pub fn unload_cell(&mut self, id: IVec3) -> Result<bool, BrickHubError> {
        let key = if let Some(key) = self
            .cpu
            .pending_eviction_keys()
            .into_iter()
            .find(|key| key.id == id)
        {
            key
        } else if !self.cpu.contains(id) {
            return Ok(true);
        } else {
            self.begin_evict(id)?
        };
        self.process_evictions()?;
        Ok(!self.cpu.has_pending_eviction_key(key))
    }

    /// Returns the handles current at the time of the call. Callers must fetch them again
    /// after any operation that may grow the shared buffers.
    pub fn gpu_buffer_handles(&self) -> Option<GpuBufferHandles> {
        self.gpu.buffer_handles()
    }

    /// Returns the current GPU ranges for a resident cell. Consumers should rebuild any
    /// dispatch metadata after compaction and stop using it once eviction begins.
    pub fn gpu_allocation(&self, id: IVec3) -> Option<CellAllocation> {
        self.cpu.cell_key(id)?;
        self.gpu.allocation(id)
    }

    /// Returns every global material ID referenced by an occupied voxel in a resident cell.
    pub fn used_material_ids(&self) -> Result<Vec<MaterialID>, BrickHubError> {
        self.cpu.used_material_ids()
    }

    /// Returns the current GPU allocation ranges for all resident cells.
    pub fn gpu_cell_allocations(&self) -> Result<Vec<(IVec3, CellAllocation)>, BrickHubError> {
        self.cpu
            .resident_cell_ids()?
            .into_iter()
            .map(|id| {
                self.gpu
                    .allocation(id)
                    .map(|allocation| (id, allocation))
                    .ok_or(BrickHubError::MissingAllocation(id))
            })
            .collect()
    }

    pub fn set_look_at(&mut self, look_at: Option<Vec3>) {
        self.cpu.set_look_at(look_at);
    }

    pub fn cell_key(&self, id: IVec3) -> Option<CellKey> {
        self.cpu.cell_key(id)
    }

    /// Edits a resident cell's density in place, reclassifies its bricks, and
    /// marks both the CPU cell and its GPU allocation dirty for the next flush.
    /// The callback receives cell-local corner coordinates (`0..=64` per axis).
    pub fn edit_cell(
        &mut self,
        id: IVec3,
        view_cell: IVec3,
        edit: impl FnOnce(&mut DensityField),
        material: MaterialID,
        options: DensityClassifyOptions,
    ) -> Result<(), BrickHubError> {
        let handle = self
            .get_or_admit_cell(id, view_cell, 0)
            .ok_or(BrickHubError::MissingCell(id))?;
        handle
            .with_mut(|cell| {
                cell.apply_density_edit(edit, material, options);
            })
            .map_err(BrickHubError::CellAccess)?;
        // Brick and index ranges may have been reallocated by the rebuild.
        self.allocations_dirty = true;
        Ok(())
    }

    /// Applies world-space edits as one hub operation over their covered
    /// cells. Only resident cells are touched; covered cells that are not
    /// resident are reported in [`EditReport::missing`] and left alone (no
    /// admission, no fallback fill) — generate them through the normal
    /// pipeline and re-apply. Cells may appear multiple times in `touched`
    /// when several edits cover them.
    pub fn apply_edits(&mut self, edits: &[Box<dyn Edit>]) -> Result<EditReport, BrickHubError> {
        let mut report = EditReport::default();
        for edit in edits {
            for id in edit.covered_cells() {
                let Some(handle) = self.cpu.cell_handle(id) else {
                    report.missing.push(id);
                    continue;
                };
                let touched = handle
                    .with_mut(|cell| edit.apply(id, cell))
                    .map_err(BrickHubError::CellAccess)?;
                if touched {
                    report.touched.push(id);
                }
            }
        }
        if !report.touched.is_empty() {
            // Brick and index ranges may have been reallocated by the rebuild.
            self.allocations_dirty = true;
        }
        Ok(report)
    }

    /// Associates a submitted render/compute operation with every cell whose GPU allocation
    /// it references. Eviction waits for this token before reclaiming those ranges.
    pub fn track_gpu_use(
        &mut self,
        cells: &[CellKey],
        completion: Box<dyn GpuCompletion>,
    ) -> Result<(), BrickHubError> {
        if cells.is_empty() {
            completion.wait()?;
            return Ok(());
        }
        let validation = self.cpu.validate_gpu_uses(cells);
        self.gpu.track_gpu_use(cells, completion);
        validation
    }

    /// Coordinates CPU snapshots with the GPU store while keeping the public API stable.
    pub fn flush(&mut self, gpu: &dyn GpuDevice) -> Result<(), BrickHubError> {
        let _span = tracing::info_span!("hub_flush").entered();
        self.gpu.ensure_capacity(gpu)?;
        let _snap_span = tracing::info_span!("hub_snapshot_uploads").entered();
        let snapshots = self.cpu.snapshot_uploads()?;
        drop(_snap_span);
        let outcome = self.gpu.flush_snapshots(snapshots, &self.cpu, gpu);
        let restore_error = self
            .cpu
            .restore_snapshot_ranges(&outcome.restore_snapshots)
            .err();
        match outcome.error.or(restore_error) {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// Compacts GPU allocations independently of ordinary delta flushing. Dirty CPU edits
    /// remain tracked and will upload to the new allocation on the next `flush`.
    pub fn compact(&mut self, gpu: &dyn GpuDevice) -> Result<(), BrickHubError> {
        let result = self.gpu.compact(&self.cpu, gpu);
        self.allocations_dirty = true;
        result
    }
}

#[cfg(test)]
mod coordinate_tests {
    use super::flip_y;

    #[test]
    fn flip_y_reflects_coordinates_and_is_its_own_inverse() {
        for height in [1, 8, 64] {
            for y in 0..height {
                let flipped = flip_y(y, height);
                assert_eq!(flipped, height - 1 - y);
                assert_eq!(flip_y(flipped, height), y);
            }
        }
    }
}

#[cfg(test)]
mod edit_tests {
    use super::*;
    use crate::sources::{CellHeightfield, ComposeOp, DensityComposer};
    use bevy_math::{IVec2, IVec3, UVec3};

    #[test]
    fn external_residency_does_not_auto_evict_when_ring_overflows() {
        let mut hub = BrickHub::new();
        hub.set_external_residency(true);
        let view = IVec2::ZERO;
        // More than ring 0's 49-section budget, plus a section outside CLIPMAP_RINGS.
        let mut sections: Vec<IVec2> = (-4..=4)
            .flat_map(|dx| (-4..=4).map(move |dz| IVec2::new(dx, dz)))
            .collect();
        sections.push(IVec2::new(30, 0));

        for section_id in &sections {
            let generation = hub
                .begin_section_generation(Section::new(*section_id), view, 0)
                .expect("generation starts");
            let ring = crate::cpu::residency::classify_section(*section_id, view, None);
            let res = hub.commit_generated_sections(
                [GeneratedCell::new(
                    generation.primary_token(),
                    BrickHubCell::default(),
                    ring,
                )],
                view,
                0,
            );
            assert_eq!(res[0].status, GeneratedCellStatus::Committed);
        }

        // Every committed section must still be resident (none silently evicted).
        for section_id in &sections {
            assert!(
                hub.cell_key(Section::new(*section_id).primary_cell())
                    .is_some(),
                "section {section_id:?} was unexpectedly evicted"
            );
        }
    }

    #[test]
    fn edit_cell_reclassifies_density_after_a_post_hoc_edit() {
        let mut hub = BrickHub::new();
        let cell_id = IVec3::ZERO;
        let handle = hub.get_or_admit_cell(cell_id, cell_id, 0).unwrap();
        let field = crate::sources::Heightfield::new(
            sns_helper::prelude::NoiseSettings::new(0.05, 2, 0.5, 2.0),
            1122,
            31.5 * 12.0,
            20.0,
            2,
        );
        handle
            .with_mut(|cell| {
                let composer = DensityComposer::new().with_source(
                    CellHeightfield::new(field, cell_id),
                    ComposeOp::Union,
                    0.0,
                );
                cell.from_density(
                    |corner| composer.sample_cell(cell_id, corner),
                    1,
                    DensityClassifyOptions::with_partial_brick_flag(0.0, 1),
                );
            })
            .unwrap();
        let before = handle.with(|cell| cell.map().active_brick_count()).unwrap();
        assert!(before > 0);

        // Fill the whole density field with "outside" values; the rebuild must
        // drop every brick.
        hub.edit_cell(
            cell_id,
            cell_id,
            |density| {
                for z in 0..=64 {
                    for y in 0..=64 {
                        for x in 0..=64 {
                            density.set_corner(UVec3::new(x, y, z), 1.0);
                        }
                    }
                }
            },
            1,
            DensityClassifyOptions::with_partial_brick_flag(0.0, 1),
        )
        .unwrap();
        assert_eq!(
            handle.with(|cell| cell.map().active_brick_count()).unwrap(),
            0
        );
    }
}
