mod brick;
mod cell;
mod consts;
mod cpu;
mod edit;
mod error;
mod gpu;
mod palette;
mod sources;
mod undo;

use bevy_math::{IVec2, IVec3, Vec3};
use cpu::CellStore;
use cpu::density::{DensityClassifyOptions, DensityField};
use cpu::residency::{SECTION_CELL_LAYERS, Section, section_of_cell};
use gpu::GpuStore;
use palette::MaterialPalette;
use std::collections::{HashSet, VecDeque};

use cell::{
    BrickHubCell, CellHandle, CellKey, CellTile, GeneratedCell, GeneratedCellResult,
    GeneratedCellStatus, GenerationToken,
};

use crate::error::{BrickHubError, InvalidMaterialReference};

use sns_helper::prelude::{GpuCompletion, GpuDevice};

use consts::MaterialID;
use edit::{Edit, EditReport, MissingRegion};
use gpu::allocators::CellAllocation;
use gpu::device::GpuBufferHandles;
use undo::{CellBeforeImage, UndoFrame};

pub mod prelude {
    pub use crate::cell::{
        BrickHubCell, CellDirtyRanges, CellHandle, CellKey, CellSnapshot, CellTile, GeneratedCell,
        GeneratedCellResult, GeneratedCellStatus, GenerationToken,
    };
    pub use crate::consts::*;
    pub use crate::cpu::density::{DensityClassifyOptions, DensityField};
    pub use crate::cpu::index::LodKind;
    pub use crate::cpu::residency::{
        CLIPMAP_RINGS, ClipmapRing, SECTION_CELL_LAYERS, Section, SectionResidencyDecision,
        classify_ring, classify_section, section_cell, section_of_cell,
    };
    pub use crate::edit::{DensityEdit, Edit, EditReport, MissingRegion, VoxelBoxEdit, WorldEdit};
    pub use crate::error::*;
    pub use crate::sources::{
        CellHeightfield, ComposeOp, DensityComposer, DensitySource, Heightfield, NoiseCaves,
        box_sdf, noise_fbm, sphere,
    };
    pub use crate::{BrickHub, SectionGeneration, TileFillReport};

    pub use crate::cpu::map::{BrickMap, FillMode};
    pub use crate::cpu::material::{
        MaterialKind, color_index, encode_material, material_kind, property_index, solid_material,
        voxel_mesh_flag, with_voxel_mesh_flag,
    };
    pub use crate::gpu::allocators::CellAllocation;
    pub use crate::gpu::device::{BufferGrowthSnapshot, GpuBufferHandles, buffer_growth_snapshot};
    pub use crate::gpu::grid::{
        CellGridBounds, CellGridTable, serialize_cell_allocation, serialize_cell_allocations,
    };
    pub use crate::gpu::scheduler::MigrationBuffer;
    pub use crate::palette::{MaterialPalette, PaletteMaterials};
    pub use crate::undo::{DEFAULT_UNDO_LIMIT_BYTES, UndoReport};
}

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

/// Outcome of [`BrickHub::fill_tiles`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TileFillReport {
    /// Cells whose directory slot now holds the tile.
    pub cells_tiled: u64,
    /// Resident cells evicted (and GPU-unloaded where completion was
    /// immediate) to make room for tiles.
    pub cells_evicted: u64,
    /// Cells still pending eviction completion (GPU work outstanding);
    /// their slots were left untouched and can be re-filled later.
    pub cells_deferred: u64,
}

#[derive(Default)]
pub struct BrickHub {
    cpu: CellStore,
    gpu: GpuStore,
    palette: MaterialPalette,
    allocations_dirty: bool,
    no_density_sections: HashSet<IVec2>,
    external_residency: bool,
    /// Undo history (oldest at the front). See the `undo` module.
    undo_stack: VecDeque<UndoFrame>,
    redo_stack: Vec<UndoFrame>,
    /// Sum of frame bytes across both stacks.
    undo_bytes: usize,
    /// `None` = [`undo::DEFAULT_UNDO_LIMIT_BYTES`]; `Some(0)` disables
    /// recording entirely.
    undo_limit_bytes: Option<usize>,
}

impl BrickHub {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_external_residency(&mut self, external: bool) {
        self.external_residency = external;
    }

    pub fn external_residency(&self) -> bool {
        self.external_residency
    }

    pub fn set_gpu_density_enabled(&mut self, enabled: bool) {
        self.gpu.set_density_enabled(enabled);
        self.allocations_dirty = true;
    }

    /// Pre-reserves allocator capacity for `cells` cells sized at
    /// `bricks_per_cell` allocated brick slots each (plus one material
    /// bucket per slot), so the first flush creates buffers at full size
    /// instead of growing them mid-stream. Under-reserving is safe: buffer
    /// growth and per-cell allocation growth in flush cover the rest.
    pub fn reserve_gpu_capacity(
        &mut self,
        cells: usize,
        bricks_per_cell: usize,
        density_cells: usize,
    ) {
        self.gpu
            .reserve_cells(cells, bricks_per_cell, density_cells);
    }

    pub fn set_no_density_sections(&mut self, sections: HashSet<IVec2>) {
        self.no_density_sections = sections;
    }

    fn density_enabled_for(&self, id: IVec3) -> bool {
        self.gpu.density_enabled() && !self.no_density_sections.contains(&section_of_cell(id))
    }

    pub fn has_pending_uploads(&self) -> bool {
        self.cpu.has_pending_uploads()
    }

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

    pub fn material_palette(&self) -> &MaterialPalette {
        &self.palette
    }

    pub fn material_palette_mut(&mut self) -> &mut MaterialPalette {
        &mut self.palette
    }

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

    /// Initial contents for a newly admitted cell: its uniform tile
    /// materialized when the directory slot holds one, else empty.
    fn admit_contents(&self, id: IVec3) -> BrickHubCell {
        self.cpu
            .tile_at(id)
            .map(CellTile::materialize)
            .unwrap_or_default()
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
                    let contents = self.admit_contents(id);
                    let bricks = contents.map().physical_brick_count();
                    self.cpu.insert_cell(id, contents);
                    let density = self.density_enabled_for(id);
                    self.gpu.admit_cell(id, ring, density, bricks);
                    self.allocations_dirty = true;
                }

                cpu::residency::ResidencyDecision::EvictAndAdmit(evict_id) => {
                    if !self.unload_cell(evict_id).unwrap_or(false) {
                        self.cpu.restore_admission(id, ring, evict_id, frame);
                        return None;
                    }
                    self.cpu.finish_generation(id);
                    let contents = self.admit_contents(id);
                    let bricks = contents.map().physical_brick_count();
                    self.cpu.insert_cell(id, contents);
                    let density = self.density_enabled_for(id);
                    self.gpu.admit_cell(id, ring, density, bricks);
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

    /// Installs worker results serially, updating residency and GPU alloc metadata on the coordinator thread.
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
            let physical_bricks = cell.map().physical_brick_count();
            self.cpu.insert_cell(id, cell);
            let density = self.density_enabled_for(id);
            self.gpu.admit_cell(id, ring, density, physical_bricks);
            self.allocations_dirty = true;
            results.push(GeneratedCellResult { id, status });
        }
        results
    }

    /// Starts a CPU generation job for a whole vertical section. The section is classified in 2D XZ space.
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

    /// Commits worker results using section residency.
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

            // Use the ring pre-computed by the generation worker instead of re-classifying under the mutex.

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
            let physical_bricks = cell.map().physical_brick_count();
            self.cpu.insert_cell(id, cell);
            let density = self.density_enabled_for(id);
            self.gpu.admit_cell(id, ring, density, physical_bricks);
            self.allocations_dirty = true;
            results.push(GeneratedCellResult { id, status });
        }
        results
    }

    /// Starts a regeneration job for a resident cell (see
    /// `commit_regenerated_cell`). The cell remains resident — and keeps
    /// rendering its current contents — while the job runs. Returns `None`
    /// when the cell is not resident.
    pub fn begin_regeneration(&mut self, id: IVec3) -> Option<GenerationToken> {
        if self.cell_key(id).is_none() {
            return None;
        }
        self.cpu.begin_regeneration(id)
    }

    /// Installs a regeneration result by replacing a resident cell's
    /// contents in place (same cell key; GPU allocation is re-admitted so
    /// a missing allocation is created and flush-time growth covers a
    /// larger brick count). Stale tokens and cells that left residency
    /// since the job started are dropped without touching the store.
    pub fn commit_regenerated_cell(&mut self, generated: GeneratedCell) -> GeneratedCellResult {
        let token = generated.token();
        let id = token.id();

        if !self.cpu.generation_is_current(token) {
            return GeneratedCellResult {
                id,
                status: GeneratedCellStatus::Stale,
            };
        }
        self.cpu.finish_generation(id);

        if self.cell_key(id).is_none() {
            return GeneratedCellResult {
                id,
                status: GeneratedCellStatus::OutsideResidency,
            };
        }
        if self.cpu.has_pending_eviction(id) {
            return GeneratedCellResult {
                id,
                status: GeneratedCellStatus::EvictionPending,
            };
        }

        let ring = generated.ring().unwrap_or(0);
        let cell = generated.cell();
        for material in cell.map().used_material_ids() {
            if let Err(reason) = self.palette.validate_material(material) {
                eprintln!(
                    "Invalid material reference in cell {:?}: material {}, reason: {:?}",
                    id, material, reason
                );
            }
        }
        let physical_bricks = cell.map().physical_brick_count();
        if !self.cpu.replace_cell(id, cell) {
            return GeneratedCellResult {
                id,
                status: GeneratedCellStatus::OutsideResidency,
            };
        }
        let density = self.density_enabled_for(id);
        // `entry().or_insert` in the allocator: a no-op for an existing
        // allocation, creates one if the cell somehow had none.
        self.gpu.admit_cell(id, ring, density, physical_bricks);
        self.allocations_dirty = true;
        GeneratedCellResult {
            id,
            status: GeneratedCellStatus::Replaced,
        }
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
                let contents = self.admit_contents(id);
                let bricks = contents.map().physical_brick_count();
                self.cpu.insert_cell(id, contents);
                let density = self.density_enabled_for(id);
                self.gpu.admit_cell(id, ring, density, bricks);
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

    /// Starts eviction. Logical residency and new work stop immediately; GPU ranges remain allocated until `process_evictions` completes.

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

    /// Convenience wrapper: starts eviction and polls completion once. Returns `false` while GPU work still uses cell.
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

    /// Returns the handles current at the time of the call. Callers must fetch them again after grow op.
    pub fn gpu_buffer_handles(&self) -> Option<GpuBufferHandles> {
        self.gpu.buffer_handles()
    }

    /// Returns the current GPU ranges for a resident cell. Consumers should rebuild any dispatch after compaction.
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

    /// Edits a resident cell's density in place, reclassifies its bricks, and marks dirty.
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
        // Undo before-image (density included: this entry point always
        // writes density). Captured before the mutation under a read lock;
        // dropped if the cell turns out inaccessible.
        let captured = if self.undo_enabled() {
            handle
                .with(|cell| cell.capture_before_image(true))
                .ok()
                .map(|image| CellBeforeImage { cell: id, image })
        } else {
            None
        };
        handle
            .with_mut(|cell| {
                cell.apply_density_edit(edit, material, options);
            })
            .map_err(BrickHubError::CellAccess)?;
        // Brick and index ranges may have been reallocated by the rebuild.
        self.allocations_dirty = true;
        if let Some(image) = captured {
            self.record_undo_frame(UndoFrame { cells: vec![image] });
        }
        Ok(())
    }

    /// The uniform tile covering a cell, if its directory slot (or whole
    /// node region) holds one. Resident cells have no tile.
    pub fn cell_tile(&self, id: IVec3) -> Option<CellTile> {
        self.cpu.tile_at(id)
    }

    /// Fills a cell-coordinate range with a uniform [`CellTile`] in the
    /// CellManagerNode directory, without allocating resident cells:
    /// whole 16³ node regions become single root entries, partial regions
    /// write per-cell slots. Resident cells in the range are evicted
    /// first (GPU unload attempted synchronously); cells whose eviction
    /// cannot complete immediately are left untouched and counted as
    /// deferred in the report. Tiles are not resident content — they
    /// materialize on admission (`get_or_admit_cell`) and are superseded
    /// by generation commits. Tile fills are directory mutations, not
    /// edits: they are not recorded in undo history.
    pub fn fill_tiles(
        &mut self,
        min: IVec3,
        max: IVec3,
        tile: CellTile,
    ) -> Result<TileFillReport, BrickHubError> {
        let min = min.min(max);
        let max = min.max(max);
        let node_min = crate::cpu::node_coord_of(min);
        let node_max = crate::cpu::node_coord_of(max);
        let mut report = TileFillReport::default();

        for nz in node_min.z..=node_max.z {
            for ny in node_min.y..=node_max.y {
                for nx in node_min.x..=node_max.x {
                    let coord = IVec3::new(nx, ny, nz);
                    let cell_lo = coord * crate::cpu::NODE_AXIS_CELLS;
                    let cell_hi = cell_lo + IVec3::splat(crate::cpu::NODE_AXIS_CELLS - 1);
                    let full_node = min.x <= cell_lo.x
                        && min.y <= cell_lo.y
                        && min.z <= cell_lo.z
                        && max.x >= cell_hi.x
                        && max.y >= cell_hi.y
                        && max.z >= cell_hi.z;
                    if full_node {
                        let mut deferred = 0u64;
                        for id in self.cpu.resident_ids_in_node(coord) {
                            match self.unload_cell(id)? {
                                true => report.cells_evicted += 1,
                                false => deferred += 1,
                            }
                        }
                        if deferred > 0 {
                            report.cells_deferred += deferred;
                            continue;
                        }
                        self.cpu.set_root_uniform(coord, tile);
                        report.cells_tiled += 4096;
                    } else {
                        let lo = min.max(cell_lo);
                        let hi = max.min(cell_hi);
                        for z in lo.z..=hi.z {
                            for y in lo.y..=hi.y {
                                for x in lo.x..=hi.x {
                                    let id = IVec3::new(x, y, z);
                                    if self.cpu.contains(id) {
                                        match self.unload_cell(id)? {
                                            true => report.cells_evicted += 1,
                                            false => {
                                                report.cells_deferred += 1;
                                                continue;
                                            }
                                        }
                                    }
                                    self.cpu.set_tile(id, tile);
                                    report.cells_tiled += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        if report.cells_evicted > 0 {
            self.allocations_dirty = true;
        }
        Ok(report)
    }

    /// Applies world-space edits as one hub operation over their covered cells.

    pub fn apply_edits(&mut self, edits: &[Box<dyn Edit>]) -> Result<EditReport, BrickHubError> {
        // Pass 1: enumerate covered cells per edit. Missing cells are
        // reported in the original edit-major order; resident cells are
        // grouped (first-appearance order) with one handle resolution each.
        struct CellGroup {
            handle: CellHandle,
            edits: Vec<(usize, usize)>, // (edit index, covered position)
        }
        let mut report = EditReport::default();
        let mut groups: std::collections::HashMap<IVec3, CellGroup> =
            std::collections::HashMap::new();
        let mut cell_order: Vec<IVec3> = Vec::new();
        let mut covered_per_edit: Vec<Vec<IVec3>> = Vec::with_capacity(edits.len());
        let mut touched_flags: Vec<Vec<bool>> = Vec::with_capacity(edits.len());

        for (ei, edit) in edits.iter().enumerate() {
            // Region edits prune covered-cell enumeration through the
            // residency summary tree (missing volume arrives aggregated);
            // region-less edits enumerate covered cells as before.
            let covered = match edit.region() {
                Some((rmin, rmax)) => {
                    let (candidates, regions, count) =
                        self.cpu.resident_cells_in_region(rmin, rmax);
                    report.missing_regions.extend(regions);
                    report.missing_count += count;
                    candidates
                }
                None => edit.covered_cells(),
            };
            let flags = vec![false; covered.len()];
            for (pos, &id) in covered.iter().enumerate() {
                if let Some(group) = groups.get_mut(&id) {
                    group.edits.push((ei, pos));
                    continue;
                }
                match self.cpu.cell_handle(id) {
                    Some(handle) => {
                        cell_order.push(id);
                        groups.insert(
                            id,
                            CellGroup {
                                handle,
                                edits: vec![(ei, pos)],
                            },
                        );
                    }
                    None => {
                        report.missing_count += 1;
                        report.missing_regions.push(MissingRegion::single(id));
                    }
                }
            }
            covered_per_edit.push(covered);
            touched_flags.push(flags);
        }

        // Pass 2: apply per cell under one lock, in slice order for that
        // cell. Density writes defer their rebuild (finish_batched) until
        // the next non-density edit on the cell or the end of its list, so
        // consecutive density edits rebuild once. Touched flags are
        // recorded per (edit, covered position) for exact-order emission.
        // Each cell's undo before-image is captured before it mutates
        // (density words included when any of its edits is a density
        // write) and kept only if an edit actually touches the cell.
        let undo_enabled = self.undo_enabled();
        let mut undo_cells: Vec<CellBeforeImage> = Vec::new();
        for id in &cell_order {
            let group = groups.get_mut(id).expect("grouped cell");
            let cell_edits = std::mem::take(&mut group.edits);
            let handle = &group.handle;
            let captured = if undo_enabled {
                let include_density = cell_edits
                    .iter()
                    .any(|&(ei, _)| edits[ei].is_density_write());
                handle
                    .with(|cell| cell.capture_before_image(include_density))
                    .ok()
                    .map(|image| CellBeforeImage { cell: *id, image })
            } else {
                None
            };
            handle
                .with_mut(|cell| {
                    let mut pending: Vec<usize> = Vec::new();
                    for &(ei, pos) in &cell_edits {
                        let edit = &edits[ei];
                        if !pending.is_empty() && !edit.is_density_write() {
                            for p in pending.drain(..) {
                                edits[p].finish_batched(*id, cell);
                            }
                            cell.intern_bricks();
                        }
                        let touched = edit.apply_batched(*id, cell);
                        touched_flags[ei][pos] = touched;
                        if touched && edit.is_density_write() {
                            pending.push(ei);
                        }
                    }
                    if !pending.is_empty() {
                        for p in pending.drain(..) {
                            edits[p].finish_batched(*id, cell);
                        }
                        cell.intern_bricks();
                    }
                })
                .map_err(BrickHubError::CellAccess)?;
            if let Some(image) = captured {
                let cell_touched = cell_edits.iter().any(|&(ei, pos)| touched_flags[ei][pos]);
                if cell_touched {
                    undo_cells.push(image);
                }
            }
        }

        // Pass 3: emit touched in the original edit-major order.
        let mut any_touched = false;
        for (ei, covered) in covered_per_edit.iter().enumerate() {
            for (pos, &id) in covered.iter().enumerate() {
                if touched_flags[ei][pos] {
                    report.touched.push(id);
                    any_touched = true;
                }
            }
        }
        if any_touched {
            // Brick and index ranges may have been reallocated by the rebuild.
            self.allocations_dirty = true;
        }
        if !undo_cells.is_empty() {
            self.record_undo_frame(UndoFrame { cells: undo_cells });
        }
        Ok(report)
    }

    /// Effective undo-history ceiling in bytes (see the `undo` module).
    fn effective_undo_limit(&self) -> usize {
        self.undo_limit_bytes
            .unwrap_or(undo::DEFAULT_UNDO_LIMIT_BYTES)
    }

    fn undo_enabled(&self) -> bool {
        self.effective_undo_limit() > 0
    }

    /// Sets the undo-history byte budget across the undo+redo stacks.
    /// `0` disables recording (and clears any retained history). Lowering
    /// the limit evicts the oldest undo frames immediately.
    pub fn set_undo_limit(&mut self, limit_bytes: usize) {
        self.undo_limit_bytes = Some(limit_bytes);
        while self.undo_bytes > limit_bytes {
            if let Some(old) = self.undo_stack.pop_front() {
                let bytes = old.byte_size();
                self.undo_bytes = self.undo_bytes.saturating_sub(bytes);
            } else {
                // Oldest redo frames are dropped whole-history last-resort:
                // redo is a stack, so evict from its bottom.
                if self.redo_stack.is_empty() {
                    break;
                }
                let old = self.redo_stack.remove(0);
                let bytes = old.byte_size();
                self.undo_bytes = self.undo_bytes.saturating_sub(bytes);
            }
        }
    }

    /// Current undo-history budget in bytes.
    pub fn undo_limit(&self) -> usize {
        self.effective_undo_limit()
    }

    /// Number of undoable edit batches currently retained.
    pub fn undo_depth(&self) -> usize {
        self.undo_stack.len()
    }

    /// Number of redoable steps currently retained.
    pub fn redo_depth(&self) -> usize {
        self.redo_stack.len()
    }

    /// Approximate heap bytes retained by undo+redo before-images.
    pub fn undo_history_bytes(&self) -> usize {
        self.undo_bytes
    }

    /// Drops all undo/redo history.
    pub fn clear_undo_history(&mut self) {
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.undo_bytes = 0;
    }

    /// Records one batch's before-images. A new edit invalidates redo;
    /// pushing evicts oldest undo frames until the frame fits the budget,
    /// and a frame larger than the whole budget is not recorded.
    fn record_undo_frame(&mut self, frame: UndoFrame) {
        if !self.redo_stack.is_empty() {
            let redo_bytes: usize = self.redo_stack.iter().map(UndoFrame::byte_size).sum();
            self.undo_bytes = self.undo_bytes.saturating_sub(redo_bytes);
            self.redo_stack.clear();
        }
        let limit = self.effective_undo_limit();
        let frame_bytes = frame.byte_size();
        if limit == 0 || frame_bytes > limit {
            return;
        }
        while self.undo_bytes + frame_bytes > limit {
            match self.undo_stack.pop_front() {
                Some(old) => {
                    let bytes = old.byte_size();
                    self.undo_bytes = self.undo_bytes.saturating_sub(bytes);
                }
                None => break,
            }
        }
        self.undo_bytes += frame_bytes;
        self.undo_stack.push_back(frame);
    }

    /// Restores one frame's before-images into resident cells, returning
    /// the report and the counter-images (pre-restore state) for the
    /// opposite history stack. Cells that are no longer resident are
    /// skipped and reported.
    fn restore_undo_frame(&mut self, frame: UndoFrame) -> (undo::UndoReport, Vec<CellBeforeImage>) {
        let mut report = undo::UndoReport::default();
        let mut counter: Vec<CellBeforeImage> = Vec::new();
        for cell_image in frame.cells {
            let id = cell_image.cell;
            let Some(handle) = self.cpu.cell_handle(id) else {
                report.skipped.push(id);
                continue;
            };
            // Counter-image captures the about-to-be-overwritten state so
            // the opposite direction (redo of an undo) can restore it.
            // Density is included iff the image being restored carries it,
            // keeping counter-image sizes symmetric with their frames.
            let include_density = cell_image.image.has_density();
            let current = handle
                .with(|cell| cell.capture_before_image(include_density))
                .ok();
            match handle.with_mut(|cell| cell.restore_before_image(cell_image.image)) {
                Ok(()) => {
                    report.restored.push(id);
                    if let Some(image) = current {
                        counter.push(CellBeforeImage { cell: id, image });
                    }
                }
                Err(_) => report.skipped.push(id),
            }
        }
        if !report.restored.is_empty() {
            // Brick/index ranges may have been reallocated by the restore.
            self.allocations_dirty = true;
        }
        (report, counter)
    }

    /// Undoes the most recent recorded edit batch. Returns `None` when
    /// there is nothing to undo.
    pub fn undo(&mut self) -> Option<undo::UndoReport> {
        let frame = self.undo_stack.pop_back()?;
        let bytes = frame.byte_size();
        self.undo_bytes = self.undo_bytes.saturating_sub(bytes);
        let (report, counter) = self.restore_undo_frame(frame);
        if !counter.is_empty() {
            // Counter-frame joins redo if it fits the shared budget;
            // otherwise this step simply has no redo recorded.
            let redo_frame = UndoFrame { cells: counter };
            let redo_bytes = redo_frame.byte_size();
            if self.undo_bytes + redo_bytes <= self.effective_undo_limit() {
                self.undo_bytes += redo_bytes;
                self.redo_stack.push(redo_frame);
            }
        }
        Some(report)
    }

    /// Redoes the most recently undone edit batch. Returns `None` when
    /// there is nothing to redo.
    pub fn redo(&mut self) -> Option<undo::UndoReport> {
        let frame = self.redo_stack.pop()?;
        let bytes = frame.byte_size();
        self.undo_bytes = self.undo_bytes.saturating_sub(bytes);
        let (report, counter) = self.restore_undo_frame(frame);
        if !counter.is_empty() {
            let undo_frame = UndoFrame { cells: counter };
            let undo_bytes = undo_frame.byte_size();
            if self.undo_bytes + undo_bytes <= self.effective_undo_limit() {
                self.undo_bytes += undo_bytes;
                self.undo_stack.push_back(undo_frame);
            }
        }
        Some(report)
    }

    /// Associates a submitted render/compute operation with every cell whose GPU allocation it references.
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

    /// Compacts GPU allocations independently of ordinary delta flushing. Dirty CPU edits will upload in next flush.
    pub fn compact(&mut self, gpu: &dyn GpuDevice) -> Result<(), BrickHubError> {
        let result = self.gpu.compact(&self.cpu, gpu);
        self.allocations_dirty = true;
        result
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
