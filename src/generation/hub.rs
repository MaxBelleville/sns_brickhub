//! `BrickHub` generation operations: begin/commit (single cell, section,
//! regeneration), admission, eviction, and tile fills.

use bevy_math::{IVec2, IVec3};

use crate::cell::{
    BrickHubCell, CellHandle, CellKey, CellTile, GeneratedCell, GeneratedCellResult,
    GeneratedCellStatus, GenerationToken,
};
use crate::error::BrickHubError;
use crate::residency::{Section, section_of_cell};
use crate::{SectionGeneration, TileFillReport};

/// Outcome of a residency decision that may evict another cell/section
/// to make room (shared by the cell- and section-level install paths).
enum ResidencyOutcome {
    Admitted,
    EvictionPending,
    Rejected,
}

impl crate::BrickHub {
    /// Initial contents for a newly admitted cell: its uniform tile
    /// materialized when the directory slot holds one, else empty.
    fn admit_contents(&self, id: IVec3) -> BrickHubCell {
        self.cpu
            .directory
            .tile_at(id)
            .map(CellTile::materialize)
            .unwrap_or_default()
    }

    /// Cell-level residency: admit, or evict-and-admit; on a failed
    /// eviction the tentative admission is rolled back.
    fn admit_cell_residency(&mut self, id: IVec3, ring: u8, frame: u64) -> ResidencyOutcome {
        match self.cpu.residency.admit(id, ring, frame) {
            crate::residency::ResidencyDecision::Admit => ResidencyOutcome::Admitted,
            crate::residency::ResidencyDecision::EvictAndAdmit(evict_id) => {
                if !self.unload_cell(evict_id).unwrap_or(false) {
                    self.cpu.residency.remove(id, ring);
                    self.cpu.residency.touch(evict_id, ring, frame);
                    ResidencyOutcome::EvictionPending
                } else {
                    ResidencyOutcome::Admitted
                }
            }
            crate::residency::ResidencyDecision::Reject => ResidencyOutcome::Rejected,
        }
    }

    /// Section-level counterpart of [`Self::admit_cell_residency`].
    fn admit_section_residency(
        &mut self,
        section: Section,
        ring: u8,
        frame: u64,
    ) -> ResidencyOutcome {
        match self
            .cpu
            .residency
            .admit_section(section.id, ring, section.cell_count, frame)
        {
            crate::residency::SectionResidencyDecision::Admit => ResidencyOutcome::Admitted,
            crate::residency::SectionResidencyDecision::EvictAndAdmit(evicted_id) => {
                let evicted = self.evicted_section(evicted_id);
                if !self.unload_section(evicted) {
                    self.cpu.residency.remove_section(section.id, ring);
                    self.cpu.residency.touch_section(evicted_id, ring, frame);
                    ResidencyOutcome::EvictionPending
                } else {
                    ResidencyOutcome::Admitted
                }
            }
            crate::residency::SectionResidencyDecision::Reject => ResidencyOutcome::Rejected,
        }
    }

    /// Warns (via `eprintln!`) about material references the palette
    /// rejects. Generation commits validate; admissions from tiles or
    /// empty contents skip it.
    fn validate_cell_materials(&self, id: IVec3, cell: &BrickHubCell) {
        for material in cell.map().used_material_ids() {
            if let Err(reason) = self.palette.validate_material(material) {
                eprintln!(
                    "Invalid material reference in cell {:?}: material {}, reason: {:?}",
                    id, material, reason
                );
            }
        }
    }

    /// The shared install tail: optionally validate materials, size the
    /// GPU ranges from the cell, insert (or replace, for regeneration)
    /// in the CPU store, admit the GPU allocation, and mark allocations
    /// dirty. Returns false only when a replace targets a cell that left
    /// residency. Journal replay stays with the callers (tile admission
    /// deliberately skips it — `apply_edits` replays before its edit).
    fn install_cell(
        &mut self,
        id: IVec3,
        ring: u8,
        cell: BrickHubCell,
        replace: bool,
        validate: bool,
    ) -> bool {
        if validate {
            self.validate_cell_materials(id, &cell);
        }
        let bricks = cell.map().physical_brick_count();
        let materials = cell.map().material_element_count();
        let installed = if replace {
            self.cpu.replace_cell(id, cell)
        } else {
            self.cpu.insert_cell(id, cell);
            true
        };
        if !installed {
            return false;
        }
        let density = self.density_enabled_for(id);
        self.gpu.admit_cell(id, ring, density, bricks, materials);
        self.allocations_dirty = true;
        true
    }

    pub fn get_or_admit_cell(
        &mut self,
        id: IVec3,
        view_cell: IVec3,
        frame: u64,
    ) -> Option<CellHandle> {
        let ring = self.cpu.classify_ring(id, view_cell)?;

        if !self.cpu.contains(id) {
            match self.admit_cell_residency(id, ring, frame) {
                ResidencyOutcome::Admitted => {
                    self.cpu.ledger.finish(id);
                    let contents = self.admit_contents(id);
                    self.install_cell(id, ring, contents, false, false);
                }
                ResidencyOutcome::EvictionPending | ResidencyOutcome::Rejected => {
                    return None;
                }
            }
        } else if self.cell_key(id).is_some() {
            self.cpu.residency.touch(id, ring, frame);
        } else {
            return None;
        }

        // Journaled edits replay on admission (including tile
        // materialization above) before the handle escapes.
        self.replay_pending_edits(id);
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
        self.cpu.ledger.cancel(token)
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

            if !self.cpu.ledger.is_current(token) {
                results.push(GeneratedCellResult {
                    id,
                    status: GeneratedCellStatus::Stale,
                });
                continue;
            }

            self.cpu.ledger.finish(id);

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

            if self.cpu.ledger.has_pending_eviction(id) {
                results.push(GeneratedCellResult {
                    id,
                    status: GeneratedCellStatus::EvictionPending,
                });
                continue;
            }

            let status = match self.admit_cell_residency(id, ring, frame) {
                ResidencyOutcome::Admitted => GeneratedCellStatus::Committed,
                ResidencyOutcome::EvictionPending => {
                    results.push(GeneratedCellResult {
                        id,
                        status: GeneratedCellStatus::EvictionPending,
                    });
                    continue;
                }
                ResidencyOutcome::Rejected => {
                    results.push(GeneratedCellResult {
                        id,
                        status: GeneratedCellStatus::RejectedByResidency,
                    });
                    continue;
                }
            };
            let cell = generated.cell();
            self.install_cell(id, ring, cell, false, true);
            self.replay_pending_edits(id);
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
        // Remember the issued extent per cell: `commit_generated_sections`
        // reads it back for residency accounting instead of reconstructing
        // a section from the cell id (which cannot know the stack height).
        for id in section.cell_ids() {
            self.cpu.ledger.set_section(id, section);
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
            // The extent this generation was issued for (recorded by
            // `begin_section_generation`); single-cell generations fall
            // back to a one-cell section at the cell itself.
            let section = self
                .cpu
                .ledger
                .section(id)
                .unwrap_or_else(|| Section::with_layers(section_of_cell(id), id.y, 1));

            if !self.cpu.ledger.is_current(token) {
                results.push(GeneratedCellResult {
                    id,
                    status: GeneratedCellStatus::Stale,
                });
                continue;
            }
            self.cpu.ledger.finish(id);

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

            if self.cpu.ledger.has_pending_eviction(id) {
                results.push(GeneratedCellResult {
                    id,
                    status: GeneratedCellStatus::EvictionPending,
                });
                continue;
            }

            let status = if self.external_residency {
                GeneratedCellStatus::Committed
            } else {
                match self.admit_section_residency(section, ring, frame) {
                    ResidencyOutcome::Admitted => GeneratedCellStatus::Committed,
                    ResidencyOutcome::EvictionPending => {
                        results.push(GeneratedCellResult {
                            id,
                            status: GeneratedCellStatus::EvictionPending,
                        });
                        continue;
                    }
                    ResidencyOutcome::Rejected => {
                        results.push(GeneratedCellResult {
                            id,
                            status: GeneratedCellStatus::RejectedByResidency,
                        });
                        continue;
                    }
                }
            };

            let cell = generated.cell();
            self.install_cell(id, ring, cell, false, true);
            self.section_extents.insert(section.id, section);
            self.replay_pending_edits(id);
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

        if !self.cpu.ledger.is_current(token) {
            return GeneratedCellResult {
                id,
                status: GeneratedCellStatus::Stale,
            };
        }
        self.cpu.ledger.finish(id);

        if self.cell_key(id).is_none() {
            return GeneratedCellResult {
                id,
                status: GeneratedCellStatus::OutsideResidency,
            };
        }
        if self.cpu.ledger.has_pending_eviction(id) {
            return GeneratedCellResult {
                id,
                status: GeneratedCellStatus::EvictionPending,
            };
        }

        let ring = generated.ring().unwrap_or(0);
        let cell = generated.cell();
        // `entry().or_insert` in the allocator: a no-op for an existing
        // allocation, creates one if the cell somehow had none.
        if !self.install_cell(id, ring, cell, true, true) {
            return GeneratedCellResult {
                id,
                status: GeneratedCellStatus::OutsideResidency,
            };
        }
        self.replay_pending_edits(id);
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
            self.cpu.residency.touch_section(section.id, ring, frame);
        } else {
            match self.admit_section_residency(section, ring, frame) {
                ResidencyOutcome::Admitted => {}
                ResidencyOutcome::EvictionPending | ResidencyOutcome::Rejected => return None,
            }
            for id in section.cell_ids() {
                self.cpu.ledger.finish(id);
                let contents = self.admit_contents(id);
                self.install_cell(id, ring, contents, false, false);
            }
            self.section_extents.insert(section.id, section);
        }
        // Journaled edits replay on admission (also on the already-
        // resident touch path above, where a cell may have been
        // journaled while evicting and since re-admitted elsewhere).
        for id in section.cell_ids() {
            self.replay_pending_edits(id);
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
        if ok {
            self.section_extents.remove(&section.id);
        }
        ok
    }

    /// The extent a section was admitted with, for whole-column eviction.
    /// Sections admitted outside the section APIs (or never recorded) fall
    /// back to the default single-layer section.
    fn evicted_section(&self, id: IVec2) -> Section {
        self.section_extents
            .get(&id)
            .copied()
            .unwrap_or_else(|| Section::new(id))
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
        let keys = self.cpu.ledger.pending_eviction_keys();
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
            .ledger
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
        Ok(!self.cpu.ledger.has_pending_eviction_key(key))
    }

    /// Materializes a tile-covered cell into a resident cell (its tile
    /// contents) and returns its handle, or `None` when the cell holds
    /// no tile. Used by `apply_edits` so edits landing on uniform-tile
    /// regions (deep solid / air) apply against real contents instead
    /// of being reported missing. Admission is residency-external style
    /// (no ring LRU accounting, like generation commits under
    /// `external_residency`): the cell becomes resident at ring 0
    /// without touching the LRU budgets.
    pub(crate) fn admit_tile_cell(&mut self, id: IVec3) -> Option<CellHandle> {
        let tile = self.cpu.directory.tile_at(id)?;
        let contents = tile.materialize();
        self.install_cell(id, 0, contents, false, false);
        self.cpu.cell_handle(id)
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
        let node_min = sns_helper::prelude::div_floor_vec3(min, crate::consts::NODE_AXIS_CELLS);
        let node_max = sns_helper::prelude::div_floor_vec3(max, crate::consts::NODE_AXIS_CELLS);
        let mut report = TileFillReport::default();

        for nz in node_min.z..=node_max.z {
            for ny in node_min.y..=node_max.y {
                for nx in node_min.x..=node_max.x {
                    let coord = IVec3::new(nx, ny, nz);
                    let cell_lo = coord * crate::consts::NODE_AXIS_CELLS;
                    let cell_hi = cell_lo + IVec3::splat(crate::consts::NODE_AXIS_CELLS - 1);
                    let full_node = min.x <= cell_lo.x
                        && min.y <= cell_lo.y
                        && min.z <= cell_lo.z
                        && max.x >= cell_hi.x
                        && max.y >= cell_hi.y
                        && max.z >= cell_hi.z;
                    if full_node {
                        let mut deferred = 0u64;
                        for id in self.cpu.directory.resident_ids_in_node(coord) {
                            match self.unload_cell(id)? {
                                true => report.cells_evicted += 1,
                                false => deferred += 1,
                            }
                        }
                        if deferred > 0 {
                            report.cells_deferred += deferred;
                            continue;
                        }
                        self.cpu.directory.set_root_uniform(coord, tile);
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
                                    self.cpu.directory.set_tile(id, tile);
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
}
