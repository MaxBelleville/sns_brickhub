//! `BrickHub` modification operations: runtime edits, the pending-edit
//! journal, and undo/redo history.

use std::collections::VecDeque;
use std::sync::Arc;

use bevy_math::IVec3;

use crate::DEFAULT_PENDING_EDIT_LIMIT;
use crate::cell::CellHandle;
use crate::consts::MaterialID;
use crate::error::BrickHubError;
use crate::generation::density::{DensityClassifyOptions, DensityField};

use super::edit::{Edit, EditReport, MissingRegion};
use super::undo::{CellBeforeImage, UndoFrame};

impl crate::BrickHub {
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

    /// Applies world-space edits as one hub operation over their covered
    /// cells. Cells that are not resident (and not tile-covered, which
    /// materialize on admission) are queued in the pending-edit journal
    /// instead of being dropped, and replay in FIFO order on generation
    /// commit / regeneration / admission (see `pending_edits`).
    pub fn apply_edits(&mut self, edits: &[Arc<dyn Edit>]) -> Result<EditReport, BrickHubError> {
        self.apply_edits_inner(edits, None)
    }

    fn effective_pending_edit_limit(&self) -> usize {
        self.pending_edit_limit
            .unwrap_or(DEFAULT_PENDING_EDIT_LIMIT)
    }

    /// Sets the pending-edit journal bound in (cell, edit) entries;
    /// `0` disables journaling. Lowering the bound evicts the oldest
    /// queued entries immediately.
    pub fn set_pending_edit_limit(&mut self, limit: usize) {
        self.pending_edit_limit = Some(limit);
        while self.pending_edits.len() > limit {
            self.pending_edits.pop_front();
        }
    }

    /// Current pending-edit journal bound in (cell, edit) entries.
    pub fn pending_edit_limit(&self) -> usize {
        self.effective_pending_edit_limit()
    }

    /// Number of (cell, edit) entries currently queued for replay.
    pub fn pending_edit_count(&self) -> usize {
        self.pending_edits.len()
    }

    /// Queues one (cell, edit) journal entry, evicting oldest-first
    /// while at the bound. Evictions and queues are reported.
    fn journal_edit(&mut self, cell: IVec3, edit: Arc<dyn Edit>, report: &mut EditReport) {
        let limit = self.effective_pending_edit_limit();
        if limit == 0 {
            report.journal_evicted_count += 1;
            return;
        }
        while self.pending_edits.len() >= limit {
            self.pending_edits.pop_front();
            report.journal_evicted_count += 1;
        }
        self.pending_edits.push_back((cell, edit));
        report.journaled_count += 1;
    }

    /// Drains queued edits for one cell in FIFO order.
    fn take_pending_edits(&mut self, cell: IVec3) -> Vec<Arc<dyn Edit>> {
        let mut taken = Vec::new();
        let mut remaining: VecDeque<(IVec3, Arc<dyn Edit>)> = VecDeque::new();
        while let Some((id, edit)) = self.pending_edits.pop_front() {
            if id == cell {
                taken.push(edit);
            } else {
                remaining.push_back((id, edit));
            }
        }
        self.pending_edits = remaining;
        taken
    }

    /// Replays queued edits for a now-resident cell through the normal
    /// grouped-apply path (undo capture included). Returns the number
    /// replayed. Entries are consumed even if application touches
    /// nothing (the cell's contents moved on); failures drop the batch
    /// with a diagnostic rather than stalling the commit path.
    pub(crate) fn replay_pending_edits(&mut self, cell: IVec3) -> u32 {
        let taken = self.take_pending_edits(cell);
        if taken.is_empty() {
            return 0;
        }
        let covered = vec![vec![cell]; taken.len()];
        match self.apply_edits_inner(&taken, Some(covered)) {
            Ok(_) => taken.len() as u32,
            Err(error) => {
                eprintln!("pending-edit replay for {cell:?} failed: {error:?}");
                0
            }
        }
    }

    fn apply_edits_inner(
        &mut self,
        edits: &[Arc<dyn Edit>],
        replay_covered: Option<Vec<Vec<IVec3>>>,
    ) -> Result<EditReport, BrickHubError> {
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

        let journal_missing = replay_covered.is_none();
        let mut journal_enum_budget = self.effective_pending_edit_limit() as u64;
        for (ei, edit) in edits.iter().enumerate() {
            // Region edits prune covered-cell enumeration through the
            // residency summary tree (missing volume arrives aggregated);
            // region-less edits enumerate covered cells as before. In
            // journal mode the aggregated missing regions are enumerated
            // (bounded per call) so their cells can queue for replay;
            // tile cells found there join the candidates instead.
            let covered = match &replay_covered {
                Some(all_covered) => all_covered[ei].clone(),
                None => match edit.region() {
                    Some((rmin, rmax)) => {
                        let (mut candidates, regions, count) =
                            self.cpu
                                .summary
                                .region_query(&self.cpu.directory, rmin, rmax);
                        report.missing_regions.extend(regions.iter().copied());
                        report.missing_count += count;
                        for region in &regions {
                            let region_cells = region.cell_count();
                            let to_examine = region_cells.min(journal_enum_budget);
                            if to_examine < region_cells {
                                report.journal_evicted_count += region_cells - to_examine;
                            }
                            journal_enum_budget -= to_examine;
                            let mut examined: u64 = 0;
                            'examine: for sx in region.section_min.x..=region.section_max.x {
                                for sz in region.section_min.y..=region.section_max.y {
                                    for y in region.y_cell_min..=region.y_cell_max {
                                        if examined >= to_examine {
                                            break 'examine;
                                        }
                                        examined += 1;
                                        let cell = IVec3::new(sx, y, sz);
                                        if self.cpu.directory.tile_at(cell).is_some() {
                                            candidates.push(cell);
                                        } else {
                                            self.journal_edit(cell, edits[ei].clone(), &mut report);
                                        }
                                    }
                                }
                            }
                        }
                        candidates
                    }
                    None => edit.covered_cells(),
                },
            };
            let flags = vec![false; covered.len()];
            for (pos, &id) in covered.iter().enumerate() {
                if let Some(group) = groups.get_mut(&id) {
                    group.edits.push((ei, pos));
                    continue;
                }
                // Tile-covered cells materialize on edit admission
                // instead of reporting missing (see `admit_tile_cell`);
                // any edits journaled earlier for the cell replay first
                // (FIFO across batches). Truly unknown cells journal
                // for replay on generation instead of being dropped.
                let resident_handle = self.cpu.cell_handle(id);
                let admitted_tile =
                    resident_handle.is_none() && self.cpu.directory.tile_at(id).is_some();
                if admitted_tile {
                    let _ = self.admit_tile_cell(id);
                    self.replay_pending_edits(id);
                }
                let handle = resident_handle.or_else(|| self.cpu.cell_handle(id));
                match handle {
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
                        if journal_missing {
                            self.journal_edit(id, edits[ei].clone(), &mut report);
                            // Region-branch cells arrive via candidates
                            // (already counted missing in aggregate);
                            // per-cell paths count here.
                            if edit.region().is_none() {
                                report.missing_count += 1;
                                report.missing_regions.push(MissingRegion::single(id));
                            }
                        } else {
                            report.missing_count += 1;
                            report.missing_regions.push(MissingRegion::single(id));
                        }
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
            .unwrap_or(super::undo::DEFAULT_UNDO_LIMIT_BYTES)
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
    fn restore_undo_frame(
        &mut self,
        frame: UndoFrame,
    ) -> (super::undo::UndoReport, Vec<CellBeforeImage>) {
        let mut report = super::undo::UndoReport::default();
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
    pub fn undo(&mut self) -> Option<super::undo::UndoReport> {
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
    pub fn redo(&mut self) -> Option<super::undo::UndoReport> {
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
}
