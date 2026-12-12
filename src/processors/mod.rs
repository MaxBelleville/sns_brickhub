pub(crate) mod allocators;
pub(crate) mod cell_grid;
pub(crate) mod device;
pub(crate) mod scheduler;
pub(crate) mod uploads;
use crate::consts::{BRICKS_PER_BRICKMAP, MATERIALS_PER_WORD};

use crate::cell::delta::StorageType;
use crate::error::{BrickHubError, CompactionFailure};
use crate::{CellKey, CellStore};
use allocators::{CellAllocation, CompactionReservation, DeviceAllocator};
use bevy_math::IVec3;
use device::Buffers;
use scheduler::DeviceScheduler;
use sns_helper::prelude::{GpuCompletion, GpuDevice, GpuError};
use std::collections::HashSet;
use uploads::CellUploadSnapshot;

/// GPU destination index for one upload range. Brick/indices/density
/// destinations are element indices; material destinations are word indices
/// (two packed 16-bit references per u32 word), i.e. `(base + from) / 2` —
/// the offset must not be added twice. Full-range uploads start at 0, which
/// masked the double-add; delta ranges with `from > 0` landed `from/2`
/// words too far.
fn snapshot_destination(
    storage: StorageType,
    allocation: &CellAllocation,
    from: usize,
) -> Option<usize> {
    match storage {
        StorageType::Brick => allocation.get_brick().base().checked_add(from),
        StorageType::Material => allocation
            .get_material()
            .base()
            .checked_add(from)
            .map(|element| element / MATERIALS_PER_WORD),
        StorageType::Indices => allocation.get_index().base().checked_add(from),
        StorageType::Density => allocation.get_density().base().checked_add(from),
    }
}

pub(crate) struct FlushOutcome {
    pub(crate) restore_snapshots: Vec<CellUploadSnapshot>,
    pub(crate) error: Option<BrickHubError>,
}

struct PendingCompaction {
    reservations: Vec<CompactionReservation>,
    completions: Vec<Box<dyn GpuCompletion>>,
}

/// A submitted cell-growth migration whose GPU copies have not been
/// waited on yet, mirroring `PendingCompaction`: the reservation is
/// committed by a later flush once every completion reports done, and
/// the cell's delta uploads wait until then (snapshots restore and
/// retry, exactly as for pending compactions).
struct PendingGrowth {
    reservation: CompactionReservation,
    completions: Vec<Box<dyn GpuCompletion>>,
}

pub(crate) struct GpuStore {
    buffers: Buffers,
    allocator: DeviceAllocator,
    scheduler: DeviceScheduler,
    compaction_pending: Option<PendingCompaction>,
    pending_growths: Vec<PendingGrowth>,
    density_enabled: bool,
}

impl Default for GpuStore {
    fn default() -> Self {
        Self {
            buffers: Buffers::default(),
            allocator: DeviceAllocator::default(),
            scheduler: DeviceScheduler::default(),
            compaction_pending: None,
            pending_growths: Vec::new(),
            density_enabled: true,
        }
    }
}

impl GpuStore {
    pub(crate) fn buffer_handles(&self) -> Option<device::GpuBufferHandles> {
        self.buffers.handles()
    }

    pub(crate) fn set_density_enabled(&mut self, enabled: bool) {
        self.density_enabled = enabled;
    }

    pub(crate) fn density_enabled(&self) -> bool {
        self.density_enabled
    }

    pub(crate) fn admit_cell(
        &mut self,
        id: IVec3,
        ring: u8,
        density_enabled: bool,
        physical_bricks: usize,
        material_elements: usize,
    ) {
        self.allocator.admit_cell(
            id,
            ring,
            density_enabled,
            physical_bricks,
            material_elements,
        );
    }

    pub(crate) fn reserve_cells(
        &mut self,
        cells: usize,
        bricks_per_cell: usize,
        material_buckets_per_cell: usize,
        density_cells: usize,
    ) {
        self.allocator.reserve_cells(
            cells,
            bricks_per_cell,
            material_buckets_per_cell,
            density_cells.min(cells),
        );
    }

    pub(crate) fn allocation(&self, id: IVec3) -> Option<allocators::CellAllocation> {
        self.allocator.get(id).copied()
    }

    pub(crate) fn ordinal(&self, id: IVec3) -> Option<u32> {
        self.allocator.ordinal(id)
    }

    /// Every GPU-admitted cell allocation, in allocator map order.
    pub(crate) fn allocated_cells(&self) -> Vec<(IVec3, allocators::CellAllocation)> {
        self.allocator.allocated_cells()
    }

    pub(crate) fn cancel_cell_migrations(&mut self, key: CellKey) {
        self.scheduler.cancel_cell_migrations(key);
    }

    pub(crate) fn track_gpu_use(&mut self, cells: &[CellKey], completion: Box<dyn GpuCompletion>) {
        self.scheduler.register_gpu_use(cells, completion);
    }

    pub(crate) fn complete_eviction(&mut self, key: CellKey) -> Result<bool, GpuError> {
        if self
            .compaction_pending
            .as_ref()
            .is_some_and(|pending| pending.reservations.iter().any(|r| r.id() == key.id))
        {
            return Ok(false);
        }
        if self
            .pending_growths
            .iter()
            .any(|pending| pending.reservation.id() == key.id)
        {
            return Ok(false);
        }

        if !self.scheduler.cell_is_idle(key)? {
            return Ok(false);
        }
        self.remove_cell(key.id);
        Ok(true)
    }

    pub(crate) fn remove_cell(&mut self, id: IVec3) {
        if let Some(allocation) = self.allocator.remove(id) {
            self.allocator.free_cell_allocation(allocation);
        }
    }

    pub(crate) fn ensure_capacity(&mut self, gpu: &dyn GpuDevice) -> Result<(), BrickHubError> {
        self.buffers.ensure_capacity(
            gpu,
            self.allocator.brick_capacity(),
            self.allocator
                .material_capacity()
                .div_ceil(MATERIALS_PER_WORD),
            self.allocator.index_capacity(),
            if self.density_enabled {
                self.allocator.density_capacity()
            } else {
                0
            },
        )?;

        // NOTE: retired growth buffers are NOT flushed here. Retirement
        // cadence is the consumer's call (the demo renderer flushes +
        // trims on growth frames / every 4th flush): flushing retired
        // buffers inside ensure_capacity ran on every flush and cost
        // tens of ms when the pool was large. Backends used with this
        // store must tolerate retired buffers lingering until the
        // consumer's safe point (the demo constructs its device with
        // effectively unlimited pool limits for exactly this reason).

        Ok(())
    }

    pub(crate) fn flush_snapshots(
        &mut self,
        snapshots: Vec<CellUploadSnapshot>,
        cells: &CellStore,
        gpu: &dyn GpuDevice,
    ) -> FlushOutcome {
        let mut first_error = None;
        // Commit finished growths first so their cells unblock below
        // (snapshots re-taken this flush bind to the new ranges);
        // in-flight or failed growths block their cells this flush.
        let mut blocked_cells = self.poll_pending_growths(&mut first_error);

        if let Err(failure) = self.run_compaction(cells, gpu) {
            first_error.get_or_insert(failure.error);
            blocked_cells.extend(failure.uncertain_cells);
        }

        blocked_cells.extend(
            snapshots
                .iter()
                .filter(|snapshot| self.allocator.is_gpu_quarantined(snapshot.id))
                .map(|snapshot| snapshot.id),
        );

        let mut upload_snapshots = Vec::with_capacity(snapshots.len());
        let mut restore_snapshots = Vec::new();

        // Drop completed in-flight uses once per flush so the idle
        // filter below drains only genuinely unfinished work.
        {
            let _idle_span = tracing::info_span!("flush_idle_filter").entered();
            self.scheduler.prune_completed();

            for snapshot in snapshots {
                let idle = match self.scheduler.cell_is_idle(snapshot.key) {
                    Ok(idle) => idle,
                    Err(error) => {
                        first_error.get_or_insert(BrickHubError::Gpu(error));
                        false
                    }
                };

                if blocked_cells.contains(&snapshot.id) || !idle {
                    restore_snapshots.push(snapshot);
                } else if !snapshot.ranges.is_empty() {
                    upload_snapshots.push(snapshot);
                }
            }
        }

        // Submit undersized-allocation growths without waiting; their
        // cells restore snapshots this flush and upload next flush
        // once poll_pending_growths commits the enlarged ranges.
        {
            let _grow_span = tracing::info_span!("flush_grow_submit").entered();
            self.grow_undersized_allocations(
                &mut upload_snapshots,
                &mut restore_snapshots,
                cells,
                gpu,
                &mut first_error,
            );
        }

        if let Err(error) = self.bind_snapshot_destinations(&mut upload_snapshots, cells) {
            first_error.get_or_insert(error);
            restore_snapshots.extend(upload_snapshots);
            return FlushOutcome {
                restore_snapshots,
                error: first_error,
            };
        }

        if let Err(error) =
            self.scheduler
                .execute_delta_uploads(&upload_snapshots, cells, &self.buffers, gpu)
        {
            first_error.get_or_insert(error.into());
            restore_snapshots.extend(upload_snapshots);
        }

        FlushOutcome {
            restore_snapshots,
            error: first_error,
        }
    }

    /// Grows allocations whose cell outgrew its variable admission (edits
    /// appended bricks/buckets past the allocated counts). Runs after the
    /// idle filter, so migration copies never race in-flight GPU use;
    /// cells blocked by quarantine or a pending compaction keep their
    /// snapshots for the next flush.
    fn grow_undersized_allocations(
        &mut self,
        upload_snapshots: &mut Vec<CellUploadSnapshot>,
        restore_snapshots: &mut Vec<CellUploadSnapshot>,
        cells: &CellStore,
        gpu: &dyn GpuDevice,
        first_error: &mut Option<BrickHubError>,
    ) {
        let pending = std::mem::take(upload_snapshots);
        for snapshot in pending {
            let required = self.allocator.get(snapshot.id).and_then(|allocation| {
                let slot = cells.get_slot(snapshot.id)?;
                let state = slot.lock().ok()?;
                let map = state.cell_ref().map();
                let required_bricks = map.physical_brick_count();
                let required_materials = map.material_element_count();
                (required_bricks > allocation.get_brick().count()
                    || required_materials > allocation.get_material().count())
                .then_some((required_bricks, required_materials))
            });
            let Some((required_bricks, required_materials)) = required else {
                upload_snapshots.push(snapshot);
                continue;
            };
            let blocked = self.allocator.is_gpu_quarantined(snapshot.id)
                || self.compaction_pending.as_ref().is_some_and(|pending| {
                    pending.reservations.iter().any(|r| r.id() == snapshot.id)
                })
                || self
                    .pending_growths
                    .iter()
                    .any(|pending| pending.reservation.id() == snapshot.id);
            if blocked {
                restore_snapshots.push(snapshot);
                continue;
            }
            let new_brick_count = allocators::allocated_brick_count(required_bricks);
            // Brick growth keeps the historical one-bucket-per-brick
            // material sizing; materials-only growth (edits allocating
            // buckets beyond the admitted distinct count) grows just past
            // the requirement plus slack.
            let allocation = self.allocator.get(snapshot.id).expect("allocation exists");
            let new_material_count = if new_brick_count > allocation.get_brick().count() {
                ((new_brick_count + 1) * crate::consts::VOXELS_PER_BRICK).max(required_materials)
            } else {
                required_materials + 8 * crate::consts::VOXELS_PER_BRICK
            };
            match self.submit_growth(
                snapshot.id,
                snapshot.key,
                new_brick_count,
                new_material_count,
                gpu,
            ) {
                // Submitted but not committed: the delta upload waits
                // for a later flush (snapshot restored and re-taken
                // once the growth commits), exactly like a pending
                // compaction cell.
                Ok(()) => restore_snapshots.push(snapshot),
                Err(error) => {
                    first_error.get_or_insert(error);
                    restore_snapshots.push(snapshot);
                }
            }
        }
    }

    /// Polls submitted growth migrations: commits those whose copies
    /// finished, quarantines failures, and keeps the rest pending.
    /// Returns the set of cells still blocked this flush (growth in
    /// flight or just quarantined). Runs at flush start, before any
    /// destination binding, so newly committed ranges are usable by
    /// this flush's uploads.
    fn poll_pending_growths(&mut self, first_error: &mut Option<BrickHubError>) -> HashSet<IVec3> {
        let mut blocked = HashSet::new();
        let mut remaining: Vec<PendingGrowth> = Vec::new();
        for pending in std::mem::take(&mut self.pending_growths) {
            let mut all_complete = true;
            let mut completion_error = None;
            for completion in &pending.completions {
                match completion.is_complete() {
                    Ok(true) => {}
                    Ok(false) => all_complete = false,
                    Err(error) => {
                        all_complete = false;
                        completion_error.get_or_insert(error);
                    }
                }
            }
            if let Some(error) = completion_error {
                // A copy failed on the GPU: destination contents are
                // uncertain, so quarantine exactly like a failed
                // synchronous growth wait used to.
                let _ = self
                    .allocator
                    .quarantine_compaction(std::slice::from_ref(&pending.reservation));
                first_error.get_or_insert(BrickHubError::Gpu(error));
                blocked.insert(pending.reservation.id());
            } else if all_complete {
                if let Err(error) = self.allocator.commit_growth(&pending.reservation) {
                    first_error.get_or_insert(BrickHubError::Allocation(error));
                    blocked.insert(pending.reservation.id());
                }
            } else {
                blocked.insert(pending.reservation.id());
                remaining.push(pending);
            }
        }
        self.pending_growths = remaining;
        blocked
    }

    /// Submits one cell's growth migration without waiting: reserves
    /// the new ranges, copies the old contents (migration machinery),
    /// and parks the reservation in `pending_growths` for a later
    /// flush to commit once the copies finish (see
    /// `poll_pending_growths`). The caller's snapshot restores and
    /// retries after the commit. Submit-time failures cancel (or
    /// quarantine, when the destination is uncertain) immediately,
    /// matching the previous synchronous failure handling.
    fn submit_growth(
        &mut self,
        id: IVec3,
        key: CellKey,
        new_brick_count: usize,
        new_material_count: usize,
        gpu: &dyn GpuDevice,
    ) -> Result<(), BrickHubError> {
        let reservation = self
            .allocator
            .reserve_growth(id, new_brick_count, new_material_count)
            .map_err(BrickHubError::Allocation)?;

        if let Err(error) = self.ensure_capacity(gpu) {
            let _ = self.allocator.cancel_growth(&reservation);
            return Err(error);
        }

        self.scheduler.enqueue_migration_for_key(&reservation, key);
        if let Err(error) = self.scheduler.resolve_migrations() {
            let _ = self.allocator.cancel_growth(&reservation);
            return Err(BrickHubError::MigrationResolve(error));
        }

        match self.scheduler.submit_migrations(&self.buffers, gpu) {
            Ok(completions) => {
                self.pending_growths.push(PendingGrowth {
                    reservation,
                    completions,
                });
                Ok(())
            }
            Err(failure) => {
                if failure.destination_uncertain {
                    let _ = self
                        .allocator
                        .quarantine_compaction(std::slice::from_ref(&reservation));
                } else {
                    let _ = self.allocator.cancel_growth(&reservation);
                }
                Err(BrickHubError::Gpu(failure.error))
            }
        }
    }

    pub(crate) fn compact(
        &mut self,
        cells: &CellStore,
        gpu: &dyn GpuDevice,
    ) -> Result<(), BrickHubError> {
        self.ensure_capacity(gpu)?;
        self.run_compaction(cells, gpu)
            .map_err(|failure| failure.error)
    }

    fn run_compaction(
        &mut self,
        cells: &CellStore,
        gpu: &dyn GpuDevice,
    ) -> Result<(), CompactionFailure> {
        if let Some(pending) = self.compaction_pending.take() {
            let mut all_complete = true;
            let mut completion_error = None;

            for completion in &pending.completions {
                match completion.is_complete() {
                    Ok(true) => {}
                    Ok(false) => all_complete = false,
                    Err(error) => {
                        all_complete = false;
                        completion_error.get_or_insert(error);
                    }
                }
            }
            if let Some(error) = completion_error {
                // A copy failed on the GPU: quarantine and retry later.
                let result = self.allocator.quarantine_compaction(&pending.reservations);
                result.map_err(|e| CompactionFailure::safe(BrickHubError::Allocation(e)))?;
                return Err(CompactionFailure {
                    error: BrickHubError::Gpu(error),
                    uncertain_cells: pending.reservations.iter().map(|r| r.id()).collect(),
                });
            }

            if all_complete {
                self.allocator
                    .commit_compaction(&pending.reservations)
                    .map_err(|e| CompactionFailure::safe(BrickHubError::Allocation(e)))?;
                return Ok(());
            }
            // Still in flight: put it back and skip this frame.
            self.compaction_pending = Some(pending);
            return Ok(());
        }

        let reservations = self
            .reserve_compaction_if_needed(cells)
            .map_err(CompactionFailure::safe)?;
        let Some(reservations) = reservations else {
            return Ok(());
        };
        self.execute_compaction_reservations(reservations, cells, gpu)
    }

    fn execute_compaction_reservations(
        &mut self,
        reservations: Vec<allocators::CompactionReservation>,
        cells: &CellStore,
        gpu: &dyn GpuDevice,
    ) -> Result<(), CompactionFailure> {
        if let Err(error) = self.ensure_capacity(gpu) {
            self.allocator
                .cancel_compaction(&reservations)
                .map_err(|error| CompactionFailure::safe(BrickHubError::Allocation(error)))?;
            return Err(CompactionFailure::safe(error));
        }

        for reservation in &reservations {
            let Some(key) = cells.cell_key(reservation.id()) else {
                self.allocator
                    .cancel_compaction(&reservations)
                    .map_err(|error| CompactionFailure::safe(BrickHubError::Allocation(error)))?;
                return Err(CompactionFailure::safe(BrickHubError::MissingCell(
                    reservation.id(),
                )));
            };

            self.scheduler.enqueue_migration_for_key(reservation, key);
        }

        if let Err(error) = self.scheduler.resolve_migrations() {
            let cleanup = self.allocator.cancel_compaction(&reservations);
            cleanup.map_err(|error| CompactionFailure::safe(BrickHubError::Allocation(error)))?;

            return Err(CompactionFailure::safe(BrickHubError::MigrationResolve(
                error,
            )));
        }

        match self.scheduler.submit_migrations(&self.buffers, gpu) {
            Ok(completions) => {
                // Defer the commit until the GPU copies finish; poll across frames.
                self.compaction_pending = Some(PendingCompaction {
                    reservations,
                    completions,
                });
                Ok(())
            }

            Err(failure) => {
                let uncertain_cells = if failure.destination_uncertain {
                    let result = self.allocator.quarantine_compaction(&reservations);
                    result.map_err(|error| {
                        CompactionFailure::safe(BrickHubError::Allocation(error))
                    })?;

                    reservations
                        .iter()
                        .map(|reservation| reservation.id())
                        .collect()
                } else {
                    let result = self.allocator.cancel_compaction(&reservations);
                    result.map_err(|error| {
                        CompactionFailure::safe(BrickHubError::Allocation(error))
                    })?;

                    HashSet::new()
                };
                return Err(CompactionFailure {
                    error: BrickHubError::Gpu(failure.error),
                    uncertain_cells,
                });
            }
        }
    }

    fn bind_snapshot_destinations(
        &self,
        snapshots: &mut [CellUploadSnapshot],
        cells: &CellStore,
    ) -> Result<(), BrickHubError> {
        for snapshot in snapshots {
            let Some(allocation) = self.allocator.get(snapshot.id) else {
                return Err(BrickHubError::MissingAllocation(snapshot.id));
            };

            if !cells.is_resident_key(snapshot.key) {
                return Err(BrickHubError::CellEvicting(snapshot.id));
            }
            // Density is skipped when the consumer never samples it when this particular cell has no GPU density range
            snapshot.ranges.retain(|range| match range.storage {
                StorageType::Density => {
                    self.density_enabled && allocation.get_density().count() > 0
                }
                _ => true,
            });
            for range in &mut snapshot.ranges {
                range.destination = snapshot_destination(range.storage, allocation, range.from)
                    .ok_or(BrickHubError::Gpu(GpuError::CapacityOverflow))?;
            }
        }
        Ok(())
    }

    fn reserve_compaction_if_needed(
        &mut self,
        cells: &CellStore,
    ) -> Result<Option<Vec<allocators::CompactionReservation>>, BrickHubError> {
        if self.compaction_pending.is_some() {
            return Ok(None);
        }

        if !self.allocator.is_fragmented_for(BRICKS_PER_BRICKMAP) {
            return Ok(None);
        }

        let candidates = self.allocator.select_compaction_candidates();
        let mut eligible = Vec::with_capacity(candidates.len());

        for candidate in candidates {
            let id = candidate.get_id();
            if cells.ledger.has_pending_eviction(id) {
                continue;
            }

            let Some(key) = cells.cell_key(id) else {
                continue;
            };
            match self.scheduler.cell_is_idle(key) {
                Ok(true) => eligible.push(candidate),
                Ok(false) => {}
                Err(error) => return Err(BrickHubError::Gpu(error)),
            }
        }

        if eligible.is_empty() {
            return Ok(None);
        }

        self.allocator
            .reserve_compaction(&eligible)
            .map(Some)
            .map_err(BrickHubError::Allocation)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consts::VOXELS_PER_BRICK;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct StubCompletion {
        complete: Arc<AtomicBool>,
        fail: bool,
    }

    impl GpuCompletion for StubCompletion {
        fn is_complete(&self) -> Result<bool, GpuError> {
            if self.fail {
                Err(GpuError::Backend("stub copy failure".into()))
            } else {
                Ok(self.complete.load(Ordering::SeqCst))
            }
        }

        fn wait(&self) -> Result<(), GpuError> {
            if self.fail {
                Err(GpuError::Backend("stub copy failure".into()))
            } else {
                Ok(())
            }
        }
    }

    fn store_with_pending_growth(fail: bool) -> (GpuStore, IVec3, Arc<AtomicBool>, usize) {
        let mut store = GpuStore::default();
        let cell = IVec3::ZERO;
        let allocation = store
            .allocator
            .admit_cell(cell, 0, false, 64, 2 * VOXELS_PER_BRICK)
            .clone();
        let reservation = store
            .allocator
            .reserve_growth(
                cell,
                allocation.get_brick().count(),
                allocation.get_material().count() + 4 * VOXELS_PER_BRICK,
            )
            .expect("materials-only growth reserves");
        let complete = Arc::new(AtomicBool::new(false));
        store.pending_growths.push(PendingGrowth {
            reservation,
            completions: vec![Box::new(StubCompletion {
                complete: Arc::clone(&complete),
                fail,
            }) as Box<dyn GpuCompletion>],
        });
        let new_materials = allocation.get_material().count() + 4 * VOXELS_PER_BRICK;
        (store, cell, complete, new_materials)
    }

    #[test]
    fn pending_growth_blocks_until_complete_then_commits() {
        let (mut store, cell, complete, new_materials) = store_with_pending_growth(false);
        let old_materials = store.allocator.get(cell).unwrap().get_material().count();

        // Incomplete: blocked, allocation unchanged, no error.
        let mut error = None;
        let blocked = store.poll_pending_growths(&mut error);
        assert!(error.is_none());
        assert!(blocked.contains(&cell));
        assert_eq!(
            store.allocator.get(cell).unwrap().get_material().count(),
            old_materials
        );
        assert_eq!(store.pending_growths.len(), 1);

        // Complete: commits, cell unblocks with the enlarged range.
        complete.store(true, Ordering::SeqCst);
        let blocked = store.poll_pending_growths(&mut error);
        assert!(error.is_none());
        assert!(blocked.is_empty());
        assert!(store.pending_growths.is_empty());
        assert_eq!(
            store.allocator.get(cell).unwrap().get_material().count(),
            new_materials
        );
    }

    #[test]
    fn pending_growth_error_quarantines_and_blocks() {
        let (mut store, cell, _complete, _new_materials) = store_with_pending_growth(true);

        let mut error = None;
        let blocked = store.poll_pending_growths(&mut error);
        assert!(error.is_some(), "copy failure surfaces");
        assert!(blocked.contains(&cell));
        assert!(
            store.allocator.is_gpu_quarantined(cell),
            "failed growth quarantines the cell"
        );
        assert!(store.pending_growths.is_empty());
    }
}
