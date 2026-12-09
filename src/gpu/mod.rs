pub(crate) mod allocators;
pub(crate) mod device;
pub mod grid;
pub(crate) mod scheduler;
use crate::consts::{BRICKS_PER_BRICKMAP, MATERIALS_PER_WORD};

use crate::cpu::{CellUploadSnapshot, StorageType};
use crate::error::{BrickHubError, CompactionFailure};
use crate::{CellKey, CellStore};
use allocators::{CellAllocation, CompactionReservation, DeviceAllocator};
use bevy_math::IVec3;
use device::Buffers;
use scheduler::DeviceScheduler;
use sns_helper::prelude::{GpuCompletion, GpuDevice, GpuError};
use std::collections::HashSet;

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

pub(crate) struct GpuStore {
    buffers: Buffers,
    allocator: DeviceAllocator,
    scheduler: DeviceScheduler,
    compaction_pending: Option<PendingCompaction>,
    density_enabled: bool,
}

impl Default for GpuStore {
    fn default() -> Self {
        Self {
            buffers: Buffers::default(),
            allocator: DeviceAllocator::default(),
            scheduler: DeviceScheduler::default(),
            compaction_pending: None,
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
    ) {
        self.allocator
            .admit_cell(id, ring, density_enabled, physical_bricks);
    }

    pub(crate) fn reserve_cells(
        &mut self,
        cells: usize,
        bricks_per_cell: usize,
        density_cells: usize,
    ) {
        self.allocator
            .reserve_cells(cells, bricks_per_cell, density_cells.min(cells));
    }

    pub(crate) fn allocation(&self, id: IVec3) -> Option<allocators::CellAllocation> {
        self.allocator.get(id).copied()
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

        gpu.flush_retired_buffers()?;

        Ok(())
    }

    pub(crate) fn flush_snapshots(
        &mut self,
        snapshots: Vec<CellUploadSnapshot>,
        cells: &CellStore,
        gpu: &dyn GpuDevice,
    ) -> FlushOutcome {
        let mut first_error = None;
        let mut blocked_cells = HashSet::new();

        if let Err(failure) = self.run_compaction(cells, gpu) {
            first_error = Some(failure.error);
            blocked_cells = failure.uncertain_cells;
        }

        blocked_cells.extend(
            snapshots
                .iter()
                .filter(|snapshot| self.allocator.is_gpu_quarantined(snapshot.id))
                .map(|snapshot| snapshot.id),
        );

        let mut upload_snapshots = Vec::with_capacity(snapshots.len());
        let mut restore_snapshots = Vec::new();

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

        // Grow undersized variable allocations synchronously (migration
        // copies complete before destinations are bound below, so delta
        // uploads in this flush land in the new ranges).
        self.grow_undersized_allocations(
            &mut upload_snapshots,
            &mut restore_snapshots,
            cells,
            gpu,
            &mut first_error,
        );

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
            let required_bricks = self.allocator.get(snapshot.id).and_then(|allocation| {
                let slot = cells.get_slot(snapshot.id)?;
                let state = slot.lock().ok()?;
                let map = state.cell_ref().map();
                let required_bricks = map.physical_brick_count();
                let required_materials = map.material_element_count();
                (required_bricks > allocation.get_brick().count()
                    || required_materials > allocation.get_material().count())
                .then_some(required_bricks)
            });
            let Some(required_bricks) = required_bricks else {
                upload_snapshots.push(snapshot);
                continue;
            };
            let blocked = self.allocator.is_gpu_quarantined(snapshot.id)
                || self.compaction_pending.as_ref().is_some_and(|pending| {
                    pending.reservations.iter().any(|r| r.id() == snapshot.id)
                });
            if blocked {
                restore_snapshots.push(snapshot);
                continue;
            }
            let new_brick_count = allocators::allocated_brick_count(required_bricks);
            match self.grow_cell_allocation(snapshot.id, snapshot.key, new_brick_count, gpu) {
                Ok(()) => upload_snapshots.push(snapshot),
                Err(error) => {
                    first_error.get_or_insert(error);
                    restore_snapshots.push(snapshot);
                }
            }
        }
    }

    /// Synchronously grows one cell's brick/material ranges: reserves the
    /// new ranges, copies the old contents (migration machinery), waits for
    /// the copies, then commits the allocator swap. On failure the cell's
    /// snapshot is restored by the caller and retried next flush (or the
    /// reservation is quarantined when a submitted copy's destination is
    /// uncertain, matching compaction failure handling).
    fn grow_cell_allocation(
        &mut self,
        id: IVec3,
        key: CellKey,
        new_brick_count: usize,
        gpu: &dyn GpuDevice,
    ) -> Result<(), BrickHubError> {
        let reservation = self
            .allocator
            .reserve_growth(id, new_brick_count)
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
                for completion in &completions {
                    if let Err(error) = completion.wait() {
                        let _ = self
                            .allocator
                            .quarantine_compaction(std::slice::from_ref(&reservation));
                        return Err(BrickHubError::Gpu(error));
                    }
                }
                self.allocator
                    .commit_growth(&reservation)
                    .map_err(BrickHubError::Allocation)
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
        let ring = 0;
        if self.compaction_pending.is_some() {
            return Ok(None);
        }

        if !self.allocator.is_fragmented_for(BRICKS_PER_BRICKMAP) {
            return Ok(None);
        }

        let candidates = self.allocator.select_compaction_candidates(ring);
        let mut eligible = Vec::with_capacity(candidates.len());

        for candidate in candidates {
            let id = candidate.get_id();
            if cells.has_pending_eviction(id) {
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
