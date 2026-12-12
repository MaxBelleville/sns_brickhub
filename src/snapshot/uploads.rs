//! Upload snapshotting: the destructive take/restore protocol between
//! the CPU store and the GPU store. `snapshot_uploads` takes each
//! resident cell's pending dirty ranges (clamped to current lengths —
//! edits may have shrunk the vecs after registration); the GPU store
//! partitions the result into upload vs restore, and
//! `restore_snapshot_ranges` re-registers whatever could not upload so
//! the next flush retries it.

use std::sync::atomic::Ordering;

use crate::cell::CellStore;
use crate::cell::delta::StorageType;
use crate::processors::uploads::{CellUploadSnapshot, UploadRange};

impl CellStore {
    pub(crate) fn snapshot_uploads(&self) -> Result<Vec<CellUploadSnapshot>, crate::BrickHubError> {
        if !self.dirty.load(Ordering::Acquire) {
            return Ok(Vec::new());
        }

        let mut snapshots = Vec::new();
        for (id, slot) in self.directory.resident_slots() {
            let mut state = match slot.lock() {
                Ok(state) => state,
                Err(poisoned) => {
                    poisoned.into_inner().begin_eviction();
                    self.restore_snapshot_ranges(&snapshots)?;
                    return Err(crate::BrickHubError::CellPoisoned(id));
                }
            };

            if !state.get_resident() {
                continue;
            }

            let mut ranges = Vec::with_capacity(4);
            for storage in [
                StorageType::Brick,
                StorageType::Material,
                StorageType::Indices,
                StorageType::Density,
            ] {
                let Some((from, to)) = state.cell().delta().take(storage) else {
                    continue;
                };

                // Brick/material vecs can shrink after their dirty range
                // was registered (e.g. a remove edit applied between
                // generation commit and the first flush empties whole
                // bricks): clamp to the current lengths so upload
                // slicing stays in bounds. The dropped tail refers to
                // records that no longer exist; their index-grid entries
                // were cleared by the same edits and upload via Indices.
                let to = match storage {
                    StorageType::Brick => to.min(state.cell().map().physical_brick_count()),
                    StorageType::Material => to.min(state.cell().map().material_element_count()),
                    StorageType::Indices | StorageType::Density => to,
                };
                if from >= to {
                    continue;
                }

                ranges.push(UploadRange {
                    storage,
                    from,
                    to,
                    destination: 0,
                });
            }
            if !ranges.is_empty() {
                snapshots.push(CellUploadSnapshot {
                    id,
                    key: state.key(),
                    ranges,
                });
            }
        }
        self.dirty.store(false, Ordering::Release);
        Ok(snapshots)
    }

    pub(crate) fn restore_snapshot_ranges(
        &self,
        snapshots: &[CellUploadSnapshot],
    ) -> Result<(), crate::BrickHubError> {
        let mut restored = false;
        for snapshot in snapshots {
            let Some(slot) = self.directory.slot_arc(snapshot.id) else {
                continue;
            };

            let mut state = match slot.lock() {
                Ok(state) => state,
                Err(poisoned) => {
                    let mut state = poisoned.into_inner();
                    state.begin_eviction();
                    return Err(crate::BrickHubError::CellPoisoned(snapshot.id));
                }
            };

            if !state.get_resident() || state.key() != snapshot.key {
                continue;
            }

            for range in &snapshot.ranges {
                state
                    .cell()
                    .delta()
                    .register_range(range.storage, range.from, range.to);
                restored = true;
            }
        }
        if restored {
            self.dirty.store(true, Ordering::Release);
        }
        Ok(())
    }
}
