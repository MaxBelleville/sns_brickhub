use crate::cell::{CellHandle, CellSlot};
use crate::consts::MaterialID;
use crate::directory::DirectorySlot;
use crate::residency::{
    ResidencyManager, Section, classify_ring, classify_section, section_of_cell,
};
use crate::{BrickHubCell, CellKey, GenerationToken};
use bevy_math::*;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

#[derive(Default)]
pub(crate) struct CellStore {
    /// The cell directory (nodes, tiles, membership epochs).
    pub(crate) directory: crate::directory::CellDirectory,
    pub(crate) residency: ResidencyManager,
    /// Generation ledger: token epochs, issued section extents, pending
    /// evictions (see `snapshot::ledger`).
    pub(crate) ledger: crate::snapshot::GenerationLedger,
    next_cell_generation: u64,

    pub(crate) dirty: Arc<AtomicBool>,

    look_at: Option<Vec3>,

    /// Section index: per-section cell lists + summary tree for
    /// pruned region queries (see `cell::summary`).
    pub(crate) summary: crate::cell::summary::SummaryTree,
}

impl CellStore {
    /// Resident cell ids from the section index (maintained on
    /// insert/evict) — no slot locks. Mid-eviction cells remain listed
    /// until their eviction completes (section_cells pruning), matching
    /// directory residency.
    pub(crate) fn resident_snapshot_ids(&self) -> std::collections::HashSet<IVec3> {
        self.summary.resident_ids()
    }

    pub(crate) fn get_slot(&self, id: IVec3) -> Option<Arc<Mutex<CellSlot>>> {
        self.directory.slot_arc(id)
    }

    pub(crate) fn contains(&self, id: IVec3) -> bool {
        self.directory.slot_arc(id).is_some()
    }

    pub(crate) fn cell_key(&self, id: IVec3) -> Option<CellKey> {
        let slot = self.directory.slot_arc(id)?;
        let state = slot.lock().ok()?;
        state.get_resident().then(|| state.key())
    }

    pub(crate) fn cell_handle(&self, id: IVec3) -> Option<CellHandle> {
        let slot = self.directory.slot_arc(id)?;
        let state = slot.lock().ok()?;

        if !state.get_resident() {
            return None;
        }

        let key = state.key();
        drop(state);
        Some(CellHandle::new(key, slot, self.dirty.clone()))
    }

    pub(crate) fn insert_cell(&mut self, id: IVec3, cell: BrickHubCell) -> CellKey {
        self.next_cell_generation = self
            .next_cell_generation
            .checked_add(1)
            .expect("cell generation exhausted");

        let key = CellKey {
            id,
            generation: self.next_cell_generation,
        };

        // Superseding a tile changes tile-derived consumer state: bump
        // the tile generation so caches keyed on it invalidate.
        let supersedes_tile = self.directory.tile_at(id).is_some();
        self.directory.set_slot(
            id,
            DirectorySlot::Resident(Arc::new(Mutex::new(CellSlot::new(key, true, cell)))),
        );
        if supersedes_tile {
            self.directory.bump_tile_generation();
        }
        self.dirty.store(true, Ordering::Release);
        self.summary.note_insert(&self.directory, id);
        key
    }

    pub(crate) fn resident_cell_ids(&self) -> Result<Vec<IVec3>, crate::BrickHubError> {
        let mut ids = Vec::new();
        for (id, slot) in self.directory.resident_slots() {
            let state = slot
                .lock()
                .map_err(|_| crate::BrickHubError::CellPoisoned(id))?;
            if state.get_resident() {
                ids.push(id);
            }
        }
        ids.sort_unstable_by_key(|id| (id.x, id.y, id.z));
        Ok(ids)
    }

    pub(crate) fn used_material_ids(&self) -> Result<Vec<MaterialID>, crate::BrickHubError> {
        let mut ids = std::collections::BTreeSet::new();

        for id in self.resident_cell_ids()? {
            let slot = self
                .directory
                .slot_arc(id)
                .expect("resident cell remains in store");

            let mut state = slot
                .lock()
                .map_err(|_| crate::BrickHubError::CellPoisoned(id))?;
            ids.extend(state.cell().map().used_material_ids());
        }
        Ok(ids.into_iter().collect())
    }

    /// Every cell in the section has a resident slot.
    pub(crate) fn section_resident(&self, section: Section) -> bool {
        section
            .cell_ids()
            .iter()
            .all(|&id| self.cell_key(id).is_some())
    }

    pub(crate) fn validate_gpu_uses(&self, keys: &[CellKey]) -> Result<(), crate::BrickHubError> {
        let mut first_error = None;
        for &key in keys {
            let Some(slot) = self.directory.slot_arc(key.id) else {
                first_error.get_or_insert(crate::BrickHubError::MissingCell(key.id));
                continue;
            };

            let state = match slot.lock() {
                Ok(state) => state,
                Err(_) => {
                    first_error.get_or_insert(crate::BrickHubError::CellPoisoned(key.id));
                    continue;
                }
            };

            if state.key() != key {
                first_error.get_or_insert(crate::BrickHubError::MissingCell(key.id));
            } else if !state.get_resident() {
                first_error.get_or_insert(crate::BrickHubError::CellEvicting(key.id));
            }
        }
        first_error.map_or(Ok(()), Err)
    }

    pub(crate) fn classify_ring(&self, id: IVec3, view: IVec3) -> Option<u8> {
        classify_ring(id, view, self.look_at)
    }

    pub(crate) fn classify_section(&self, section: IVec2, view: IVec2) -> Option<u8> {
        classify_section(section, view, self.look_at)
    }

    pub(crate) fn begin_generation(&mut self, id: IVec3, view: IVec3) -> Option<GenerationToken> {
        self.classify_ring(id, view)?;
        self.begin_generation_unchecked(id)
    }

    pub(crate) fn is_resident_key(&self, key: CellKey) -> bool {
        self.directory.slot_arc(key.id).is_some_and(|slot| {
            slot.lock()
                .is_ok_and(|slot| slot.key() == key && slot.get_resident())
        })
    }

    pub(crate) fn set_look_at(&mut self, look_at: Option<Vec3>) {
        self.look_at = look_at;
    }
    pub(crate) fn has_pending_uploads(&self) -> bool {
        self.dirty.load(Ordering::Acquire)
    }

    #[allow(dead_code)]
    pub(crate) fn mark_dirty(&self) {
        self.dirty.store(true, Ordering::Release);
    }

    /// Section generation has already been classified in 2D; do not re-run the 3D cell cone rule.
    pub(crate) fn begin_generation_unchecked(&mut self, id: IVec3) -> Option<GenerationToken> {
        if self.directory.slot_arc(id).is_some() {
            return None;
        }
        Some(self.ledger.issue(id))
    }

    /// Issues a fresh generation epoch for `id`, superseding any pending
    /// generation for the cell. Callers gate admission themselves.
    /// Starts a regeneration job for an already-resident cell (e.g. a
    /// coarse-LOD generation that must be redone at full resolution). The
    /// cell stays resident and readable while the job runs; commit via
    /// `replace_cell`. Returns `None` when the cell is not resident.
    pub(crate) fn begin_regeneration(&mut self, id: IVec3) -> Option<GenerationToken> {
        let slot = self.directory.slot_arc(id)?;
        if !slot.lock().ok()?.get_resident() {
            return None;
        }
        Some(self.ledger.issue(id))
    }

    /// Replaces a resident cell's contents in place (same slot and cell
    /// key), for regeneration commits. Returns `false` when the cell is
    /// not resident.
    pub(crate) fn replace_cell(&mut self, id: IVec3, cell: BrickHubCell) -> bool {
        let Some(slot) = self.directory.slot_arc(id) else {
            return false;
        };
        let Ok(mut state) = slot.lock() else {
            return false;
        };
        if !state.get_resident() {
            return false;
        }
        *state.cell() = cell;
        drop(state);
        self.dirty.store(true, Ordering::Release);
        true
    }

    pub(crate) fn complete_eviction(&mut self, key: CellKey) {
        if self
            .directory
            .slot_arc(key.id)
            .is_some_and(|slot| slot.lock().is_ok_and(|slot| slot.key() == key))
        {
            self.directory.remove_slot(key.id);
        }

        self.ledger.remove_pending_eviction(key);
        self.summary.note_evict(&self.directory, key.id);
    }

    pub(crate) fn begin_evict(
        &mut self,
        id: IVec3,
        ring: u8,
    ) -> Result<CellKey, crate::BrickHubError> {
        self.ledger.clear_generation(id);
        let Some(slot) = self.directory.slot_arc(id) else {
            return Err(crate::BrickHubError::MissingCell(id));
        };

        let key = match slot.lock() {
            Ok(mut slot) => {
                slot.begin_eviction();
                slot.key()
            }
            Err(poisoned) => {
                let mut slot = poisoned.into_inner();
                slot.begin_eviction();
                slot.key()
            }
        };

        self.residency.remove(id, ring);
        self.residency.remove_section(section_of_cell(id), ring);
        self.ledger.insert_pending_eviction(key, ring);
        Ok(key)
    }
}
