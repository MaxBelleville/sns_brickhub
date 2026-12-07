pub(crate) mod density;
pub(crate) mod index;
pub(crate) mod map;
mod map_inner;
pub(crate) mod material;
pub mod residency;

use crate::cell::{CellHandle, CellSlot};
use crate::consts::MaterialID;
use crate::{BrickHubCell, CellKey, GenerationToken};
use bevy_math::{IVec2, IVec3, Vec3};
use residency::{
    ResidencyDecision, ResidencyManager, Section, SectionResidencyDecision, classify_ring,
    classify_section, section_of_cell,
};
use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

#[derive(Clone, Copy, Default, Eq, PartialEq, Hash)]
pub(crate) enum StorageType {
    Brick,
    Material,
    #[default]
    Indices,
    Density,
}

#[derive(Clone, Copy, Default, Eq, PartialEq)]
pub(crate) enum DeltaState {
    #[default]
    Inactive,
    Active,
}

#[derive(Default)]
pub(crate) struct CellDeltaRange {
    range: sns_helper::prelude::Range<usize>,
    state: DeltaState,
}

impl CellDeltaRange {
    pub(crate) fn register(&mut self, index: usize) {
        self.register_range(index, index + 1);
    }

    pub(crate) fn register_range(&mut self, from: usize, to: usize) {
        if self.state == DeltaState::Active {
            self.range.set_start(self.range.start().min(from));
            self.range.set_end(self.range.end().max(to));
        } else {
            self.range.set_start(from);
            self.range.set_end(to);
            self.state = DeltaState::Active;
        }
    }

    pub(crate) fn take(&mut self) -> Option<(usize, usize)> {
        if self.state == DeltaState::Active {
            let range = (self.range.start(), self.range.end());
            *self = Self::default();
            Some(range)
        } else {
            None
        }
    }

    /// Non-destructive view of the pending range, for diagnostics/tests.
    pub(crate) fn peek(&self) -> Option<(usize, usize)> {
        (self.state == DeltaState::Active).then(|| (self.range.start(), self.range.end()))
    }

    pub(crate) fn clear(&mut self) {
        *self = Self::default();
    }
}

#[derive(Default)]
pub(crate) struct CellDelta {
    dirty_brick: CellDeltaRange,
    dirty_material: CellDeltaRange,
    dirty_indices: CellDeltaRange,
    dirty_density: CellDeltaRange,
}

impl CellDelta {
    pub(crate) fn register(&mut self, storage: StorageType, index: usize) {
        self.range_mut(storage).register(index);
    }

    pub(crate) fn register_range(&mut self, storage: StorageType, from: usize, to: usize) {
        self.range_mut(storage).register_range(from, to);
    }

    pub(crate) fn take(&mut self, storage: StorageType) -> Option<(usize, usize)> {
        self.range_mut(storage).take()
    }

    pub(crate) fn peek(&self, storage: StorageType) -> Option<(usize, usize)> {
        match storage {
            StorageType::Brick => self.dirty_brick.peek(),
            StorageType::Material => self.dirty_material.peek(),
            StorageType::Indices => self.dirty_indices.peek(),
            StorageType::Density => self.dirty_density.peek(),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.dirty_brick.clear();
        self.dirty_material.clear();
        self.dirty_indices.clear();
        self.dirty_density.clear();
    }

    fn range_mut(&mut self, storage: StorageType) -> &mut CellDeltaRange {
        match storage {
            StorageType::Brick => &mut self.dirty_brick,
            StorageType::Material => &mut self.dirty_material,
            StorageType::Indices => &mut self.dirty_indices,
            StorageType::Density => &mut self.dirty_density,
        }
    }
}

pub(crate) struct UploadRange {
    pub(crate) storage: StorageType,
    pub(crate) from: usize,
    pub(crate) to: usize,
    pub(crate) destination: usize,
}

pub(crate) struct CellUploadSnapshot {
    pub(crate) id: IVec3,
    pub(crate) key: CellKey,
    pub(crate) ranges: Vec<UploadRange>,
}

/// Owns CPU cell state, generation tickets, and logical residency.
#[derive(Default)]
pub(crate) struct CellStore {
    cells: HashMap<IVec3, Arc<Mutex<CellSlot>>>,
    residency: ResidencyManager,

    generation_epochs: HashMap<IVec3, u64>,
    next_generation_epoch: u64,
    next_cell_generation: u64,

    pending_evictions: HashMap<CellKey, u8>,
    dirty: Arc<AtomicBool>,

    look_at: Option<Vec3>,
}

impl CellStore {
    pub(crate) fn has_pending_uploads(&self) -> bool {
        self.dirty.load(Ordering::Acquire)
    }

    #[allow(dead_code)]
    pub(crate) fn mark_dirty(&self) {
        self.dirty.store(true, Ordering::Release);
    }

    pub(crate) fn get_slot(&self, id: IVec3) -> Option<Arc<Mutex<CellSlot>>> {
        self.cells.get(&id).cloned()
    }

    pub(crate) fn resident_cell_ids(&self) -> Result<Vec<IVec3>, crate::BrickHubError> {
        let mut ids = Vec::new();
        for (&id, slot) in &self.cells {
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
            let slot = self.cells.get(&id).expect("resident cell remains in store");

            let mut state = slot
                .lock()
                .map_err(|_| crate::BrickHubError::CellPoisoned(id))?;
            ids.extend(state.cell().map().used_material_ids());
        }
        Ok(ids.into_iter().collect())
    }

    pub(crate) fn classify_ring(&self, id: IVec3, view: IVec3) -> Option<u8> {
        classify_ring(id, view, self.look_at)
    }

    pub(crate) fn classify_section(&self, section: IVec2, view: IVec2) -> Option<u8> {
        classify_section(section, view, self.look_at)
    }

    /// Every cell in the section has a resident slot.
    pub(crate) fn section_resident(&self, section: Section) -> bool {
        section
            .cell_ids()
            .iter()
            .all(|&id| self.cell_key(id).is_some())
    }

    pub(crate) fn touch_section(&mut self, section: IVec2, ring: u8, frame: u64) {
        self.residency.touch_section(section, ring, frame);
    }

    pub(crate) fn admit_section(
        &mut self,
        section: IVec2,
        ring: u8,
        cell_count: u8,
        frame: u64,
    ) -> SectionResidencyDecision {
        self.residency
            .admit_section(section, ring, cell_count, frame)
    }

    pub(crate) fn restore_section_admission(
        &mut self,
        section: IVec2,
        ring: u8,
        evicted: IVec2,
        frame: u64,
    ) {
        self.residency.remove_section(section, ring);
        self.residency.touch_section(evicted, ring, frame);
    }

    pub(crate) fn set_look_at(&mut self, look_at: Option<Vec3>) {
        self.look_at = look_at;
    }

    pub(crate) fn contains(&self, id: IVec3) -> bool {
        self.cells.contains_key(&id)
    }

    pub(crate) fn cell_key(&self, id: IVec3) -> Option<CellKey> {
        let slot = self.cells.get(&id)?;
        let state = slot.lock().ok()?;
        state.get_resident().then(|| state.key())
    }

    pub(crate) fn validate_gpu_uses(&self, keys: &[CellKey]) -> Result<(), crate::BrickHubError> {
        let mut first_error = None;
        for &key in keys {
            let Some(slot) = self.cells.get(&key.id) else {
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

    pub(crate) fn cell_handle(&self, id: IVec3) -> Option<CellHandle> {
        let slot = self.cells.get(&id)?.clone();
        let state = slot.lock().ok()?;

        if !state.get_resident() {
            return None;
        }

        let key = state.key();
        drop(state);
        Some(CellHandle::new(key, slot, self.dirty.clone()))
    }

    pub(crate) fn touch(&mut self, id: IVec3, ring: u8, frame: u64) {
        self.residency.touch(id, ring, frame);
    }

    pub(crate) fn admit(&mut self, id: IVec3, ring: u8, frame: u64) -> ResidencyDecision {
        self.residency.admit(id, ring, frame)
    }

    pub(crate) fn restore_admission(&mut self, id: IVec3, ring: u8, evicted: IVec3, frame: u64) {
        self.residency.remove(id, ring);
        self.residency.touch(evicted, ring, frame);
    }

    pub(crate) fn begin_generation(&mut self, id: IVec3, view: IVec3) -> Option<GenerationToken> {
        self.classify_ring(id, view)?;
        self.begin_generation_unchecked(id)
    }

    /// Section generation has already been classified in 2D; do not re-run the 3D cell cone rule.
    pub(crate) fn begin_generation_unchecked(&mut self, id: IVec3) -> Option<GenerationToken> {
        if self.cells.contains_key(&id) {
            return None;
        }

        self.next_generation_epoch = self
            .next_generation_epoch
            .checked_add(1)
            .expect("generation epoch exhausted");

        let token = GenerationToken::new(id, self.next_generation_epoch);
        self.generation_epochs.insert(id, token.epoch());
        Some(token)
    }

    pub(crate) fn cancel_generation(&mut self, token: GenerationToken) -> bool {
        if self.generation_epochs.get(&token.id()) == Some(&token.epoch()) {
            self.generation_epochs.remove(&token.id());
            true
        } else {
            false
        }
    }

    pub(crate) fn generation_is_current(&self, token: &GenerationToken) -> bool {
        self.generation_epochs.get(&token.id()) == Some(&token.epoch())
    }

    /// True while a generation job for this cell is still in flight.
    pub(crate) fn has_pending_generation(&self, id: IVec3) -> bool {
        self.generation_epochs.contains_key(&id)
    }

    pub(crate) fn finish_generation(&mut self, id: IVec3) {
        self.generation_epochs.remove(&id);
    }

    pub(crate) fn has_pending_eviction(&self, id: IVec3) -> bool {
        self.pending_evictions.keys().any(|key| key.id == id)
    }

    pub(crate) fn pending_eviction_keys(&self) -> Vec<CellKey> {
        self.pending_evictions.keys().copied().collect()
    }

    pub(crate) fn has_pending_eviction_key(&self, key: CellKey) -> bool {
        self.pending_evictions.contains_key(&key)
    }

    pub(crate) fn complete_eviction(&mut self, key: CellKey) {
        if self
            .cells
            .get(&key.id)
            .is_some_and(|slot| slot.lock().is_ok_and(|slot| slot.key() == key))
        {
            self.cells.remove(&key.id);
        }

        self.pending_evictions.remove(&key);
    }

    pub(crate) fn begin_evict(
        &mut self,
        id: IVec3,
        ring: u8,
    ) -> Result<CellKey, crate::BrickHubError> {
        self.generation_epochs.remove(&id);
        let Some(slot) = self.cells.get(&id) else {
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
        self.pending_evictions.insert(key, ring);
        Ok(key)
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

        self.cells
            .insert(id, Arc::new(Mutex::new(CellSlot::new(key, true, cell))));
        self.dirty.store(true, Ordering::Release);
        key
    }

    pub(crate) fn snapshot_uploads(&self) -> Result<Vec<CellUploadSnapshot>, crate::BrickHubError> {
        if !self.dirty.load(Ordering::Acquire) {
            return Ok(Vec::new());
        }

        let mut snapshots = Vec::new();
        for (&id, slot) in &self.cells {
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
            let Some(slot) = self.cells.get(&snapshot.id) else {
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

    pub(crate) fn is_resident_key(&self, key: CellKey) -> bool {
        self.cells.get(&key.id).is_some_and(|slot| {
            slot.lock()
                .is_ok_and(|slot| slot.key() == key && slot.get_resident())
        })
    }
}
