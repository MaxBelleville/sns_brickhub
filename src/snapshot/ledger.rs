//! Generation ledger: which generation epochs are current, which
//! section extent each in-flight generation was issued for, and which
//! evictions are pending completion. Pure bookkeeping — directory
//! membership checks stay with the caller (`CellStore`).

use std::collections::HashMap;

use bevy_math::IVec3;

use crate::cell::CellKey;
use crate::cell::GenerationToken;
use crate::residency::Section;

#[derive(Default)]
pub(crate) struct GenerationLedger {
    /// Current generation epoch per cell (absent = no job in flight).
    generation_epochs: HashMap<IVec3, u64>,
    /// The section a pending generation was issued for, per cell. Section
    /// generation is issued for a whole column (possibly several cells);
    /// the commit path needs the issued extent — not a reconstruction from
    /// the cell alone — for residency accounting (`admit_section` budgets
    /// by `cell_count`). One entry per cell with a generation in flight;
    /// overwritten when a cell's generation is re-issued.
    generation_sections: HashMap<IVec3, Section>,
    next_generation_epoch: u64,
    /// Cell keys whose eviction has begun but not completed, with ring.
    pending_evictions: HashMap<CellKey, u8>,
}

impl GenerationLedger {
    /// Issues a fresh generation epoch for `id`, superseding any pending
    /// generation for the cell. Callers gate admission themselves.
    pub(crate) fn issue(&mut self, id: IVec3) -> GenerationToken {
        self.next_generation_epoch = self
            .next_generation_epoch
            .checked_add(1)
            .expect("generation epoch exhausted");

        let token = GenerationToken::new(id, self.next_generation_epoch);
        self.generation_epochs.insert(id, token.epoch());
        token
    }

    pub(crate) fn cancel(&mut self, token: GenerationToken) -> bool {
        if self.generation_epochs.get(&token.id()) == Some(&token.epoch()) {
            self.generation_epochs.remove(&token.id());
            self.generation_sections.remove(&token.id());
            true
        } else {
            false
        }
    }

    pub(crate) fn is_current(&self, token: &GenerationToken) -> bool {
        self.generation_epochs.get(&token.id()) == Some(&token.epoch())
    }

    /// True while a generation job for this cell is still in flight.
    pub(crate) fn has_pending_generation(&self, id: IVec3) -> bool {
        self.generation_epochs.contains_key(&id)
    }

    pub(crate) fn finish(&mut self, id: IVec3) {
        self.generation_epochs.remove(&id);
        self.generation_sections.remove(&id);
    }

    /// Drops any pending generation for `id` (eviction start).
    pub(crate) fn clear_generation(&mut self, id: IVec3) {
        self.generation_epochs.remove(&id);
        self.generation_sections.remove(&id);
    }

    pub(crate) fn set_section(&mut self, id: IVec3, section: Section) {
        self.generation_sections.insert(id, section);
    }

    pub(crate) fn section(&self, id: IVec3) -> Option<Section> {
        self.generation_sections.get(&id).copied()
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

    pub(crate) fn insert_pending_eviction(&mut self, key: CellKey, ring: u8) {
        self.pending_evictions.insert(key, ring);
    }

    pub(crate) fn remove_pending_eviction(&mut self, key: CellKey) {
        self.pending_evictions.remove(&key);
    }
}
