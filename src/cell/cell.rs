use super::delta::{CellDelta, StorageType};
use crate::brickmap::storage as map;
use crate::consts::{
    DENSITY_CORNERS_PER_AXIS, DENSITY_WORDS_PER_CELL, INDEX_WORDS_PER_CELL, MaterialID,
};
use crate::error::CellAccessError;
use bevy_math::prelude::*;
use sns_helper::prelude::{Noise3d, NoiseKind3d, NoiseSampler, SampledNoise3d};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Point-in-time copy of a cell's GPU-bound words. The layout is
/// version-locked to the current sector index format (`INDEX_WORDS_PER_CELL`
/// words: sector bases/masks, fill classes, flags) and brick records in
/// sector order; snapshots are not persisted anywhere, so a length mismatch
/// on load is a hard panic rather than a migration (clean break, D4).
/// Per-voxel materials are not stored beyond the single `material` field
/// (pre-existing limitation; restore fills buckets with it).
#[derive(Clone, Debug, Default)]
pub struct CellSnapshot {
    pub density_words: Vec<u32>,
    pub index_words: Vec<u32>,

    pub brick_words: Vec<u32>,
    pub material: MaterialID,
}

/// A uniform tile: one cell's worth of state held without allocating a
/// resident [`BrickHubCell`] (the CellManagerNode directory level — see
/// `BrickHub::fill_tiles`). Tiles are *not* resident: they do not render
/// and are not returned by cell handles, but they record known content
/// for a region so huge constant areas cost one directory slot per cell
/// (or one root entry per 16³ node region) instead of a resident cell
/// each. Generation supersedes a tile (a committed generated cell
/// replaces the slot); admission materializes it (see
/// [`CellTile::materialize`]), and edits landing on a tile materialize
/// it instead of reporting it missing (`BrickHub::apply_edits`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellTile {
    /// Known-empty cell.
    Air,
    /// Cell solid-filled with one material.
    Solid(MaterialID),
}

impl CellTile {
    /// Builds the resident cell this tile materializes to on admission.
    pub(crate) fn materialize(self) -> BrickHubCell {
        match self {
            CellTile::Air => BrickHubCell::default(),
            CellTile::Solid(material) => BrickHubCell::solid(material),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CellDirtyRanges {
    pub density: Option<(usize, usize)>,
    pub indices: Option<(usize, usize)>,
    pub bricks: Option<(usize, usize)>,
    pub material: Option<(usize, usize)>,
}

pub struct BrickHubCell {
    pub(super) map: map::BrickMap,
    pub(super) delta: CellDelta,
}
impl Default for BrickHubCell {
    fn default() -> Self {
        let mut delta = CellDelta::default();

        delta.register_range(StorageType::Indices, 0, INDEX_WORDS_PER_CELL);
        delta.register_range(StorageType::Density, 0, DENSITY_WORDS_PER_CELL);
        Self {
            map: map::BrickMap::default(),
            delta,
        }
    }
}
impl BrickHubCell {
    pub fn map(&self) -> &map::BrickMap {
        &self.map
    }

    pub fn voxel_count(&self) -> usize {
        self.map.voxel_count()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub(crate) fn delta(&mut self) -> &mut CellDelta {
        &mut self.delta
    }
}

pub(crate) struct CellSlot {
    key: super::CellKey,
    state: CellState,
    cell: BrickHubCell,
}

impl CellSlot {
    pub fn key(&self) -> super::CellKey {
        self.key
    }
    pub fn begin_eviction(&mut self) {
        self.state = CellState::Evicting;
    }
    pub fn get_resident(&self) -> bool {
        self.state == CellState::Resident
    }
    pub fn cell(&mut self) -> &mut BrickHubCell {
        &mut self.cell
    }
    pub fn cell_ref(&self) -> &BrickHubCell {
        &self.cell
    }

    pub(crate) fn new(key: super::CellKey, resident: bool, cell: BrickHubCell) -> Self {
        Self {
            key,
            state: if resident {
                CellState::Resident
            } else {
                CellState::Evicting
            },
            cell,
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum CellState {
    Resident,
    Evicting,
}

#[derive(Clone)]
pub struct CellHandle {
    key: super::CellKey,
    slot: Arc<Mutex<CellSlot>>,
    dirty: Arc<AtomicBool>,
}

impl CellHandle {
    pub fn id(&self) -> IVec3 {
        self.key.id
    }

    pub fn key(&self) -> CellKey {
        self.key
    }

    pub fn sample_noise<K, T>(&self, noise: &NoiseSampler<T>, kind: K, seed: i32) -> SampledNoise3d
    where
        K: NoiseKind3d,
        T: Noise3d<K>,
    {
        let _ = kind;
        let pos = self.key.id.as_vec3();
        noise.sample_vec3::<K>(pos, UVec3::splat(DENSITY_CORNERS_PER_AXIS as u32), seed)
    }

    pub fn with_mut<R>(
        &self,
        edit: impl FnOnce(&mut BrickHubCell) -> R,
    ) -> Result<R, CellAccessError> {
        let mut slot = self
            .slot
            .lock()
            .map_err(|_| CellAccessError::Poisoned(self.key.id))?;
        if slot.state != CellState::Resident {
            return Err(CellAccessError::Inactive(self.key.id));
        }
        let result = edit(&mut slot.cell);
        self.dirty.store(true, Ordering::Release);
        Ok(result)
    }

    pub fn voxel_count(&self) -> Result<usize, CellAccessError> {
        self.with(|cell| cell.voxel_count())
    }

    pub fn is_empty(&self) -> Result<bool, CellAccessError> {
        self.with(|cell| cell.is_empty())
    }

    pub fn with<R>(&self, read: impl FnOnce(&BrickHubCell) -> R) -> Result<R, CellAccessError> {
        let slot = self
            .slot
            .lock()
            .map_err(|_| CellAccessError::Poisoned(self.key.id))?;
        if slot.state != CellState::Resident {
            return Err(CellAccessError::Inactive(self.key.id));
        }
        Ok(read(&slot.cell))
    }

    pub(crate) fn new(key: CellKey, slot: Arc<Mutex<CellSlot>>, dirty: Arc<AtomicBool>) -> Self {
        Self { key, slot, dirty }
    }
}

/// Identifies one admission lifetime at a spatial coordinate.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CellKey {
    pub id: IVec3,
    pub generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GenerationToken {
    id: IVec3,
    epoch: u64,
}

impl GenerationToken {
    pub fn id(self) -> IVec3 {
        self.id
    }
    pub fn epoch(self) -> u64 {
        self.epoch
    }

    pub(crate) fn new(id: IVec3, epoch: u64) -> Self {
        Self { id, epoch }
    }
}

pub struct GeneratedCell {
    token: GenerationToken,
    cell: BrickHubCell,
    /// Pre-computed residency ring (clipmap level) for this cell's section,
    /// computed on the generation worker using the view section that was current
    /// when generation started. `None` means the section is outside residency.
    /// The commit phase uses this instead of re-classifying under the mutex.
    ring: Option<u8>,
}

impl GeneratedCell {
    pub fn new(token: GenerationToken, cell: BrickHubCell, ring: Option<u8>) -> Self {
        Self { token, cell, ring }
    }
    /// Ticket identifying the generation job that produced this cell.
    pub fn token(&self) -> &GenerationToken {
        &self.token
    }

    pub fn cell_ref(&self) -> &BrickHubCell {
        &self.cell
    }

    pub(crate) fn cell(self) -> BrickHubCell {
        self.cell
    }

    /// Pre-computed residency ring, if the section was inside residency when
    /// generation started. `None` means outside residency.
    pub fn ring(&self) -> Option<u8> {
        self.ring
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeneratedCellStatus {
    Committed,
    /// A regeneration result replaced a resident cell's contents in place
    /// (see `BrickHub::commit_regenerated_cell`).
    Replaced,
    EvictionPending,
    Stale,
    OutsideResidency,
    AlreadyResident,
    RejectedByResidency,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeneratedCellResult {
    pub id: IVec3,
    pub status: GeneratedCellStatus,
}
