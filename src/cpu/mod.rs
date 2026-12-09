pub(crate) mod density;
pub(crate) mod index;
pub(crate) mod map;
mod map_inner;
pub(crate) mod material;
pub mod residency;

use crate::cell::{CellHandle, CellSlot, CellTile};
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

/// Flat quadtree node key: `level` 0 is one section (1x1), level L covers
/// `(1<<L)^2` sections with origin `x/z << L`. Parents are coord-halved
/// (`div_euclid(2)`), so the tree is a forest of paths up to level 31.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SummaryKey {
    level: u32,
    x: i32,
    z: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SummaryNode {
    resident: u32,
}

/// Cells per axis in one [`CellManagerNode`]: 16³ slots covering a
/// 1024³-voxel region. Wide branching keeps the directory shallow
/// (root hash → node → slot) and iteration cache-friendly; a node is
/// allocated only when its region holds resident or tiled cells.
pub(crate) const NODE_AXIS_CELLS: i32 = 16;
const NODE_SLOTS: usize = 4096;
const NODE_MASK_WORDS: usize = NODE_SLOTS / 64;

/// Node coordinate for a cell coordinate (floor division per axis).
pub(crate) fn node_coord_of(cell: IVec3) -> IVec3 {
    IVec3::new(
        cell.x.div_euclid(NODE_AXIS_CELLS),
        cell.y.div_euclid(NODE_AXIS_CELLS),
        cell.z.div_euclid(NODE_AXIS_CELLS),
    )
}

/// Slot index of a cell within its node (x fastest).
fn slot_index_of(cell: IVec3) -> usize {
    let x = cell.x.rem_euclid(NODE_AXIS_CELLS) as usize;
    let y = cell.y.rem_euclid(NODE_AXIS_CELLS) as usize;
    let z = cell.z.rem_euclid(NODE_AXIS_CELLS) as usize;
    x + y * NODE_AXIS_CELLS as usize + z * (NODE_AXIS_CELLS as usize * NODE_AXIS_CELLS as usize)
}

/// Cell coordinate for a (node coordinate, slot index) pair.
fn cell_of_slot(coord: IVec3, index: usize) -> IVec3 {
    let axis = NODE_AXIS_CELLS as usize;
    coord * NODE_AXIS_CELLS
        + IVec3::new(
            (index % axis) as i32,
            ((index / axis) % axis) as i32,
            (index / (axis * axis)) as i32,
        )
}

/// One directory slot: empty, a uniform tile, or a resident/evicting cell
/// slot (the `Arc` is the same slot `CellHandle` clones).
enum DirectorySlot {
    Empty,
    Uniform(CellTile),
    Resident(Arc<Mutex<CellSlot>>),
}

impl DirectorySlot {
    fn kind(&self) -> u8 {
        match self {
            DirectorySlot::Empty => 0,
            DirectorySlot::Uniform(_) => 1,
            DirectorySlot::Resident(_) => 2,
        }
    }
}

impl Default for DirectorySlot {
    fn default() -> Self {
        DirectorySlot::Empty
    }
}

/// One 16³ directory node. `occupied` has one bit per non-empty slot for
/// skip-empty iteration; counts feed region pruning summaries.
struct CellManagerNode {
    slots: Box<[DirectorySlot; NODE_SLOTS]>,
    occupied: [u64; NODE_MASK_WORDS],
    resident_count: u32,
    uniform_count: u32,
}

impl CellManagerNode {
    fn new() -> Self {
        Self {
            slots: Box::new(std::array::from_fn(|_| DirectorySlot::Empty)),
            occupied: [0; NODE_MASK_WORDS],
            resident_count: 0,
            uniform_count: 0,
        }
    }

    fn uniform_filled(tile: CellTile) -> Self {
        let mut node = Self::new();
        for slot in node.slots.iter_mut() {
            *slot = DirectorySlot::Uniform(tile);
        }
        node.occupied = [u64::MAX; NODE_MASK_WORDS];
        node.uniform_count = NODE_SLOTS as u32;
        node
    }

    fn set(&mut self, index: usize, slot: DirectorySlot) {
        let old_kind = self.slots[index].kind();
        let new_kind = slot.kind();
        if old_kind == new_kind {
            self.slots[index] = slot;
            return;
        }
        match old_kind {
            1 => self.uniform_count -= 1,
            2 => self.resident_count -= 1,
            _ => {}
        }
        match new_kind {
            1 => self.uniform_count += 1,
            2 => self.resident_count += 1,
            _ => {}
        }
        let word = index / 64;
        if new_kind == 0 {
            self.occupied[word] &= !(1u64 << (index % 64));
        } else {
            self.occupied[word] |= 1u64 << (index % 64);
        }
        self.slots[index] = slot;
    }

    fn is_empty(&self) -> bool {
        self.resident_count == 0 && self.uniform_count == 0
    }

    /// Indices of non-empty slots, ascending.
    fn occupied_indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.occupied.iter().enumerate().flat_map(|(word, &bits)| {
            let mut rest = bits;
            std::iter::from_fn(move || {
                if rest == 0 {
                    return None;
                }
                let bit = rest.trailing_zeros() as usize;
                rest &= rest - 1;
                Some(word * 64 + bit)
            })
        })
    }
}

/// Root directory entry: a whole 16³ node region held as one uniform tile
/// (no node allocated), or a materialized node.
enum RootEntry {
    Uniform(CellTile),
    Node(Box<CellManagerNode>),
}

/// Owns CPU cell state, generation tickets, and logical residency.
///
/// Cell slots live in the CellManagerNode directory (`directory`): a hash
/// map from node coordinates to either a uniform root tile or a boxed
/// 16³ node whose slots hold resident cell slots or per-cell tiles.
/// Lookup is one hash (node coord) + one array index.
#[derive(Default)]
pub(crate) struct CellStore {
    directory: HashMap<IVec3, RootEntry>,
    residency: ResidencyManager,

    generation_epochs: HashMap<IVec3, u64>,
    next_generation_epoch: u64,
    next_cell_generation: u64,

    pending_evictions: HashMap<CellKey, u8>,
    dirty: Arc<AtomicBool>,

    look_at: Option<Vec3>,

    /// Section summary tree over resident cells (for pruned edit-region
    /// queries). Nodes exist along every inserted cell's ancestor path, so
    /// an absent node proves its subtree has never held a cell.
    summaries: HashMap<SummaryKey, SummaryNode>,
    /// Cells by section (x/z), maintained on insert/evict.
    section_cells: HashMap<IVec2, Vec<IVec3>>,
}

impl CellStore {
    /// Directory slot arc for a cell, if its slot holds a resident or
    /// evicting cell (tiles and empty slots have none).
    fn slot_arc(&self, id: IVec3) -> Option<Arc<Mutex<CellSlot>>> {
        match self.directory.get(&node_coord_of(id)) {
            Some(RootEntry::Node(node)) => match &node.slots[slot_index_of(id)] {
                DirectorySlot::Resident(slot) => Some(slot.clone()),
                _ => None,
            },
            _ => None,
        }
    }

    /// The tile covering a cell, if its slot (or its whole node region) is
    /// a uniform tile.
    pub(crate) fn tile_at(&self, id: IVec3) -> Option<CellTile> {
        match self.directory.get(&node_coord_of(id)) {
            Some(RootEntry::Uniform(tile)) => Some(*tile),
            Some(RootEntry::Node(node)) => match &node.slots[slot_index_of(id)] {
                DirectorySlot::Uniform(tile) => Some(*tile),
                _ => None,
            },
            None => None,
        }
    }

    /// Writes a directory slot, materializing the node if needed. A
    /// root-uniform region converts to a node filled with that tile first,
    /// so sibling slots keep their uniform coverage.
    fn set_directory_slot(&mut self, id: IVec3, slot: DirectorySlot) {
        let coord = node_coord_of(id);
        let index = slot_index_of(id);
        match self.directory.entry(coord) {
            std::collections::hash_map::Entry::Occupied(mut entry) => {
                if let RootEntry::Uniform(tile) = entry.get() {
                    let tile = *tile;
                    entry.insert(RootEntry::Node(Box::new(CellManagerNode::uniform_filled(
                        tile,
                    ))));
                }
                if let RootEntry::Node(node) = entry.get_mut() {
                    node.set(index, slot);
                }
            }
            std::collections::hash_map::Entry::Vacant(entry) => {
                let mut node = CellManagerNode::new();
                node.set(index, slot);
                entry.insert(RootEntry::Node(Box::new(node)));
            }
        }
    }

    /// Clears a directory slot, dropping the node when it becomes empty.
    fn remove_directory_slot(&mut self, id: IVec3) {
        let coord = node_coord_of(id);
        let index = slot_index_of(id);
        let now_empty = match self.directory.get_mut(&coord) {
            Some(RootEntry::Node(node)) => {
                node.set(index, DirectorySlot::Empty);
                node.is_empty()
            }
            _ => false,
        };
        if now_empty {
            self.directory.remove(&coord);
        }
    }

    /// Sets a cell's slot to a uniform tile (no residency change; callers
    /// evict any resident cell first).
    pub(crate) fn set_tile(&mut self, id: IVec3, tile: CellTile) {
        self.set_directory_slot(id, DirectorySlot::Uniform(tile));
    }

    /// Holds a whole node region as one root uniform tile, discarding any
    /// node (callers evict resident cells first).
    pub(crate) fn set_root_uniform(&mut self, coord: IVec3, tile: CellTile) {
        self.directory.insert(coord, RootEntry::Uniform(tile));
    }

    /// Cell ids whose directory slot holds a resident or evicting cell in
    /// the given node (used by tile fills to evict before tiling).
    pub(crate) fn resident_ids_in_node(&self, coord: IVec3) -> Vec<IVec3> {
        match self.directory.get(&coord) {
            Some(RootEntry::Node(node)) => node
                .occupied_indices()
                .filter(|&index| matches!(node.slots[index], DirectorySlot::Resident(_)))
                .map(|index| cell_of_slot(coord, index))
                .collect(),
            _ => Vec::new(),
        }
    }

    pub(crate) fn get_slot(&self, id: IVec3) -> Option<Arc<Mutex<CellSlot>>> {
        self.slot_arc(id)
    }

    pub(crate) fn contains(&self, id: IVec3) -> bool {
        self.slot_arc(id).is_some()
    }

    pub(crate) fn cell_key(&self, id: IVec3) -> Option<CellKey> {
        let slot = self.slot_arc(id)?;
        let state = slot.lock().ok()?;
        state.get_resident().then(|| state.key())
    }

    pub(crate) fn cell_handle(&self, id: IVec3) -> Option<CellHandle> {
        let slot = self.slot_arc(id)?;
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

        self.set_directory_slot(
            id,
            DirectorySlot::Resident(Arc::new(Mutex::new(CellSlot::new(key, true, cell)))),
        );
        self.dirty.store(true, Ordering::Release);
        let section = section_of_cell(id);
        let in_section = self.section_cells.entry(section).or_default();
        if !in_section.contains(&id) {
            in_section.push(id);
        }
        self.refresh_section_summary(section);
        key
    }

    /// Every directory slot holding a cell slot (resident or evicting),
    /// in directory order (node hash order, then slot order).
    fn resident_slots(&self) -> Vec<(IVec3, Arc<Mutex<CellSlot>>)> {
        let mut slots = Vec::new();
        for (coord, entry) in &self.directory {
            if let RootEntry::Node(node) = entry {
                for index in node.occupied_indices() {
                    if let DirectorySlot::Resident(slot) = &node.slots[index] {
                        slots.push((cell_of_slot(*coord, index), slot.clone()));
                    }
                }
            }
        }
        slots
    }

    pub(crate) fn resident_cell_ids(&self) -> Result<Vec<IVec3>, crate::BrickHubError> {
        let mut ids = Vec::new();
        for (id, slot) in self.resident_slots() {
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
            let slot = self.slot_arc(id).expect("resident cell remains in store");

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
            let Some(slot) = self.slot_arc(key.id) else {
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

    pub(crate) fn classify_ring(&self, id: IVec3, view: IVec3) -> Option<u8> {
        classify_ring(id, view, self.look_at)
    }

    pub(crate) fn classify_section(&self, section: IVec2, view: IVec2) -> Option<u8> {
        classify_section(section, view, self.look_at)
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

    pub(crate) fn is_resident_key(&self, key: CellKey) -> bool {
        self.slot_arc(key.id).is_some_and(|slot| {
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
        if self.slot_arc(id).is_some() {
            return None;
        }
        self.issue_generation_token(id)
    }

    /// Issues a fresh generation epoch for `id`, superseding any pending
    /// generation for the cell. Callers gate admission themselves.
    fn issue_generation_token(&mut self, id: IVec3) -> Option<GenerationToken> {
        self.next_generation_epoch = self
            .next_generation_epoch
            .checked_add(1)
            .expect("generation epoch exhausted");

        let token = GenerationToken::new(id, self.next_generation_epoch);
        self.generation_epochs.insert(id, token.epoch());
        Some(token)
    }

    /// Starts a regeneration job for an already-resident cell (e.g. a
    /// coarse-LOD generation that must be redone at full resolution). The
    /// cell stays resident and readable while the job runs; commit via
    /// `replace_cell`. Returns `None` when the cell is not resident.
    pub(crate) fn begin_regeneration(&mut self, id: IVec3) -> Option<GenerationToken> {
        let slot = self.slot_arc(id)?;
        if !slot.lock().ok()?.get_resident() {
            return None;
        }
        self.issue_generation_token(id)
    }

    /// Replaces a resident cell's contents in place (same slot and cell
    /// key), for regeneration commits. Returns `false` when the cell is
    /// not resident.
    pub(crate) fn replace_cell(&mut self, id: IVec3, cell: BrickHubCell) -> bool {
        let Some(slot) = self.slot_arc(id) else {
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
            .slot_arc(key.id)
            .is_some_and(|slot| slot.lock().is_ok_and(|slot| slot.key() == key))
        {
            self.remove_directory_slot(key.id);
        }

        self.pending_evictions.remove(&key);
        let section = section_of_cell(key.id);
        if let Some(cells) = self.section_cells.get_mut(&section) {
            cells.retain(|&id| id != key.id);
            if cells.is_empty() {
                self.section_cells.remove(&section);
            }
        }
        self.refresh_section_summary(section);
    }

    fn section_resident_count(&self, section: IVec2) -> u32 {
        self.section_cells
            .get(&section)
            .map(|cells| {
                cells
                    .iter()
                    .filter(|&&id| {
                        self.slot_arc(id)
                            .is_some_and(|slot| slot.lock().is_ok_and(|s| s.get_resident()))
                    })
                    .count() as u32
            })
            .unwrap_or(0)
    }

    /// Recomputes one section's summary leaf and its ancestors. Stops early
    /// when an aggregate stops changing (ancestors above are then current).
    fn refresh_section_summary(&mut self, section: IVec2) {
        let mut key = SummaryKey {
            level: 0,
            x: section.x,
            z: section.y,
        };
        loop {
            let resident = if key.level == 0 {
                self.section_resident_count(section)
            } else {
                let mut sum = 0u32;
                for dz in 0..2 {
                    for dx in 0..2 {
                        sum += self
                            .summaries
                            .get(&SummaryKey {
                                level: key.level - 1,
                                x: key.x * 2 + dx,
                                z: key.z * 2 + dz,
                            })
                            .map(|n| n.resident)
                            .unwrap_or(0);
                    }
                }
                sum
            };
            let changed = self
                .summaries
                .get(&key)
                .map_or(true, |n| n.resident != resident);
            self.summaries.insert(key, SummaryNode { resident });
            if !changed || key.level >= 31 {
                break;
            }
            key = SummaryKey {
                level: key.level + 1,
                x: key.x.div_euclid(2),
                z: key.z.div_euclid(2),
            };
        }
    }

    /// Resident candidate cells intersecting a world-space region, plus the
    /// missing volume (covered cells that are not resident) aggregated into
    /// regions, without enumerating the region's cell volume. Sections are
    /// visited through the summary tree: proven-empty subtrees aggregate
    /// into one missing region, resident leaves contribute their live
    /// resident cells whose y layer intersects the region. Candidates are
    /// a superset of touched cells (per-cell overlap checks in the edit
    /// remain authoritative); missing regions/count exactly cover the
    /// region's non-resident cells.
    pub(crate) fn resident_cells_in_region(
        &self,
        min: Vec3,
        max: Vec3,
    ) -> (Vec<IVec3>, Vec<crate::edit::MissingRegion>, u64) {
        use crate::edit::MissingRegion;

        let mut candidates: Vec<IVec3> = Vec::new();
        let mut regions: Vec<MissingRegion> = Vec::new();
        let mut missing_count: u64 = 0;

        let sx0 = (min.x / 64.0).floor() as i64;
        let sx1 = (max.x / 64.0).floor() as i64;
        let sz0 = (min.z / 64.0).floor() as i64;
        let sz1 = (max.z / 64.0).floor() as i64;
        let yc0 = (min.y / 64.0).floor() as i32;
        let yc1 = (max.y / 64.0).floor() as i32;
        if sx0 > sx1 || sz0 > sz1 || yc0 > yc1 {
            return (candidates, regions, 0);
        }

        // Roots at level 31 (the always-maintained tree top), intersected
        // with the region section range.
        let span = 1i64 << 31;
        let (rx0, rx1) = (sx0.div_euclid(span), sx1.div_euclid(span));
        let (rz0, rz1) = (sz0.div_euclid(span), sz1.div_euclid(span));
        let mut stack: Vec<SummaryKey> = Vec::new();
        for rz in (rz0..=rz1).rev() {
            for rx in (rx0..=rx1).rev() {
                stack.push(SummaryKey {
                    level: 31,
                    x: rx as i32,
                    z: rz as i32,
                });
            }
        }

        while let Some(key) = stack.pop() {
            let bx0 = (key.x as i64) << key.level;
            let bz0 = (key.z as i64) << key.level;
            let bx1 = bx0 + (1i64 << key.level); // exclusive
            let bz1 = bz0 + (1i64 << key.level);
            if bx1 <= sx0 || bx0 > sx1 || bz1 <= sz0 || bz0 > sz1 {
                continue;
            }

            let resident = self.summaries.get(&key).map(|n| n.resident).unwrap_or(0);
            if resident == 0 {
                // Absent or proven-empty subtree: aggregate the intersection.
                let region = MissingRegion {
                    section_min: IVec2::new(bx0.max(sx0) as i32, bz0.max(sz0) as i32),
                    section_max: IVec2::new(
                        (bx1 - 1).min(sx1) as i32,
                        (bz1 - 1).min(sz1) as i32,
                    ),
                    y_cell_min: yc0,
                    y_cell_max: yc1,
                };
                missing_count += region.cell_count();
                regions.push(region);
                continue;
            }

            if key.level == 0 {
                let section = IVec2::new(key.x, key.z);
                let mut present_layers: Vec<i32> = Vec::new();
                if let Some(cells) = self.section_cells.get(&section) {
                    for &cid in cells {
                        let resident = self
                            .slot_arc(cid)
                            .is_some_and(|slot| slot.lock().is_ok_and(|s| s.get_resident()));
                        if resident {
                            present_layers.push(cid.y);
                            if cid.y >= yc0 && cid.y <= yc1 {
                                candidates.push(cid);
                            }
                        }
                    }
                }
                present_layers.sort_unstable();
                present_layers.dedup();
                let mut next_missing = yc0;
                for &layer in &present_layers {
                    if layer < yc0 || layer > yc1 {
                        continue;
                    }
                    if layer > next_missing {
                        let region = MissingRegion {
                            section_min: section,
                            section_max: section,
                            y_cell_min: next_missing,
                            y_cell_max: layer - 1,
                        };
                        missing_count += region.cell_count();
                        regions.push(region);
                    }
                    next_missing = layer + 1;
                }
                if next_missing <= yc1 {
                    let region = MissingRegion {
                        section_min: section,
                        section_max: section,
                        y_cell_min: next_missing,
                        y_cell_max: yc1,
                    };
                    missing_count += region.cell_count();
                    regions.push(region);
                }
                continue;
            }

            // Descend, pushing in reverse so pop order is ascending (dx, dz).
            for dz in [1, 0] {
                for dx in [1, 0] {
                    stack.push(SummaryKey {
                        level: key.level - 1,
                        x: key.x * 2 + dx,
                        z: key.z * 2 + dz,
                    });
                }
            }
        }

        (candidates, regions, missing_count)
    }

    pub(crate) fn begin_evict(
        &mut self,
        id: IVec3,
        ring: u8,
    ) -> Result<CellKey, crate::BrickHubError> {
        self.generation_epochs.remove(&id);
        let Some(slot) = self.slot_arc(id) else {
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

    pub(crate) fn snapshot_uploads(&self) -> Result<Vec<CellUploadSnapshot>, crate::BrickHubError> {
        if !self.dirty.load(Ordering::Acquire) {
            return Ok(Vec::new());
        }

        let mut snapshots = Vec::new();
        for (id, slot) in self.resident_slots() {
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
            let Some(slot) = self.slot_arc(snapshot.id) else {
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
