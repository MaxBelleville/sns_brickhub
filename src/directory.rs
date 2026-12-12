//! The hub-wide cell directory: a hash map from node coordinates to
//! either a uniform root tile or a boxed 16³ `CellManagerNode` whose
//! slots hold resident cell slots or per-cell tiles. This is the
//! large-scale navigation structure above individual cells (contrast
//! `cell::store::CellStore`, which composes this directory with the
//! generation ledger, summary tree, and upload snapshotting).
//!
//! Lookup is one hash (node coord) + one array index. Every membership
//! mutation funnels through `set_slot` / `remove_slot` /
//! `set_root_uniform`, which bump the residency generation; tile-content
//! changes additionally bump the tile generation.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use bevy_math::{IVec2, IVec3, UVec3};
use sns_helper::prelude::{div_floor_vec3, index_to_voxel, mod_floor_vec3, voxel_to_index};

use crate::cell::CellSlot;
use crate::cell::CellTile;
use crate::consts::{NODE_AXIS_CELLS, NODE_MASK_WORDS, NODE_SLOTS};

/// Slot index of a cell within its node (x fastest). Shared with the GPU
/// cell-directory layout (`gpu::grid`), whose level-2 arrays mirror these
/// node slots.
pub(crate) fn slot_index_of(cell: IVec3) -> usize {
    voxel_to_index(
        mod_floor_vec3(cell, NODE_AXIS_CELLS).as_uvec3(),
        UVec3::splat(NODE_AXIS_CELLS as u32),
    ) as usize
}

/// Cell coordinate for a (node coordinate, slot index) pair.
fn cell_of_slot(coord: IVec3, index: usize) -> IVec3 {
    coord * NODE_AXIS_CELLS
        + index_to_voxel(index as u32, UVec3::splat(NODE_AXIS_CELLS as u32)).as_ivec3()
}

/// One directory slot: empty, a uniform tile, or a resident/evicting cell
/// slot (the `Arc` is the same slot `CellHandle` clones).
pub(crate) enum DirectorySlot {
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

    /// The single tile covering every slot, when the node is fully and
    /// uniformly tiled (no resident or empty slots, all tiles equal) —
    /// the condition for collapsing the node into a root uniform entry.
    fn uniform_tile(&self) -> Option<CellTile> {
        if self.resident_count != 0 || self.uniform_count != NODE_SLOTS as u32 {
            return None;
        }
        let DirectorySlot::Uniform(first) = &self.slots[0] else {
            return None;
        };
        let first = *first;
        self.slots
            .iter()
            .all(|slot| matches!(slot, DirectorySlot::Uniform(tile) if *tile == first))
            .then_some(first)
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

/// The cell directory: node map plus the tile/residency generation
/// counters and the cached tile enumeration consumers key on.
#[derive(Default)]
pub(crate) struct CellDirectory {
    nodes: HashMap<IVec3, RootEntry>,
    /// Monotonic counter bumped on every tile-content change (tile
    /// writes, root-uniform fills, tile supersede on insert, tile slot
    /// removal). Representation-only changes (node auto-collapse/split
    /// with identical per-cell tiles) do not bump. Consumers that cache
    /// tile-derived state key validity on this counter.
    tile_generation: u64,
    /// Monotonic counter bumped on every directory-membership change
    /// (resident insert, eviction removal, tile write/clear, root fill).
    /// Consumers key residency-snapshot validity on this value.
    residency_generation: u64,
    /// Cached tile enumeration keyed by `tile_generation` (rebuilt only
    /// when it bumps; the walk itself is in `tile_cells`).
    tile_cache: Mutex<Option<(u64, Arc<Vec<(IVec3, CellTile)>>)>>,
}

impl CellDirectory {
    /// Directory slot arc for a cell, if its slot holds a resident or
    /// evicting cell (tiles and empty slots have none).
    pub(crate) fn slot_arc(&self, id: IVec3) -> Option<Arc<Mutex<CellSlot>>> {
        match self.nodes.get(&div_floor_vec3(id, NODE_AXIS_CELLS)) {
            Some(RootEntry::Node(node)) => match &node.slots[slot_index_of(id)] {
                DirectorySlot::Resident(slot) => Some(slot.clone()),
                _ => None,
            },
            _ => None,
        }
    }

    /// The tile covering a cell, if its slot (or its whole node region) is
    /// a uniform tile.
    /// Every tile-covered cell in the directory, in directory order.
    /// Walks occupied slot bitmasks only (empty slots are skipped in
    /// bulk), so this is proportional to tiled/resident content rather
    /// than to bounding volume — the renderer uses it to build GPU
    /// directory states without probing every cell in the node bbox.
    pub(crate) fn tile_cells(&self) -> Vec<(IVec3, CellTile)> {
        let mut out = Vec::new();
        for (coord, entry) in &self.nodes {
            match entry {
                RootEntry::Uniform(tile) => {
                    for slot in 0..NODE_SLOTS {
                        out.push((cell_of_slot(*coord, slot), *tile));
                    }
                }
                RootEntry::Node(node) => {
                    for index in node.occupied_indices() {
                        if let DirectorySlot::Uniform(tile) = &node.slots[index] {
                            out.push((cell_of_slot(*coord, index), *tile));
                        }
                    }
                }
            }
        }
        out
    }

    /// True when any directory node holds a resident cell. Cheap
    /// emptiness probe that avoids listing/locking every resident cell.
    pub(crate) fn has_any_resident(&self) -> bool {
        self.nodes
            .values()
            .any(|entry| matches!(entry, RootEntry::Node(node) if node.resident_count > 0))
    }

    pub(crate) fn tile_at(&self, id: IVec3) -> Option<CellTile> {
        match self.nodes.get(&div_floor_vec3(id, NODE_AXIS_CELLS)) {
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
    pub(crate) fn set_slot(&mut self, id: IVec3, slot: DirectorySlot) {
        self.residency_generation = self.residency_generation.wrapping_add(1);
        let coord = div_floor_vec3(id, NODE_AXIS_CELLS);
        let index = slot_index_of(id);
        match self.nodes.entry(coord) {
            std::collections::hash_map::Entry::Occupied(mut entry) => {
                if let RootEntry::Uniform(tile) = entry.get() {
                    let tile = *tile;
                    entry.insert(RootEntry::Node(Box::new(CellManagerNode::uniform_filled(
                        tile,
                    ))));
                }
                let collapsed = if let RootEntry::Node(node) = entry.get_mut() {
                    node.set(index, slot);
                    node.uniform_tile()
                } else {
                    None
                };
                // A node that just became fully uniform collapses back
                // into a single root entry (the inverse of the split
                // above), freeing the 16³ slot array.
                if let Some(tile) = collapsed {
                    entry.insert(RootEntry::Uniform(tile));
                }
            }
            std::collections::hash_map::Entry::Vacant(entry) => {
                let mut node = CellManagerNode::new();
                node.set(index, slot);
                entry.insert(RootEntry::Node(Box::new(node)));
            }
        }
    }

    pub(crate) fn tile_generation(&self) -> u64 {
        self.tile_generation
    }

    pub(crate) fn bump_tile_generation(&mut self) {
        self.tile_generation = self.tile_generation.wrapping_add(1);
    }

    /// Clears a directory slot, dropping the node when it becomes empty.
    pub(crate) fn remove_slot(&mut self, id: IVec3) {
        self.residency_generation = self.residency_generation.wrapping_add(1);
        if self.tile_at(id).is_some() {
            self.bump_tile_generation();
        }
        let coord = div_floor_vec3(id, NODE_AXIS_CELLS);
        let index = slot_index_of(id);
        let now_empty = match self.nodes.get_mut(&coord) {
            Some(RootEntry::Node(node)) => {
                node.set(index, DirectorySlot::Empty);
                node.is_empty()
            }
            _ => false,
        };
        if now_empty {
            self.nodes.remove(&coord);
        }
    }

    /// Sets a cell's slot to a uniform tile (no residency change; callers
    /// evict any resident cell first).
    pub(crate) fn set_tile(&mut self, id: IVec3, tile: CellTile) {
        self.set_slot(id, DirectorySlot::Uniform(tile));
        self.bump_tile_generation();
    }

    /// Holds a whole node region as one root uniform tile, discarding any
    /// node (callers evict resident cells first).
    pub(crate) fn set_root_uniform(&mut self, coord: IVec3, tile: CellTile) {
        self.nodes.insert(coord, RootEntry::Uniform(tile));
        self.residency_generation = self.residency_generation.wrapping_add(1);
        self.bump_tile_generation();
    }

    pub(crate) fn residency_generation(&self) -> u64 {
        self.residency_generation
    }

    /// Tile enumeration shared across snapshot calls until the tile
    /// generation moves.
    pub(crate) fn cached_tile_cells(&self) -> Arc<Vec<(IVec3, CellTile)>> {
        let mut cache = self.tile_cache.lock().expect("tile cache poisoned");
        if let Some((generation, tiles)) = cache.as_ref() {
            if *generation == self.tile_generation {
                return Arc::clone(tiles);
            }
        }
        let tiles = Arc::new(self.tile_cells());
        *cache = Some((self.tile_generation, Arc::clone(&tiles)));
        tiles
    }

    /// Clears every uniform tile slot in one x/z section column (any y),
    /// splitting root-uniform nodes as needed. Resident cells are never
    /// touched (their slots are `Resident`, not `Uniform`). Returns the
    /// number of tile cells cleared; bumps the tile generation once when
    /// anything was cleared.
    pub(crate) fn clear_tiles_for_section(&mut self, section: IVec2) -> usize {
        let targets: Vec<IVec3> = self
            .tile_cells()
            .into_iter()
            .map(|(id, _)| id)
            .filter(|id| id.x == section.x && id.z == section.y)
            .collect();
        let cleared = targets.len();
        for id in targets {
            self.set_slot(id, DirectorySlot::Empty);
        }
        if cleared > 0 {
            self.bump_tile_generation();
        }
        cleared
    }

    /// Cell ids whose directory slot holds a resident or evicting cell in
    /// the given node (used by tile fills to evict before tiling).
    pub(crate) fn resident_ids_in_node(&self, coord: IVec3) -> Vec<IVec3> {
        match self.nodes.get(&coord) {
            Some(RootEntry::Node(node)) => node
                .occupied_indices()
                .filter(|&index| matches!(node.slots[index], DirectorySlot::Resident(_)))
                .map(|index| cell_of_slot(coord, index))
                .collect(),
            _ => Vec::new(),
        }
    }

    /// Directory holds a resident-or-evicting slot for `id`, checked
    /// without cloning the slot arc or locking the cell — the cheap
    /// residency probe `gpu_cell_allocations` intersects the GPU
    /// allocator's map with. Evicting slots still probe true here;
    /// callers exclude them via `pending_eviction_keys`.
    pub(crate) fn has_resident_slot(&self, id: IVec3) -> bool {
        match self.nodes.get(&div_floor_vec3(id, NODE_AXIS_CELLS)) {
            Some(RootEntry::Node(node)) => {
                matches!(node.slots[slot_index_of(id)], DirectorySlot::Resident(_))
            }
            _ => false,
        }
    }

    /// Every directory slot holding a cell slot (resident or evicting),
    /// in directory order (node hash order, then slot order).
    pub(crate) fn resident_slots(&self) -> Vec<(IVec3, Arc<Mutex<CellSlot>>)> {
        let mut slots = Vec::new();
        for (coord, entry) in &self.nodes {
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
}
