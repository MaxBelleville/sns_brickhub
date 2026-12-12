//! Two-level GPU cell directory.
//!
//! Replaces the former dense 3D cell grid (one entry per cell over the
//! resident bounding box, capped by bounding volume):
//!
//! - **Level 1**: a dense grid over *node* coordinates (cell ÷ 16 per
//!   axis — the same nodes as the CPU `CellManagerNode` directory).
//!   Entry 0 = no node; otherwise `node_array_index + 1`, ranking the
//!   present nodes in raster order.
//! - **Level 2**: one dense 4096-entry slot array per present node, in
//!   the same x-fastest slot order as `cpu::slot_index_of`. A slot entry
//!   packs a [`CellState`] in the top nibble and, for resident cells,
//!   the stable descriptor ordinal + 1 in the low bits (0 = none).
//! - **Descriptors**: the usual 10-word records at word
//!   `CELL_OFFSET_WORD`, indexed by the stable ordinal (holes left by
//!   freed ordinals are zero words).
//!
//! Shader lookup is pure arithmetic (two array reads), mirroring the CPU
//! directory. The level-1 volume is the cell volume / 4096, and level-2
//! storage is paid only for nodes that hold addressed cells.

use super::allocators::CellAllocation;
use crate::{
    cell::slot_index_of,
    consts::NODE_AXIS_CELLS,
    consts::*,
    error::{CellGridError, word_value},
};
use bevy_math::{IVec3, UVec3};
use sns_helper::prelude::{checked_box_dim_ivec3, checked_grid_index, checked_local_ivec3};
use std::collections::{HashMap, HashSet};

/// Lifecycle state of a directory slot, packed into the top nibble of
/// the entry (`entry >> CELL_STATE_SHIFT`). Mirrored in
/// `brickhub_consts.wesl` (`CELL_STATE_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellState {
    /// Resident with a descriptor (the default for allocated cells).
    Resident = 1,
    /// Resident with a descriptor, generated at coarse resolution and
    /// pending in-place full-resolution regeneration.
    Coarse = 2,
    /// Generation submitted, not yet admitted (no descriptor).
    InProduction = 3,
    /// Known-uniform solid column cell held as a tile (no descriptor).
    SolidTile = 4,
    /// Known-empty column cell held as a tile (no descriptor).
    AirTile = 5,
}

impl CellState {
    pub fn bits(self) -> u32 {
        self as u32
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CellGridBounds {
    /// Level-1 origin in node coordinates.
    origin: IVec3,
    /// Level-1 dimensions in nodes.
    dimensions: UVec3,
    grid_entries: u32,
}

type AllocationEntry = (IVec3, CellAllocation, u32);

impl CellGridBounds {
    pub fn new(
        allocations: &[AllocationEntry],
        states: &HashMap<IVec3, CellState>,
    ) -> Result<Self, CellGridError> {
        debug_assert_eq!(
            CELL_NODE_SLOTS,
            (NODE_AXIS_CELLS as usize).pow(3),
            "level-2 slot count must mirror CellManagerNode"
        );
        let mut node_min: Option<IVec3> = None;
        let mut node_max: Option<IVec3> = None;
        let mut consider = |cell: IVec3| {
            let node = sns_helper::prelude::div_floor_vec3(cell, NODE_AXIS_CELLS);
            node_min = Some(node_min.map_or(node, |m| m.min(node)));
            node_max = Some(node_max.map_or(node, |m| m.max(node)));
        };
        for (id, _, _) in allocations {
            consider(*id);
        }
        for id in states.keys() {
            consider(*id);
        }
        let Some((origin, max)) = node_min.zip(node_max) else {
            return Ok(Self {
                origin: IVec3::ZERO,
                dimensions: UVec3::ONE,
                grid_entries: 1,
            });
        };
        let dimensions = cell_span(origin, max)?;
        let grid_entries = grid_entry_count(dimensions)?;
        Ok(Self {
            origin,
            dimensions,
            grid_entries,
        })
    }

    pub fn origin(&self) -> IVec3 {
        self.origin
    }

    pub fn dimensions(&self) -> UVec3 {
        self.dimensions
    }

    pub fn grid_entries(&self) -> u32 {
        self.grid_entries
    }

    /// Level-1 index of a node coordinate.
    pub fn grid_index(&self, node: IVec3) -> Result<u32, CellGridError> {
        let index = checked_grid_index(
            checked_local_ivec3(self.origin, node).ok_or(CellGridError::CellOutOfGrid)?,
            self.dimensions,
        )
        .ok_or(CellGridError::CellOutOfGrid)?;
        (index < self.grid_entries)
            .then_some(index)
            .ok_or(CellGridError::CellOutOfGrid)
    }
}

fn cell_span(origin: IVec3, max: IVec3) -> Result<UVec3, CellGridError> {
    checked_box_dim_ivec3(origin, max).ok_or(CellGridError::InvalidBounds)
}

fn grid_entry_count(dimensions: UVec3) -> Result<u32, CellGridError> {
    dimensions
        .x
        .checked_mul(dimensions.y)
        .and_then(|count| count.checked_mul(dimensions.z))
        .filter(|&count| count <= CELL_GRID_MAX_ENTRIES as u32)
        .ok_or(CellGridError::GridTooLarge)
}

pub struct CellGridTable {
    bounds: CellGridBounds,
    /// Level-1 entries: 0 = absent node, else node array index + 1.
    grid: Vec<u32>,
    /// Level-2 slot arrays, one per present node in raster order.
    nodes: Vec<Box<[u32; CELL_NODE_SLOTS]>>,
    /// Descriptors sorted by ordinal.
    descriptors: Vec<(u32, [u32; CELL_DESCRIPTOR_WORDS])>,
    descriptor_count: u32,
    resident_count: usize,
}

impl CellGridTable {
    /// Builds the directory from resident allocations (with their stable
    /// ordinals) and per-cell states. Allocated cells default to
    /// [`CellState::Resident`] when absent from `states`; state-only
    /// cells (in-production, tiles) get a slot entry with no descriptor.
    pub fn from_allocations(
        allocations: &[AllocationEntry],
        states: &HashMap<IVec3, CellState>,
    ) -> Result<Self, CellGridError> {
        for (_, allocation, _) in allocations {
            allocation.validate_words()?;
        }
        let bounds = CellGridBounds::new(allocations, states)?;

        // Present nodes, ranked in level-1 raster order.
        let mut present: HashSet<IVec3> = HashSet::new();
        for (id, _, _) in allocations {
            present.insert(sns_helper::prelude::div_floor_vec3(*id, NODE_AXIS_CELLS));
        }
        for id in states.keys() {
            present.insert(sns_helper::prelude::div_floor_vec3(*id, NODE_AXIS_CELLS));
        }
        let mut ordered_nodes: Vec<IVec3> = present.into_iter().collect();
        ordered_nodes.sort_by_key(|node| bounds.grid_index(*node).unwrap_or(u32::MAX));
        let node_rank: HashMap<IVec3, usize> = ordered_nodes
            .iter()
            .enumerate()
            .map(|(rank, node)| (*node, rank))
            .collect();

        let mut grid = vec![0u32; bounds.grid_entries() as usize];
        for (rank, node) in ordered_nodes.iter().enumerate() {
            grid[bounds.grid_index(*node)? as usize] = rank as u32 + 1;
        }
        let mut nodes: Vec<Box<[u32; CELL_NODE_SLOTS]>> = (0..ordered_nodes.len())
            .map(|_| Box::new([0; CELL_NODE_SLOTS]))
            .collect();

        let entry_for = |cell: IVec3, entry: u32, nodes: &mut [Box<[u32; CELL_NODE_SLOTS]>]| {
            let rank = node_rank[&sns_helper::prelude::div_floor_vec3(cell, NODE_AXIS_CELLS)];
            nodes[rank][slot_index_of(cell)] = entry;
        };

        let allocated_ids: HashSet<IVec3> = allocations.iter().map(|(id, _, _)| *id).collect();
        for (id, _, ordinal) in allocations {
            let state = states.get(id).copied().unwrap_or(CellState::Resident);
            let entry = (state.bits() << CELL_STATE_SHIFT) | (ordinal + 1);
            entry_for(*id, entry, &mut nodes);
        }
        for (id, state) in states {
            if !allocated_ids.contains(id) {
                entry_for(*id, state.bits() << CELL_STATE_SHIFT, &mut nodes);
            }
        }

        let mut descriptors: Vec<(u32, [u32; CELL_DESCRIPTOR_WORDS])> = allocations
            .iter()
            .map(|(id, allocation, ordinal)| (*ordinal, allocation.descriptor_words(*id)))
            .collect();
        descriptors.sort_by_key(|(ordinal, _)| *ordinal);
        debug_assert!(
            descriptors.windows(2).all(|w| w[0].0 < w[1].0),
            "descriptor ordinals must be unique"
        );
        let descriptor_count = descriptors
            .last()
            .map(|(ordinal, _)| ordinal + 1)
            .unwrap_or(0);

        Ok(Self {
            bounds,
            grid,
            nodes,
            descriptors,
            descriptor_count,
            resident_count: allocations.len(),
        })
    }

    pub fn bounds(&self) -> CellGridBounds {
        self.bounds
    }

    pub fn count(&self) -> usize {
        self.resident_count
    }

    pub fn to_words(&self) -> Result<Vec<u32>, CellGridError> {
        let level1_entries = self.bounds.grid_entries() as usize;
        let level2_offset = CELL_DENSITY_HEADER_WORD
            .checked_add(level1_entries)
            .ok_or(CellGridError::OffsetOverflow)?;
        let descriptor_offset = level2_offset
            .checked_add(
                self.nodes
                    .len()
                    .checked_mul(CELL_NODE_SLOTS)
                    .ok_or(CellGridError::OffsetOverflow)?,
            )
            .ok_or(CellGridError::OffsetOverflow)?;
        let total_words = descriptor_offset
            .checked_add(
                (self.descriptor_count as usize)
                    .checked_mul(CELL_DESCRIPTOR_WORDS)
                    .ok_or(CellGridError::DescriptorTableOverflow)?,
            )
            .ok_or(CellGridError::DescriptorTableOverflow)?;

        let mut words = vec![0u32; total_words];
        words[CELL_GRID_COUNT_WORD] = word_value(self.resident_count)?;
        for (offset, coord) in self.bounds.origin.to_array().into_iter().enumerate() {
            words[CELL_ORIGIN_WORD + offset] = coord as u32;
        }
        for (offset, dimension) in self.bounds.dimensions().to_array().into_iter().enumerate() {
            words[CELL_DIMENSIONS_WORD + offset] =
                word_value(dimension as usize).map_err(|_| CellGridError::InvalidBounds)?;
        }
        words[CELL_OFFSET_WORD] =
            u32::try_from(descriptor_offset).map_err(|_| CellGridError::OffsetOverflow)?;

        for (index, entry) in self.grid.iter().enumerate() {
            words[CELL_DENSITY_HEADER_WORD + index] = *entry;
        }
        for (rank, node) in self.nodes.iter().enumerate() {
            let base = level2_offset + rank * CELL_NODE_SLOTS;
            words[base..base + CELL_NODE_SLOTS].copy_from_slice(&node[..]);
        }
        for (ordinal, descriptor) in &self.descriptors {
            let base = descriptor_offset + *ordinal as usize * CELL_DESCRIPTOR_WORDS;
            words[base..base + CELL_DESCRIPTOR_WORDS].copy_from_slice(descriptor);
        }
        Ok(words)
    }

    pub fn to_le_bytes(&self) -> Result<Vec<u8>, CellGridError> {
        let words = self.to_words()?;
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for word in words {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        Ok(bytes)
    }
}

pub fn serialize_cell_allocations(
    allocations: &[AllocationEntry],
    states: &HashMap<IVec3, CellState>,
) -> Result<Vec<u8>, CellGridError> {
    CellGridTable::from_allocations(allocations, states).and_then(|table| table.to_le_bytes())
}

pub fn serialize_cell_allocation(
    id: IVec3,
    allocation: &CellAllocation,
) -> Result<Vec<u8>, CellGridError> {
    allocation.validate_words()?;
    let words = allocation.descriptor_words(id);
    Ok(words
        .into_iter()
        .flat_map(|word| word.to_le_bytes())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BrickHub;

    /// Mirrors the shader's two-level decode (`cell_directory_entry` in
    /// `share.wesl`): node = cell >> 4 per axis, level-1 entry, then the
    /// level-2 slot in the same x-fastest order as the CPU directory.
    fn decode_entry(words: &[u32], cell: IVec3) -> u32 {
        let origin = IVec3::new(
            words[CELL_ORIGIN_WORD] as i32,
            words[CELL_ORIGIN_WORD + 1] as i32,
            words[CELL_ORIGIN_WORD + 2] as i32,
        );
        let dims = IVec3::new(
            words[CELL_DIMENSIONS_WORD] as i32,
            words[CELL_DIMENSIONS_WORD + 1] as i32,
            words[CELL_DIMENSIONS_WORD + 2] as i32,
        );
        let node = IVec3::new(cell.x >> 4, cell.y >> 4, cell.z >> 4);
        if dims.min_element() <= 0 {
            return 0;
        }
        let Some(grid_index) = checked_local_ivec3(origin, node)
            .and_then(|local| checked_grid_index(local, dims.as_uvec3()))
        else {
            return 0;
        };
        let grid_index = grid_index as usize;
        let node_entry = words[CELL_DENSITY_HEADER_WORD + grid_index];
        if node_entry == 0 {
            return 0;
        }
        let entries = (i64::from(dims.x) * i64::from(dims.y) * i64::from(dims.z)) as usize;
        let base = CELL_DENSITY_HEADER_WORD + entries + (node_entry - 1) as usize * CELL_NODE_SLOTS;
        let slot = slot_index_of(cell);
        words[base + slot]
    }

    fn state_of(entry: u32) -> u32 {
        entry >> CELL_STATE_SHIFT
    }

    fn ordinal_of(entry: u32) -> u32 {
        entry & CELL_ENTRY_ORDINAL_MASK
    }

    #[test]
    fn directory_decodes_resident_coarse_in_production_and_tile_cells() {
        let mut hub = BrickHub::new();
        hub.set_external_residency(true);
        let resident_cell = IVec3::new(0, 0, 0);
        let coarse_cell = IVec3::new(20, 0, 0);
        let far_cell = IVec3::new(-20, -3, 7);
        for cell in [resident_cell, coarse_cell, far_cell] {
            assert!(hub.get_or_admit_cell(cell, cell, 0).is_some());
        }
        let allocations = hub.gpu_cell_allocations().unwrap();
        let ordinal_of_cell = |cell: IVec3| {
            allocations
                .iter()
                .find(|(id, _, _)| *id == cell)
                .map(|(_, _, ordinal)| *ordinal)
                .unwrap()
        };

        let in_production = IVec3::new(1, 0, 1);
        let solid_tile = IVec3::new(2, 0, 2);
        let mut states: HashMap<IVec3, CellState> = HashMap::new();
        states.insert(coarse_cell, CellState::Coarse);
        states.insert(in_production, CellState::InProduction);
        states.insert(solid_tile, CellState::SolidTile);

        let table = CellGridTable::from_allocations(&allocations, &states).unwrap();
        let words = table.to_words().unwrap();

        // Resident cell: state Resident with ordinal + 1.
        let entry = decode_entry(&words, resident_cell);
        assert_eq!(state_of(entry), CellState::Resident.bits());
        assert_eq!(ordinal_of(entry), ordinal_of_cell(resident_cell) + 1);

        // Coarse cell (different node): state Coarse, still has descriptor.
        let entry = decode_entry(&words, coarse_cell);
        assert_eq!(state_of(entry), CellState::Coarse.bits());
        assert_eq!(ordinal_of(entry), ordinal_of_cell(coarse_cell) + 1);

        // Negative-coordinate cell in another node resolves too.
        let entry = decode_entry(&words, far_cell);
        assert_eq!(state_of(entry), CellState::Resident.bits());
        assert_eq!(ordinal_of(entry), ordinal_of_cell(far_cell) + 1);

        // State-only cells: state bits, no ordinal.
        let entry = decode_entry(&words, in_production);
        assert_eq!(state_of(entry), CellState::InProduction.bits());
        assert_eq!(ordinal_of(entry), 0);
        let entry = decode_entry(&words, solid_tile);
        assert_eq!(state_of(entry), CellState::SolidTile.bits());
        assert_eq!(ordinal_of(entry), 0);

        // A cell in a present node with no entry, and a cell in an absent
        // node entirely, both decode as missing (0).
        assert_eq!(decode_entry(&words, IVec3::new(5, 0, 5)), 0);
        assert_eq!(decode_entry(&words, IVec3::new(500, 0, 500)), 0);

        // Descriptors sit at the header offset, indexed by ordinal.
        let descriptor_offset = words[CELL_OFFSET_WORD] as usize;
        let ordinal = ordinal_of_cell(coarse_cell) as usize;
        let base = descriptor_offset + ordinal * CELL_DESCRIPTOR_WORDS;
        assert_eq!(&words[base..base + 3], &[20, 0, 0]);
    }

    #[test]
    fn empty_directory_has_one_absent_node() {
        let table = CellGridTable::from_allocations(&[], &HashMap::new()).unwrap();
        let words = table.to_words().unwrap();
        assert_eq!(words[CELL_GRID_COUNT_WORD], 0);
        assert_eq!(decode_entry(&words, IVec3::ZERO), 0);
    }
}
