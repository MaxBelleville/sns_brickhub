use super::allocators::CellAllocation;
use crate::{
    consts::*,
    error::{CellGridError, word_value},
};
use bevy_math::{IVec3, UVec3, uvec3};
use sns_helper::prelude::past_roof;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CellGridBounds {
    origin: IVec3,
    dimensions: UVec3,
    grid_entries: u32,
}

impl CellGridBounds {
    pub fn new(allocations: &[(IVec3, CellAllocation)]) -> Result<Self, CellGridError> {
        let Some((first, _)) = allocations.first() else {
            return Ok(Self {
                origin: IVec3::ZERO,
                dimensions: UVec3::ONE,
                grid_entries: 1,
            });
        };

        let mut min = *first;
        let mut max = *first;
        for (id, _) in allocations.iter() {
            min = min.min(*id);
            max = max.max(*id);
        }

        let origin = min;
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

    pub fn grid_index(&self, id: IVec3) -> Result<u32, CellGridError> {
        let local = cell_local(self.origin, id)?;

        if past_roof(local.as_ivec3(), self.dimensions.as_ivec3()) {
            return Err(CellGridError::CellOutOfGrid);
        }

        let (dx, dy) = (self.dimensions.x, self.dimensions.y);

        let z_stride = dx.checked_mul(dy).ok_or(CellGridError::InvalidBounds)?;

        let y_term = local
            .y
            .checked_mul(dx)
            .ok_or(CellGridError::InvalidBounds)?;

        let z_term = local
            .z
            .checked_mul(z_stride)
            .ok_or(CellGridError::InvalidBounds)?;

        let index = local
            .x
            .checked_add(y_term)
            .and_then(|partial| partial.checked_add(z_term))
            .ok_or(CellGridError::InvalidBounds)?;

        (index < self.grid_entries)
            .then_some(index)
            .ok_or(CellGridError::CellOutOfGrid)
    }
}

fn cell_span(origin: IVec3, max: IVec3) -> Result<UVec3, CellGridError> {
    Ok(uvec3(
        cell_span_component(origin.x, max.x)? as u32,
        cell_span_component(origin.y, max.y)? as u32,
        cell_span_component(origin.z, max.z)? as u32,
    ))
}

fn cell_local(origin: IVec3, id: IVec3) -> Result<UVec3, CellGridError> {
    Ok(uvec3(
        cell_local_component(origin.x, id.x)? as u32,
        cell_local_component(origin.y, id.y)? as u32,
        cell_local_component(origin.z, id.z)? as u32,
    ))
}

fn cell_span_component(min: i32, max: i32) -> Result<usize, CellGridError> {
    i64::from(max)
        .checked_sub(i64::from(min))
        .and_then(|span| span.checked_add(1))
        .and_then(|span| usize::try_from(span).ok())
        .ok_or(CellGridError::InvalidBounds)
}

fn cell_local_component(origin: i32, coordinate: i32) -> Result<usize, CellGridError> {
    i64::from(coordinate)
        .checked_sub(i64::from(origin))
        .and_then(|local| usize::try_from(local).ok())
        .ok_or(CellGridError::CellOutOfGrid)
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
    grid: Vec<u32>,
    allocations: Vec<(IVec3, CellAllocation)>,
}

impl CellGridTable {
    /// Builds a complete table from every resident cell's allocation.
    pub fn from_allocations(
        allocations: &[(IVec3, CellAllocation)],
    ) -> Result<Self, CellGridError> {
        let bounds = CellGridBounds::new(allocations)?;
        let mut table = Self::new(bounds)?;
        for (id, allocation) in allocations.iter() {
            allocation.validate_words()?;
            table.insert_cell(*id, *allocation)?;
        }
        Ok(table)
    }

    /// Creates an empty table over the given bounds, with all grid entries unset.
    pub fn new(bounds: CellGridBounds) -> Result<Self, CellGridError> {
        Ok(Self {
            bounds,
            grid: vec![0u32; bounds.grid_entries() as usize],
            allocations: Vec::new(),
        })
    }

    pub fn insert_cell(
        &mut self,
        id: IVec3,
        allocation: CellAllocation,
    ) -> Result<(), CellGridError> {
        let allocation_index = self
            .allocations
            .len()
            .checked_add(1)
            .and_then(|index| u32::try_from(index).ok())
            .ok_or(CellGridError::TooManyCells)?;

        let grid_index = self.bounds.grid_index(id)? as usize;
        self.grid[grid_index] = allocation_index;
        self.allocations.push((id, allocation));
        Ok(())
    }

    pub fn bounds(&self) -> CellGridBounds {
        self.bounds
    }

    pub fn count(&self) -> usize {
        self.allocations.len()
    }

    pub fn to_words(&self) -> Result<Vec<u32>, CellGridError> {
        let allocation_offset = CELL_DENSITY_HEADER_WORD
            .checked_add(self.bounds.grid_entries() as usize)
            .ok_or(CellGridError::OffsetOverflow)?;

        let total_words = allocation_offset
            .checked_add(
                self.allocations
                    .len()
                    .checked_mul(CELL_DESCRIPTOR_WORDS)
                    .ok_or(CellGridError::DescriptorTableOverflow)?,
            )
            .ok_or(CellGridError::DescriptorTableOverflow)?;

        let mut words = vec![0u32; total_words];
        let count = word_value(self.allocations.len())?;
        words[CELL_GRID_COUNT_WORD] = count;

        for (offset, coord) in self.bounds.origin.to_array().into_iter().enumerate() {
            words[CELL_ORIGIN_WORD + offset] = coord as u32;
        }

        for (offset, dimension) in self.bounds.dimensions().to_array().into_iter().enumerate() {
            words[CELL_DIMENSIONS_WORD + offset] =
                word_value(dimension as usize).map_err(|_| CellGridError::InvalidBounds)?;
        }

        words[CELL_OFFSET_WORD] =
            u32::try_from(allocation_offset).map_err(|_| CellGridError::OffsetOverflow)?;

        for (index, entry) in self.grid.iter().enumerate() {
            words[CELL_DENSITY_HEADER_WORD + index] = *entry;
        }

        for (allocation_index, (id, allocation)) in self.allocations.iter().enumerate() {
            let base = allocation_offset + allocation_index * CELL_DESCRIPTOR_WORDS;
            words[base..base + CELL_DESCRIPTOR_WORDS]
                .copy_from_slice(&allocation.descriptor_words(*id));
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
    allocations: &[(IVec3, CellAllocation)],
) -> Result<Vec<u8>, CellGridError> {
    CellGridTable::from_allocations(allocations).and_then(|table| table.to_le_bytes())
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
