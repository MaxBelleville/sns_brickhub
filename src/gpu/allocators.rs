use bevy_math::*;

use crate::{
    consts::{
        BRICKS_PER_BRICKMAP, CELL_DENSITY_HEADER_WORD, CELL_DENSITY_WORD, CELL_DESCRIPTOR_ID_WORD,
        CELL_DESCRIPTOR_WORDS, CELL_DIMENSIONS_WORD, CELL_INDEX_WORD, CELL_MATERIAL_WORD,
        CELL_OFFSET_WORD, DENSITY_WORDS_PER_CELL, INDEX_WORDS_PER_CELL, VOXELS_PER_BRICK,
    },
    error::{AllocationError, CellGridError, word_value},
};

use std::collections::HashMap;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Allocation {
    base: usize,
    count: usize,
}

impl Allocation {
    fn new(base: usize, count: usize) -> Self {
        Self { base, count }
    }
    pub fn base(&self) -> usize {
        self.base
    }
    pub fn count(&self) -> usize {
        self.count
    }
}
/// In-flight allocation state for a cell admission or a compaction relocation.
/// A `None` slot means the range has not been taken (or, for density, is absent).
#[derive(Clone, Copy, Debug, Default)]
pub struct PartialCellAllocation {
    ring: u8,
    brick: Option<Allocation>,
    material: Option<Allocation>,
    index: Option<Allocation>,
    density: Option<Allocation>,
}

impl PartialCellAllocation {
    fn take_brick(
        &mut self,
        allocator: &mut RangeAllocator,
        count: usize,
    ) -> Result<(), AllocationError> {
        self.brick = Some(allocator.alloc(count)?);
        Ok(())
    }

    fn take_material(
        &mut self,
        allocator: &mut RangeAllocator,
        count: usize,
    ) -> Result<(), AllocationError> {
        self.material = Some(allocator.alloc(count)?);
        Ok(())
    }

    fn take_index(
        &mut self,
        allocator: &mut RangeAllocator,
        count: usize,
    ) -> Result<(), AllocationError> {
        self.index = Some(allocator.alloc(count)?);
        Ok(())
    }

    fn take_density(
        &mut self,
        allocator: &mut RangeAllocator,
        count: usize,
    ) -> Result<(), AllocationError> {
        if count == 0 {
            // A zero-sized density field is absent; there is nothing to reserve.
            return Ok(());
        }

        self.density = Some(allocator.alloc(count)?);
        Ok(())
    }
}

impl TryFrom<PartialCellAllocation> for CellAllocation {
    type Error = AllocationError;

    fn try_from(partial: PartialCellAllocation) -> Result<Self, Self::Error> {
        let brick = partial
            .brick
            .ok_or(AllocationError::MissingAllocationSlot)?;
        let material = partial
            .material
            .ok_or(AllocationError::MissingAllocationSlot)?;
        let index = partial
            .index
            .ok_or(AllocationError::MissingAllocationSlot)?;
        let density = partial.density;

        Ok(CellAllocation {
            brick,
            material,
            index,
            density: density.unwrap_or(Allocation::new(0, 0)),
            ring: partial.ring,
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CellAllocation {
    brick: Allocation,
    material: Allocation,
    index: Allocation,
    density: Allocation,
    ring: u8,
}
impl CellAllocation {
    pub fn get_brick(&self) -> &Allocation {
        &self.brick
    }

    pub fn get_material(&self) -> &Allocation {
        &self.material
    }

    pub fn get_index(&self) -> &Allocation {
        &self.index
    }

    pub fn get_density(&self) -> &Allocation {
        &self.density
    }
    pub fn get_ring(&self) -> u8 {
        self.ring
    }
    pub fn validate_words(&self) -> Result<(), CellGridError> {
        word_value(self.brick.base())?;
        word_value(self.brick.count())?;
        word_value(self.material.base())?;
        word_value(self.index.base())?;
        word_value(self.density.base())?;
        word_value(self.density.count())?;
        Ok(())
    }

    pub fn descriptor_words(&self, id: IVec3) -> [u32; CELL_DESCRIPTOR_WORDS] {
        let mut words = [0u32; CELL_DESCRIPTOR_WORDS];
        for (offset, coord) in [id.x, id.y, id.z].into_iter().enumerate() {
            words[CELL_DESCRIPTOR_ID_WORD + offset] = coord as u32;
        }
        words[CELL_DIMENSIONS_WORD] = self.brick.base() as u32;
        words[CELL_MATERIAL_WORD] = self.material.base() as u32;
        words[CELL_INDEX_WORD] = self.index.base() as u32;
        words[CELL_OFFSET_WORD] = self.brick.count() as u32;
        words[CELL_DENSITY_HEADER_WORD] = self.density.base() as u32;
        words[CELL_DENSITY_WORD] = self.density.count() as u32;
        words
    }
}

#[derive(Default)]
pub struct DeviceAllocator {
    bricks: RangeAllocator,
    materials: RangeAllocator,
    indices: RangeAllocator,
    density: RangeAllocator,
    allocations: HashMap<IVec3, CellAllocation>,
    pending_compactions: HashMap<IVec3, PendingCompaction>,
    quarantined: Vec<CellAllocation>,
}

/// Brick slots to allocate for a cell whose current physical brick count is
/// `physical`: the count plus slack (at least 8 slots, else 1/8), capped at
/// a full brickmap. The material allocation follows as one bucket per slot
/// plus the reserved block 0. Edits that outgrow the allocation are handled
/// by synchronous growth in flush (see `reserve_growth`).
pub(crate) fn allocated_brick_count(physical: usize) -> usize {
    physical
        .saturating_add((physical / 8).max(8))
        .min(BRICKS_PER_BRICKMAP)
}

impl DeviceAllocator {
    /// Admits a cell with GPU ranges sized from its current physical brick
    /// count (`physical_bricks`, plus slack via `allocated_brick_count`)
    /// instead of a full brickmap. Index and density ranges stay fixed-size.
    pub fn admit_cell(
        &mut self,
        coord: IVec3,
        ring: u8,
        density_enabled: bool,
        physical_bricks: usize,
    ) -> &CellAllocation {
        self.allocations.entry(coord).or_insert_with(|| {
            let density_count = if density_enabled {
                DENSITY_WORDS_PER_CELL
            } else {
                0
            };
            let allocated_bricks = allocated_brick_count(physical_bricks);
            let mut partial = PartialCellAllocation {
                ring,
                brick: None,
                material: None,
                index: None,
                density: None,
            };
            partial
                .take_brick(&mut self.bricks, allocated_bricks)
                .expect("brick allocation overflow");
            partial
                .take_material(
                    &mut self.materials,
                    (allocated_bricks + 1) * VOXELS_PER_BRICK,
                )
                .expect("material allocation overflow");
            partial
                .take_index(&mut self.indices, INDEX_WORDS_PER_CELL)
                .expect("index allocation overflow");
            partial
                .take_density(&mut self.density, density_count)
                .expect("density allocation overflow");
            CellAllocation::try_from(partial)
                .expect("admitted partial always has brick/material/index slots")
        })
    }

    pub fn reserve_compaction(
        &mut self,
        candidates: &[CompactionCandidate],
    ) -> Result<Vec<CompactionReservation>, AllocationError> {
        for candidate in candidates {
            if self.allocations.get(&candidate.id) != Some(&candidate.old_alloc)
                || self.pending_compactions.contains_key(&candidate.id)
            {
                return Err(AllocationError::StaleCandidate(candidate.id));
            }
        }

        let mut reservations: Vec<CompactionReservation> = Vec::with_capacity(candidates.len());
        for candidate in candidates {
            let old = candidate.old_alloc;

            let mut partial = PartialCellAllocation {
                ring: old.ring,
                brick: None,
                material: None,
                index: None,
                density: None,
            };

            let result = partial
                .take_brick(&mut self.bricks, old.brick.count())
                .and_then(|_| partial.take_material(&mut self.materials, old.material.count()))
                .and_then(|_| partial.take_index(&mut self.indices, old.index.count()))
                .and_then(|_| partial.take_density(&mut self.density, old.density.count()));

            if let Err(error) = result {
                self.rollback_reservation_attempt(&partial, &reservations);
                return Err(error);
            }

            reservations.push(CompactionReservation {
                id: candidate.id,
                old,
                new: CellAllocation::try_from(partial)?,
            });
        }

        for reservation in &reservations {
            self.pending_compactions.insert(
                reservation.id,
                PendingCompaction {
                    old: reservation.old,
                    new: reservation.new,
                    quarantined: false,
                },
            );
        }
        Ok(reservations)
    }

    pub fn commit_compaction(
        &mut self,
        reservations: &[CompactionReservation],
    ) -> Result<(), AllocationError> {
        self.validate_reservations(reservations, false)?;

        for reservation in reservations {
            self.pending_compactions.remove(&reservation.id);
            self.allocations.insert(reservation.id, reservation.new);
            self.free_allocation(reservation.old);
        }
        Ok(())
    }

    /// Reserves larger brick/material ranges for a cell that outgrew its
    /// variable admission, keeping its index and density ranges. The
    /// returned reservation reuses the compaction shape so the scheduler's
    /// migration machinery can copy the old ranges into the new ones
    /// (migration copies the old counts; new territory is filled by the
    /// delta uploads that triggered the growth).
    pub fn reserve_growth(
        &mut self,
        id: IVec3,
        new_brick_count: usize,
    ) -> Result<CompactionReservation, AllocationError> {
        let old = self
            .allocations
            .get(&id)
            .copied()
            .ok_or(AllocationError::MissingAllocationSlot)?;
        if self.pending_compactions.contains_key(&id) {
            return Err(AllocationError::StaleReservation(id));
        }
        if new_brick_count <= old.brick.count() || new_brick_count > BRICKS_PER_BRICKMAP {
            return Err(AllocationError::StaleReservation(id));
        }

        let mut partial = PartialCellAllocation {
            ring: old.ring,
            brick: None,
            material: None,
            index: None,
            density: None,
        };
        let taken = partial
            .take_brick(&mut self.bricks, new_brick_count)
            .and_then(|_| {
                partial.take_material(
                    &mut self.materials,
                    (new_brick_count + 1) * VOXELS_PER_BRICK,
                )
            });
        if let Err(error) = taken {
            // Index/density are not in the partial yet, so rollback cannot
            // free the cell's live ranges by mistake.
            self.rollback_reservation_attempt(&partial, &[]);
            return Err(error);
        }
        partial.index = Some(old.index);
        partial.density = Some(old.density);
        let new = CellAllocation::try_from(partial)?;
        let reservation = CompactionReservation { id, old, new };
        self.pending_compactions.insert(
            id,
            PendingCompaction {
                old: reservation.old,
                new: reservation.new,
                quarantined: false,
            },
        );
        Ok(reservation)
    }

    /// Commits a growth reservation: swaps in the larger brick/material
    /// ranges and frees only the old ones (index/density carry over).
    pub fn commit_growth(
        &mut self,
        reservation: &CompactionReservation,
    ) -> Result<(), AllocationError> {
        self.validate_reservations(std::slice::from_ref(reservation), false)?;
        self.pending_compactions.remove(&reservation.id);
        self.allocations.insert(reservation.id, reservation.new);
        self.bricks.free(reservation.old.brick);
        self.materials.free(reservation.old.material);
        Ok(())
    }

    /// Cancels a growth reservation, freeing only the new brick/material
    /// ranges (the index range is shared with the live allocation).
    pub fn cancel_growth(
        &mut self,
        reservation: &CompactionReservation,
    ) -> Result<(), AllocationError> {
        self.validate_reservations(std::slice::from_ref(reservation), false)?;
        self.pending_compactions.remove(&reservation.id);
        self.bricks.free(reservation.new.brick);
        self.materials.free(reservation.new.material);
        Ok(())
    }

    pub fn cancel_compaction(
        &mut self,
        reservations: &[CompactionReservation],
    ) -> Result<(), AllocationError> {
        self.validate_reservations(reservations, false)?;

        for reservation in reservations {
            self.pending_compactions.remove(&reservation.id);
            self.free_allocation(reservation.new);
        }
        Ok(())
    }

    pub fn quarantine_compaction(
        &mut self,
        reservations: &[CompactionReservation],
    ) -> Result<(), AllocationError> {
        self.validate_reservations(reservations, true)?;

        for reservation in reservations {
            self.pending_compactions
                .get_mut(&reservation.id)
                .expect("validated reservation")
                .quarantined = true;
        }
        Ok(())
    }

    fn validate_reservations(
        &self,
        reservations: &[CompactionReservation],
        allow_quarantined: bool,
    ) -> Result<(), AllocationError> {
        for reservation in reservations {
            let Some(pending) = self.pending_compactions.get(&reservation.id) else {
                return Err(AllocationError::MissingReservation(reservation.id));
            };

            if pending.old != reservation.old
                || pending.new != reservation.new
                || self.allocations.get(&reservation.id) != Some(&reservation.old)
                || (pending.quarantined && !allow_quarantined)
            {
                return Err(AllocationError::StaleReservation(reservation.id));
            }
        }
        Ok(())
    }

    fn free_allocation(&mut self, allocation: CellAllocation) {
        self.bricks.free(allocation.brick);
        self.materials.free(allocation.material);
        self.indices.free(allocation.index);

        if allocation.density.count() > 0 {
            self.density.free(allocation.density);
        }
    }

    fn rollback_reservation_attempt(
        &mut self,
        partial: &PartialCellAllocation,
        reservations: &[CompactionReservation],
    ) {
        if let Some(slot) = partial.brick {
            self.bricks.free(slot);
        }
        if let Some(slot) = partial.material {
            self.materials.free(slot);
        }
        if let Some(slot) = partial.index {
            self.indices.free(slot);
        }
        if let Some(slot) = partial.density {
            self.density.free(slot);
        }
        for reservation in reservations {
            self.free_allocation(reservation.new);
        }
    }

    pub fn is_fragmented_for(&self, size: usize) -> bool {
        // Fragmented if we have free ranges but ring is still full
        self.bricks.is_fragmented_for(size)
            || self.materials.is_fragmented_for(size)
            || self.indices.is_fragmented_for(size)
            || self.density.is_fragmented_for(size)
    }

    pub fn select_compaction_candidates(&self, ring: u8) -> Vec<CompactionCandidate> {
        self.allocations
            .iter()
            .filter(|(id, a)| a.get_ring() == ring && !self.pending_compactions.contains_key(id))
            .map(|(id, alloc)| CompactionCandidate::from_alloc(alloc, *id))
            .take(2) // start small
            .collect()
    }

    /// Remove a cell allocation and return it
    pub fn remove(&mut self, id: IVec3) -> Option<CellAllocation> {
        if let Some(pending) = self.pending_compactions.get(&id).copied() {
            if !pending.quarantined {
                self.pending_compactions.remove(&id);
                self.free_allocation(pending.new);
            } else {
                self.pending_compactions.remove(&id);
                self.quarantined.push(pending.old);
                self.quarantined.push(pending.new);
            }
        }
        self.allocations.remove(&id)
    }

    /// Free ranges for a removed cell back to RangeAllocator
    pub fn free_cell_allocation(&mut self, alloc: CellAllocation) {
        if self.quarantined.contains(&alloc) {
            return;
        }
        self.free_allocation(alloc);
    }

    /// Lookup a cell allocation
    pub fn get(&self, id: IVec3) -> Option<&CellAllocation> {
        self.allocations.get(&id)
    }

    /// Pre-advances every range allocator so cells and density cells can be admitted without extending capacity.
    /// `bricks_per_cell` is the caller's expected allocated brick count per
    /// cell (clamped to a full brickmap); materials reserve one bucket per
    /// brick plus the reserved block. Under-reserving only costs a later
    /// buffer growth, never correctness (growth is handled in flush).
    pub fn reserve_cells(&mut self, cells: usize, bricks_per_cell: usize, density_cells: usize) {
        if cells == 0 {
            return;
        }
        let bricks_per_cell = bricks_per_cell.clamp(1, BRICKS_PER_BRICKMAP);

        let reserve = |range: &mut RangeAllocator, per_cell: usize| {
            if per_cell == 0 {
                return;
            }
            let count = per_cell.saturating_mul(cells);
            if let Ok(alloc) = range.alloc(count) {
                range.free(alloc);
            }
        };

        reserve(&mut self.bricks, bricks_per_cell);
        reserve(
            &mut self.materials,
            (bricks_per_cell + 1) * VOXELS_PER_BRICK,
        );
        reserve(&mut self.indices, INDEX_WORDS_PER_CELL);

        if density_cells > 0 {
            let count = DENSITY_WORDS_PER_CELL.saturating_mul(density_cells);
            if let Ok(alloc) = self.density.alloc(count) {
                self.density.free(alloc);
            }
        }
    }

    pub fn is_gpu_quarantined(&self, id: IVec3) -> bool {
        self.pending_compactions
            .get(&id)
            .is_some_and(|pending| pending.quarantined)
    }

    pub fn brick_capacity(&self) -> usize {
        self.bricks.capacity()
    }

    pub fn material_capacity(&self) -> usize {
        self.materials.capacity()
    }

    pub fn index_capacity(&self) -> usize {
        self.indices.capacity()
    }

    pub fn density_capacity(&self) -> usize {
        self.density.capacity()
    }
}

#[derive(Default)]
pub struct RangeAllocator {
    next: usize,
    free: Vec<Allocation>,
}

impl RangeAllocator {
    pub fn alloc(&mut self, count: usize) -> Result<Allocation, AllocationError> {
        if let Some((idx, range)) = self.free.iter().enumerate().find(|(_, r)| r.count >= count) {
            let base = range.base;

            if range.count == count {
                self.free.swap_remove(idx);
            } else {
                self.free[idx].base += count;
                self.free[idx].count -= count;
            }

            return Ok(Allocation { base, count });
        }

        let base = self.next;
        self.next = self
            .next
            .checked_add(count)
            .ok_or(AllocationError::CapacityOverflow)?;
        Ok(Allocation { base, count })
    }
    pub fn free(&mut self, alloc: Allocation) {
        self.free.push(alloc);
        self.free.sort_by_key(|r| r.base);

        // Merge contiguous ranges
        let mut merged: Vec<Allocation> = Vec::with_capacity(self.free.len());
        for r in self.free.drain(..) {
            if let Some(last) = merged.last_mut() {
                if last.base + last.count == r.base {
                    last.count += r.count;
                    continue;
                }
            }
            merged.push(r);
        }
        self.free = merged;
    }

    pub fn capacity(&self) -> usize {
        self.next
    }

    pub fn total_free(&self) -> usize {
        self.free.iter().map(|r| r.count).sum()
    }

    pub fn largest_free_block(&self) -> usize {
        self.free.iter().map(|r| r.count).max().unwrap_or(0)
    }

    pub fn is_fragmented_for(&self, size: usize) -> bool {
        self.total_free() >= size && self.largest_free_block() < size
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CompactionReservation {
    id: IVec3,
    old: CellAllocation,
    new: CellAllocation,
}
impl CompactionReservation {
    pub fn id(&self) -> IVec3 {
        self.id
    }
    pub fn old(&self) -> CellAllocation {
        self.old
    }
    pub fn new(&self) -> CellAllocation {
        self.new
    }
}

#[derive(Clone, Copy)]
struct PendingCompaction {
    old: CellAllocation,
    new: CellAllocation,
    quarantined: bool,
}

pub struct CompactionCandidate {
    id: IVec3, // cell id
    old_alloc: CellAllocation,
}
impl CompactionCandidate {
    pub fn get_id(&self) -> IVec3 {
        self.id
    }
    pub fn from_alloc(alloc: &CellAllocation, id: IVec3) -> Self {
        Self {
            id,
            old_alloc: alloc.clone(),
        }
    }
}
