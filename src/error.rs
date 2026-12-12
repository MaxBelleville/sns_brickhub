use std::collections::HashSet;

use bevy_math::IVec3;
use sns_helper::prelude::GpuError;

use crate::{cell, consts::MaterialID, processors};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellAccessError {
    Inactive(IVec3),
    Poisoned(IVec3),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellBuildError {
    InvalidLayerRange,
    OverlappingLayers,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackedMaterialError {
    PropertyOutOfRange(u16),
    ColorOutOfRange(u16),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaterialPaletteError {
    ColorCapacity,
    PropertyCapacity,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaterialReferenceError {
    ReservedKind,
    ColorOutOfRange,
    PropertyOutOfRange,
}

/// One resident material reference rejected by palette validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidMaterialReference {
    pub material: MaterialID,
    pub reason: MaterialReferenceError,
}

#[derive(Debug)]
pub enum AllocationError {
    CapacityOverflow,
    StaleCandidate(IVec3),
    MissingReservation(IVec3),
    StaleReservation(IVec3),
    /// A partial cell allocation was missing a required slot before conversion.
    MissingAllocationSlot,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellGridError {
    TooManyCells,
    InvalidBounds,
    GridTooLarge,
    OffsetOverflow,
    DescriptorTableOverflow,
    CellOutOfGrid,
    WordValueOutOfRange,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MigrationResolveError {
    pub id: IVec3,
    pub key: cell::CellKey,
    pub buffer: processors::scheduler::MigrationBuffer,
    pub old_count: usize,
    pub new_count: usize,
}

#[derive(Debug)]
pub(crate) struct MigrationError {
    pub error: GpuError,
    pub destination_uncertain: bool,
}

#[derive(Debug)]
pub enum BrickHubError {
    Gpu(GpuError),
    Allocation(AllocationError),
    MigrationResolve(MigrationResolveError),
    CellGrid(CellGridError),
    CellPoisoned(IVec3),
    MissingAllocation(IVec3),
    MissingCell(IVec3),
    CellEvicting(IVec3),
    CellAccess(CellAccessError),
    InvalidMaterial {
        material: MaterialID,
        reason: String,
    },
}

pub struct CompactionFailure {
    pub(crate) error: BrickHubError,
    pub(crate) uncertain_cells: HashSet<IVec3>,
}

impl CompactionFailure {
    pub(crate) fn safe(error: BrickHubError) -> Self {
        Self {
            error,
            uncertain_cells: HashSet::new(),
        }
    }
}

impl From<GpuError> for BrickHubError {
    fn from(error: GpuError) -> Self {
        Self::Gpu(error)
    }
}
impl From<AllocationError> for BrickHubError {
    fn from(error: AllocationError) -> Self {
        Self::Allocation(error)
    }
}
impl From<MigrationResolveError> for BrickHubError {
    fn from(error: MigrationResolveError) -> Self {
        Self::MigrationResolve(error)
    }
}
impl From<CellGridError> for BrickHubError {
    fn from(error: CellGridError) -> Self {
        Self::CellGrid(error)
    }
}
impl From<CellAccessError> for BrickHubError {
    fn from(error: CellAccessError) -> Self {
        Self::CellAccess(error)
    }
}

pub fn word_value(value: usize) -> Result<u32, CellGridError> {
    u32::try_from(value).map_err(|_| CellGridError::WordValueOutOfRange)
}
