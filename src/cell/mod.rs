//! Cells and the hub's CPU store: `BrickHubCell` (one cell's brickmap +
//! density + delta tracking), handles/slots, the per-cell dirty-range
//! tracker, and `CellStore` (the CellManagerNode directory, generation
//! ledger, summary tree, and upload snapshotting).

mod bands;
mod builders;
mod cell;
pub(crate) mod delta;
mod edits;
mod snapshot;
mod store;
pub(crate) mod summary;

pub(crate) use crate::directory::slot_index_of;
pub(crate) use cell::CellSlot;
pub use cell::{
    BrickHubCell, CellDirtyRanges, CellHandle, CellKey, CellSnapshot, CellTile, GeneratedCell,
    GeneratedCellResult, GeneratedCellStatus, GenerationToken,
};
pub(crate) use store::CellStore;
