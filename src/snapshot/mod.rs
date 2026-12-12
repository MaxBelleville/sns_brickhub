//! Snapshot-side bookkeeping for the hub store: the generation ledger
//! (token epochs, issued section extents, pending evictions) and upload
//! snapshotting (destructive dirty-range takes + restores between the
//! CPU store and the GPU store).

pub(crate) mod ledger;
pub(crate) mod uploads;

pub(crate) use ledger::GenerationLedger;
