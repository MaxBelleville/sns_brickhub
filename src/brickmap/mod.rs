//! Per-cell brick storage: `BrickMap` (records, sector index, material
//! buckets, density classify, material bands) and its internal storage.
//! Impl blocks are split by concern: `storage` (allocation/mutation),
//! `classify` (density→bricks pipeline), `bands` (material band
//! assignment), `builders` (construction paths), `before_image` (undo
//! snapshots).

pub(crate) mod bands;
pub(crate) mod before_image;
pub(crate) mod brick;
pub(crate) mod builders;
pub(crate) mod classify;
pub(crate) mod index_grid;
pub(crate) mod inner;
pub(crate) mod storage;

pub use storage::{BrickMap, FillMode};
