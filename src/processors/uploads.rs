//! Upload snapshot DTOs exchanged between the CPU store (producer,
//! `snapshot_uploads`) and the GPU store (consumer, `flush_snapshots`).

use bevy_math::IVec3;

use crate::cell::CellKey;
use crate::cell::delta::StorageType;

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
