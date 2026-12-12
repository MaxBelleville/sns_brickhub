//! Post-generation modification: the `Edit` trait and its density/voxel
//! implementations, the pending-edit journal types they feed, and undo
//! history.

mod edit;
pub(crate) mod hub;
pub(crate) mod undo;

pub use edit::{
    DensityEdit, Edit, EditReport, MissingRegion, VoxelBoxEdit, VoxelRemoveEdit, WorldEdit,
};
pub(crate) use undo::UndoFrame;
pub use undo::{DEFAULT_UNDO_LIMIT_BYTES, UndoReport};
