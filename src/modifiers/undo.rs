//! Cell-granularity undo history for hub edits.
//!
//! [`crate::BrickHub::apply_edits`] and [`crate::BrickHub::edit_cell`]
//! capture a before-image of every cell they actually touch, *before*
//! mutating it (see `UndoFrame`). Undo restores those images and registers
//! full dirty ranges so the next flush re-uploads the restored state;
//! redo captures the pre-undo state symmetrically. Direct cell-handle
//! mutations (generation commits, worker-built cells) bypass the hub edit
//! entry points and are **not** recorded — only hub-mediated edits are
//! undoable.
//!
//! History is bounded by total captured bytes
//! ([`DEFAULT_UNDO_LIMIT_BYTES`], overridable via
//! `BrickHub::set_undo_limit`): pushing a frame evicts the oldest undo
//! frames until the new frame fits; a frame larger than the whole budget
//! is dropped rather than recorded. Undo/redo restore cell *contents*
//! only — residency/admission changes (cells admitted by `edit_cell`,
//! evictions since the edit) are not versioned: a cell that is no longer
//! resident at undo time is reported as skipped in the [`UndoReport`].

use crate::brickmap::before_image::BrickMapBeforeImage;
use bevy_math::IVec3;

/// Default ceiling on total before-image bytes retained across the undo
/// and redo stacks. A typical terrain-cell image is ~0.25 MB without
/// density words and ~0.5 MB with them, so this holds a few hundred
/// edited cells of history.
pub const DEFAULT_UNDO_LIMIT_BYTES: usize = 128 * 1024 * 1024;

/// One cell's before-image within an [`UndoFrame`].
pub(crate) struct CellBeforeImage {
    pub(crate) cell: IVec3,
    pub(crate) image: BrickMapBeforeImage,
}

/// The before-images of every cell one hub edit batch touched, captured
/// before any of them was mutated.
pub(crate) struct UndoFrame {
    pub(crate) cells: Vec<CellBeforeImage>,
}

impl UndoFrame {
    pub(crate) fn byte_size(&self) -> usize {
        self.cells.iter().map(|c| c.image.byte_size()).sum()
    }
}

/// Outcome of one `BrickHub::undo` / `BrickHub::redo` step.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UndoReport {
    /// Cells whose before-image was restored, in frame order.
    pub restored: Vec<IVec3>,
    /// Cells in the frame that were not resident (or inaccessible) at
    /// restore time; their images were dropped.
    pub skipped: Vec<IVec3>,
}
