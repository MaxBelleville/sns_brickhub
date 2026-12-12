//! Materials: packed material references, the per-cell bucket allocator,
//! and the palette those references index into.

pub(crate) mod allocator;
pub(crate) mod palette;

pub use allocator::MaterialAllocator;
pub use palette::MaterialPalette;
