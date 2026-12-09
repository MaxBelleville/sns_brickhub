pub const CELL_DENSITY_HEADER_WORD: usize = 8;
pub const CELL_GRID_MAX_ENTRIES: usize = 1_000_000;
pub const CELL_DESCRIPTOR_WORDS: usize = 10;

// Header word offsets.
pub const CELL_GRID_COUNT_WORD: usize = 0;
/// Words 1..4 hold the cell-grid origin. Encoded with `as u32`; consumers bitcast back
/// to signed coordinates.
pub const CELL_ORIGIN_WORD: usize = 1;
/// Words 4..7 hold the per-axis grid dimensions.
pub const CELL_DIMENSIONS_WORD: usize = 4;
/// Word 7 holds the word offset of the first cell descriptor.
pub const CELL_OFFSET_WORD: usize = 7;

// Descriptor word offsets (mirroring the simplified shader names in consts.wesl).
pub const CELL_DESCRIPTOR_ID_WORD: usize = 0;
pub const CELL_MATERIAL_WORD: usize = 5;
pub const CELL_INDEX_WORD: usize = 6;
/// Word count of the cell's corner density field; `0` means the cell has no density data.
pub const CELL_DENSITY_WORD: usize = 9;

pub const BRICK_SIZE: usize = 8;
pub const VOXELS_PER_BRICK: usize = BRICK_SIZE * BRICK_SIZE * BRICK_SIZE; // 512
pub const MATERIAL_BUCKET_SIZE: usize = VOXELS_PER_BRICK;
/// Packed 16-bit material references carried per u32 word in the GPU
/// materials buffer. Element (voxel) offsets convert to word offsets by
/// shifting right by 1.
pub const MATERIALS_PER_WORD: usize = 2;

pub const BRICKMAP_SIZE: usize = 8; // bricks per axis
pub const BRICKS_PER_BRICKMAP: usize = BRICKMAP_SIZE * BRICKMAP_SIZE * BRICKMAP_SIZE;
/// Material elements per cell: the reserved block 0 (RawIndex 0 is the unset
/// sentinel, so the first real bucket starts at element VOXELS_PER_BRICK)
/// plus one bucket per brick. Both the CPU bucket allocator's high-water
/// mark and the per-cell GPU material allocation must cover this.
pub const MATERIAL_ELEMENTS_PER_CELL: usize = (BRICKS_PER_BRICKMAP + 1) * VOXELS_PER_BRICK;
pub const CELL_SIZE: usize = BRICKMAP_SIZE * BRICK_SIZE;
/// Zero encodes an empty cell-local grid entry; occupied brick slots are stored as `slot + 1`.
pub const EMPTY_BRICK_INDEX: u32 = 0;
pub const BRICK_INDEX_ENCODING_BIAS: u32 = 1;

pub const DENSITY_UNSET: f32 = 1.0;
/// Density fields are sampled on the voxel grid corners plus one outer layer (a 65x65x65
/// field for a 64x64x64 cell), stored as fp16 with two corners per u32 word.
pub const DENSITY_CORNERS_PER_AXIS: usize = CELL_SIZE + 1;
pub const DENSITY_CORNERS_PER_CELL: usize =
    DENSITY_CORNERS_PER_AXIS * DENSITY_CORNERS_PER_AXIS * DENSITY_CORNERS_PER_AXIS;
/// Four 8-bit corners pack into one u32 word (down from two fp16 corners).
pub const DENSITY_CORNERS_PER_WORD: usize = 4;
/// Signed fixed-point range: code 128 is zero, code 0/255 saturate at ±scale.
/// Mirrored by `DENSITY_QUANT_SCALE` in consts.wesl (parity-checked below).
pub const DENSITY_QUANT_SCALE: f32 = 8.0;
pub const DENSITY_WORDS_PER_CELL: usize =
    DENSITY_CORNERS_PER_CELL.div_ceil(DENSITY_CORNERS_PER_WORD);

/// Per-brick 2-bit fill classification packed into the tail of the cell's index
/// buffer: 16 bricks per u32 word. Classification coordinates use raw
/// (unflipped) brick coordinates; the brick lookup grid uses flipped ones.
pub const FILL_CLASS_BITS_PER_BRICK: usize = 2;
pub const BRICKS_PER_FILL_CLASS_WORD: usize = 32 / FILL_CLASS_BITS_PER_BRICK;
pub const FILL_CLASS_WORDS_PER_CELL: usize = BRICKS_PER_BRICKMAP / BRICKS_PER_FILL_CLASS_WORD;

/// Generic per-brick flag field width, in bits, kept by the storage library for
/// consumer-side policies. The library stores flag values opaquely; the renderer
/// interprets them (e.g. which surface reconstruction a set flag selects). Growing
/// the width requires growing `BRICK_FLAG_WORDS_PER_CELL` and `INDEX_WORDS_PER_CELL`.
pub const BRICK_FLAG_BITS_PER_BRICK: usize = 1;
/// Bit mask of valid generic per-brick flag values.
pub const BRICK_FLAG_MASK: u32 = if BRICK_FLAG_BITS_PER_BRICK >= 32 {
    u32::MAX
} else {
    (1u32 << BRICK_FLAG_BITS_PER_BRICK) - 1
};

/// Words of the generic per-brick flag field, after the fill classifications.
pub const BRICK_FLAG_WORDS_PER_CELL: usize = BRICKS_PER_BRICKMAP / 32;
/// Cell-local index buffer layout: sector base offsets (8 words), sector
/// occupancy masks (8 sectors of 2x2x2 blocks of 4x4x4 bricks, one bit per
/// brick coord in packed grid space, two u32 words per mask), fill classes,
/// brick flags. A coord's brick slot is
/// `bases[sector] + popcount(mask & below-bit)`: bricks are stored packed
/// in sector-major order with no per-coord grid entry.
pub const SECTOR_BASE_WORDS_PER_CELL: usize = 8;
pub const SECTOR_MASK_WORD_OFFSET: usize = SECTOR_BASE_WORDS_PER_CELL;
pub const SECTOR_MASK_WORDS_PER_CELL: usize = 16;
pub const FILL_CLASS_WORD_OFFSET: usize = SECTOR_MASK_WORD_OFFSET + SECTOR_MASK_WORDS_PER_CELL;
pub const BRICK_FLAG_WORD_OFFSET: usize = FILL_CLASS_WORD_OFFSET + FILL_CLASS_WORDS_PER_CELL;
/// Total words of the cell-local index buffer: sector bases + masks, fill
/// classes, brick flags.
pub const INDEX_WORDS_PER_CELL: usize = BRICK_FLAG_WORD_OFFSET + BRICK_FLAG_WORDS_PER_CELL;

pub const KIND_BITS: u16 = 2;
pub const PROPERTY_BITS: u16 = 6;
/// One palette bit is reserved for the per-voxel mesh selection flag.
pub const COLOR_BITS: u16 = 7;

/// Bit 15 of a packed material reference: force this voxel onto the cubic
/// (blocky) mesher even when its brick is flagged for surface reconstruction.
pub const VOXEL_MESH_FLAG_BIT: u16 = 15;
pub const VOXEL_MESH_FLAG_MASK: u16 = 1 << VOXEL_MESH_FLAG_BIT;

pub const KIND_MASK: u16 = (1 << KIND_BITS) - 1;
pub const PROPERTY_MASK: u16 = ((1 << (KIND_BITS + PROPERTY_BITS)) - 1) & !KIND_MASK;
pub const COLOR_MASK: u16 = u16::MAX & !KIND_MASK & !PROPERTY_MASK & !VOXEL_MESH_FLAG_MASK;

pub const MAX_PROPERTY_INDEX: u16 = (1 << PROPERTY_BITS) - 1;
pub const MAX_COLOR_INDEX: u16 = (1 << COLOR_BITS) - 1;

pub type MaterialID = u16;
