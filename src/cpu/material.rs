use crate::{
    consts::{
        COLOR_MASK, KIND_BITS, KIND_MASK, MAX_COLOR_INDEX, MAX_PROPERTY_INDEX, MaterialID,
        PROPERTY_BITS, PROPERTY_MASK, VOXEL_MESH_FLAG_MASK, VOXELS_PER_BRICK,
    },
    error::PackedMaterialError,
};

#[derive(Clone, Default)]
pub struct MaterialAllocator {
    material_bucket: Vec<MaterialID>,
    next_bucket_index: usize,
}

impl MaterialAllocator {
    /// `capacity` is a reservation hint only; the bucket grows on demand in
    /// `alloc_next_block`, so `len()` is the allocated high-water mark
    /// (reserved block 0 plus one block per allocated brick), not capacity.
    pub fn new(capacity: usize) -> Self {
        Self {
            material_bucket: Vec::with_capacity(capacity),
            next_bucket_index: VOXELS_PER_BRICK,
        }
    }

    /// Allocates one brick's per-voxel global material ID entries, growing
    /// the bucket (zero-filled) when the block extends past the high-water mark.
    pub fn alloc_next_block(&mut self) -> u32 {
        let start = self.next_bucket_index;
        let end = start + VOXELS_PER_BRICK;
        if end > self.material_bucket.len() {
            self.material_bucket.resize(end, 0);
        }
        self.next_bucket_index = end;
        start as u32
    }

    pub fn write_material_id(&mut self, index: usize, material_id: MaterialID) {
        self.material_bucket[index] = material_id;
    }

    pub fn get_material_id(&self, index: usize) -> Option<MaterialID> {
        self.material_bucket.get(index).copied()
    }

    pub fn fill_bucket_range(&mut self, start: usize, count: usize, material_id: MaterialID) {
        self.material_bucket[start..start + count].fill(material_id);
    }

    /// Copies one whole bucket onto another allocated block (COW clone).
    pub(crate) fn copy_block(&mut self, dst_base: usize, src_base: usize) {
        if dst_base != src_base {
            self.material_bucket
                .copy_within(src_base..src_base + VOXELS_PER_BRICK, dst_base);
        }
    }

    /// Copies an external bucket slice onto an allocated block (intern
    /// compaction, where source and destination are different allocators).
    pub(crate) fn copy_block_from(&mut self, dst_base: usize, src: &[MaterialID]) {
        debug_assert_eq!(src.len(), VOXELS_PER_BRICK);
        self.material_bucket[dst_base..dst_base + VOXELS_PER_BRICK].copy_from_slice(src);
    }

    pub fn remove_bucket_index(&mut self, index: usize) {
        self.material_bucket[index] = 0;
    }

    pub fn slice_bucket(&self, base: usize, count: usize) -> &[MaterialID] {
        &self.material_bucket[base..base + count]
    }

    /// Total number of 16-bit material slots in the bucket.
    pub fn len(&self) -> usize {
        self.material_bucket.len()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MaterialKind {
    Lambertian = 0,
    Metal = 1,
    Dielectric = 2,
}

impl MaterialKind {
    pub fn from_bits(bits: u16) -> Option<Self> {
        match bits {
            0 => Some(Self::Lambertian),
            1 => Some(Self::Metal),
            2 => Some(Self::Dielectric),
            _ => None,
        }
    }

    pub fn bits(self) -> u16 {
        self as u16
    }
}

/// Decodes the BSDF kind; `None` for reserved/invalid bit patterns.
pub fn material_kind(material: MaterialID) -> Option<MaterialKind> {
    MaterialKind::from_bits(material & KIND_MASK)
}

pub fn property_index(material: MaterialID) -> u16 {
    (material & PROPERTY_MASK) >> KIND_BITS
}

pub fn color_index(material: MaterialID) -> u16 {
    (material & COLOR_MASK) >> (KIND_BITS + PROPERTY_BITS)
}

/// Encodes a packed reference. The property index means nothing for Lambertian
/// surfaces, but is still stored so sparse palettes do not need per-kind special cases.
pub fn encode_material(
    kind: MaterialKind,
    property: u16,
    color: u16,
) -> Result<MaterialID, PackedMaterialError> {
    if property > MAX_PROPERTY_INDEX {
        return Err(PackedMaterialError::PropertyOutOfRange(property));
    }
    if color > MAX_COLOR_INDEX {
        return Err(PackedMaterialError::ColorOutOfRange(color));
    }
    Ok(
        (kind.bits() & KIND_MASK)
            | (property << KIND_BITS)
            | (color << (KIND_BITS + PROPERTY_BITS)),
    )
}

/// Convenience constructor for material kinds that carry no per-kind properties.
pub fn solid_material(color: u16) -> Result<MaterialID, PackedMaterialError> {
    encode_material(MaterialKind::Lambertian, 0, color)
}

/// Whether the per-voxel mesh flag forces this voxel onto the cubic mesher.
pub fn voxel_mesh_flag(material: MaterialID) -> bool {
    material & VOXEL_MESH_FLAG_MASK != 0
}

/// Sets or clears the per-voxel mesh flag without touching the palette fields.
pub fn with_voxel_mesh_flag(material: MaterialID, enabled: bool) -> MaterialID {
    if enabled {
        material | VOXEL_MESH_FLAG_MASK
    } else {
        material & !VOXEL_MESH_FLAG_MASK
    }
}
