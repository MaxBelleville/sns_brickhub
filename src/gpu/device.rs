use crate::brick::Brick;
use crate::consts::{
    BRICKS_PER_BRICKMAP, DENSITY_WORDS_PER_CELL, INDEX_WORDS_PER_CELL, MATERIALS_PER_WORD,
    VOXELS_PER_BRICK,
};
use sns_helper::prelude::{GpuBuffer, GpuBufferHandle, GpuBufferUsage, GpuDevice, GpuError};
use std::sync::{Mutex, OnceLock};
use tracing::info_span;

#[derive(Default, Clone, Copy, Debug)]
pub struct BufferGrowthSnapshot {
    pub brick_growths: u64,
    pub index_growths: u64,
    pub density_growths: u64,
    pub old_bytes: u64,
    pub new_bytes: u64,
    pub peak_new_bytes: u64,
}

static GROWTH_STATS: OnceLock<Mutex<BufferGrowthSnapshot>> = OnceLock::new();

pub fn buffer_growth_snapshot() -> BufferGrowthSnapshot {
    *GROWTH_STATS
        .get_or_init(Default::default)
        .lock()
        .expect("growth stats lock poisoned")
}

fn record_growth(kind: &str, old_bytes: u64, new_bytes: u64) {
    let mut stats = GROWTH_STATS
        .get_or_init(Default::default)
        .lock()
        .expect("growth stats lock poisoned");
    match kind {
        "bricks" => stats.brick_growths += 1,
        "indices" => stats.index_growths += 1,
        "density" => stats.density_growths += 1,
        _ => {}
    }
    stats.old_bytes = stats.old_bytes.saturating_add(old_bytes);
    stats.new_bytes = stats.new_bytes.saturating_add(new_bytes);
    stats.peak_new_bytes = stats.peak_new_bytes.max(new_bytes);
}

#[derive(Default)]
pub struct Buffers {
    bricks: Option<GpuBuffer<Brick>>,
    materials: Option<GpuBuffer<u32>>,
    indices: Option<GpuBuffer<u32>>,
    density: Option<GpuBuffer<u32>>,
}

impl Buffers {
    pub fn ensure_capacity(
        &mut self,
        gpu: &dyn GpuDevice,
        brick_cap: usize,
        material_word_cap: usize,
        index_cap: usize,
        density_cap: usize,
    ) -> Result<(), GpuError> {
        const MIN_CELLS: usize = 128;
        let brick_min = MIN_CELLS * BRICKS_PER_BRICKMAP;
        let material_word_min =
            MIN_CELLS * (BRICKS_PER_BRICKMAP * VOXELS_PER_BRICK / MATERIALS_PER_WORD);
        let index_min = MIN_CELLS * INDEX_WORDS_PER_CELL;

        // Density buffer: pre-allocate a larger initial capacity to avoid
        // mid-run growth spikes. The growth ladder (16M → 24M words) cost
        // ~15ms in a single allocation. Starting larger trades VRAM for
        // frame-time smoothness. Configurable via SNS_DENSITY_MIN_CELLS.
        let density_min_cells = if density_cap == 0 {
            0
        } else {
            std::env::var("SNS_DENSITY_MIN_CELLS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(384)
        };
        let density_min = if density_cap == 0 {
            1
        } else {
            density_min_cells.max(MIN_CELLS) * DENSITY_WORDS_PER_CELL
        };

        ensure_buffer(&mut self.bricks, gpu, brick_cap.max(brick_min), "bricks")?;
        ensure_buffer(
            &mut self.materials,
            gpu,
            material_word_cap.max(material_word_min),
            "materials",
        )?;
        ensure_buffer(&mut self.indices, gpu, index_cap.max(index_min), "indices")?;
        ensure_buffer(
            &mut self.density,
            gpu,
            density_cap.max(density_min),
            "density",
        )?;
        Ok(())
    }
    pub fn handles(&self) -> Option<GpuBufferHandles> {
        Some(GpuBufferHandles {
            bricks: self.bricks.as_ref()?.handle(),
            materials: self.materials.as_ref()?.handle(),
            indices: self.indices.as_ref()?.handle(),
            density: self.density.as_ref()?.handle(),
        })
    }
    pub fn bricks(&self) -> &GpuBuffer<Brick> {
        self.bricks
            .as_ref()
            .expect("brick buffer capacity was not ensured")
    }
    pub fn indices(&self) -> &GpuBuffer<u32> {
        self.indices
            .as_ref()
            .expect("index buffer capacity was not ensured")
    }
    pub fn materials(&self) -> &GpuBuffer<u32> {
        self.materials
            .as_ref()
            .expect("material buffer capacity was not ensured")
    }
    pub fn density(&self) -> &GpuBuffer<u32> {
        self.density
            .as_ref()
            .expect("density buffer capacity was not ensured")
    }
}

#[derive(Clone, Copy)]
pub struct GpuBufferHandles {
    pub bricks: GpuBufferHandle,
    pub materials: GpuBufferHandle,
    pub indices: GpuBufferHandle,
    pub density: GpuBufferHandle,
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

fn align_up(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value.saturating_add(align - rem)
    }
}

fn ensure_buffer<T>(
    buffer: &mut Option<GpuBuffer<T>>,
    gpu: &dyn GpuDevice,
    required: usize,
    kind: &'static str,
) -> Result<(), GpuError> {
    if required == 0 {
        return Ok(());
    }
    let usage = GpuBufferUsage {
        storage: true,
        transfer_src: true,
        transfer_dst: true,
    };
    let elem_bytes = std::mem::size_of::<T>();
    // These buffers are bound whole (`as_entire_buffer_binding`) by the render
    // passes, so they must stay under wgpu's `max_buffer_binding_size`
    // (2 GiB - 4). Above that the buffer is created fine but every bind group
    // using it fails validation.
    const MAX_BIND_BYTES: usize = 2_147_483_644; // 2 GiB - 4
    let max_elements = MAX_BIND_BYTES / elem_bytes;
    if let Some(existing) = buffer {
        let old_cap = existing.capacity();
        if required <= old_cap {
            return Ok(());
        }

        let align_elems = 4 / gcd(4, elem_bytes as u32) as usize;
        // 25% headroom: growth copies the whole buffer and waits on the GPU
        // pipeline, so over-sizing slightly beats growing again soon after.
        // Steady state should never reach this once capacity is pre-reserved
        // via `reserve_gpu_capacity`.
        let headroom = (old_cap / 4).max(4096);
        let new_cap = align_up(required.max(old_cap.saturating_add(headroom)), align_elems);
        if new_cap > max_elements {
            tracing::warn!(
                buffer = kind,
                new_cap,
                max_elements,
                "GPU buffer exceeds the whole-buffer binding limit; \
                 admissions will fail once capacity is exhausted"
            );
        }
        let new_cap = new_cap.min(max_elements);
        let _span = info_span!(
            "gpu_buffer_grow",
            buffer = kind,
            old_cap,
            required,
            new_cap,
            elem_bytes,
            new_bytes = new_cap * elem_bytes,
        )
        .entered();

        if let Some(completion) = existing.grow(gpu, new_cap, true).map_err(|error| {
            tracing::warn!(
                ?error,
                buffer = kind,
                old_cap,
                required,
                new_cap,
                elem_bytes,
                "gpu buffer grow failed",
            );
            error
        })? {
            completion.wait()?;
        }
        drop(_span);
        record_growth(
            kind,
            (old_cap * elem_bytes) as u64,
            (new_cap * elem_bytes) as u64,
        );
    } else {
        let align_elems = 4 / gcd(4, elem_bytes as u32) as usize;
        // Same 25% headroom as the grow path. The old next-power-of-two
        // rounding turned a 1.45 GB materials reservation into an exact 2 GiB
        // allocation, which cannot be bound whole (`max_buffer_binding_size`
        // is 2 GiB - 4) and wasted the difference in VRAM.
        let headroom = (required / 4).max(4096);
        let capacity = align_up(
            required
                .checked_add(headroom)
                .ok_or(GpuError::CapacityOverflow)?,
            align_elems,
        );
        let capacity = capacity.min(max_elements);
        let _span = info_span!(
            "gpu_buffer_create",
            buffer = kind,
            required,
            capacity,
            elem_bytes,
            bytes = capacity * elem_bytes,
        )
        .entered();
        *buffer = Some(GpuBuffer::new(gpu, capacity, usage)?);
        drop(_span);
        record_growth(kind, 0, (capacity * elem_bytes) as u64);
    }
    Ok(())
}
