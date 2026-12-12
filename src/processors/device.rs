use crate::brickmap::brick::Brick;
use crate::consts::{
    BRICKS_PER_BRICKMAP, DENSITY_WORDS_PER_CELL, INDEX_WORDS_PER_CELL, MATERIAL_ELEMENTS_PER_CELL,
    MATERIALS_PER_WORD,
};
use sns_helper::prelude::{
    GpuBuffer, GpuBufferHandle, GpuDevice, GpuError, GrowableGpuBuffer, GrowthPolicy,
};

/// Env override for the growth headroom divisor (`SNS_GROWTH_HEADROOM_DIVISOR`):
/// 8 (default) = 12.5% headroom, 4 = 25%, 2 = 50%, 1 = 100%. Invalid/zero/absent
/// values fall back to 8. The 12.5% default exists because growth copies the
/// whole buffer with old+new resident — on memory-tight adapters a fatter
/// step is an OOM risk (see AGENTS.md staged-growth notes).
pub const GROWTH_HEADROOM_DIVISOR_ENV: &str = "SNS_GROWTH_HEADROOM_DIVISOR";

fn growth_policy() -> GrowthPolicy {
    let headroom_divisor = std::env::var(GROWTH_HEADROOM_DIVISOR_ENV)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&d| d >= 1)
        .unwrap_or(8);
    GrowthPolicy {
        headroom_divisor,
        min_headroom: 4096,
        max_bytes: 2_147_483_644,
        max_pending: 8,
    }
}
use std::sync::{Mutex, OnceLock};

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

#[derive(Clone, Copy)]
pub struct GpuBufferHandles {
    pub bricks: GpuBufferHandle,
    pub materials: GpuBufferHandle,
    pub indices: GpuBufferHandle,
    pub density: GpuBufferHandle,
}

pub struct Buffers {
    bricks: GrowableGpuBuffer<Brick>,
    materials: GrowableGpuBuffer<u32>,
    indices: GrowableGpuBuffer<u32>,
    density: GrowableGpuBuffer<u32>,
}

impl Default for Buffers {
    fn default() -> Self {
        let policy = growth_policy();
        Self {
            bricks: GrowableGpuBuffer::new(policy),
            materials: GrowableGpuBuffer::new(policy),
            indices: GrowableGpuBuffer::new(policy),
            density: GrowableGpuBuffer::new(policy),
        }
    }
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
        let material_word_min = MIN_CELLS * (MATERIAL_ELEMENTS_PER_CELL / MATERIALS_PER_WORD);
        let index_min = MIN_CELLS * INDEX_WORDS_PER_CELL;

        // Density buffer: pre-allocate a larger initial capacity to avoid mid-run growth spikes.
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

        self.poll_pending_growths()?;
        ensure_growable(&mut self.bricks, gpu, brick_cap.max(brick_min), "bricks")?;
        ensure_growable(
            &mut self.materials,
            gpu,
            material_word_cap.max(material_word_min),
            "materials",
        )?;
        ensure_growable(&mut self.indices, gpu, index_cap.max(index_min), "indices")?;
        ensure_growable(
            &mut self.density,
            gpu,
            density_cap.max(density_min),
            "density",
        )?;
        Ok(())
    }

    /// Drops growth-copy completions that finished on every buffer;
    /// keeps the rest pending. An errored copy surfaces once (the
    /// completion is dropped, matching the previous
    /// wait-then-propagate behavior: the buffer handle already swapped,
    /// and the caller aborts this flush — subsequent flushes upload
    /// into the new buffer whose copied prefix may be incomplete,
    /// exactly as after a failed synchronous wait).
    fn poll_pending_growths(&mut self) -> Result<(), GpuError> {
        let mut first_error = None;
        if let Err(error) = self.bricks.poll_pending() {
            first_error.get_or_insert(error);
        }
        if let Err(error) = self.materials.poll_pending() {
            first_error.get_or_insert(error);
        }
        if let Err(error) = self.indices.poll_pending() {
            first_error.get_or_insert(error);
        }
        if let Err(error) = self.density.poll_pending() {
            first_error.get_or_insert(error);
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
    pub fn handles(&self) -> Option<GpuBufferHandles> {
        Some(GpuBufferHandles {
            bricks: self.bricks.buffer()?.handle(),
            materials: self.materials.buffer()?.handle(),
            indices: self.indices.buffer()?.handle(),
            density: self.density.buffer()?.handle(),
        })
    }
    pub fn bricks(&self) -> &GpuBuffer<Brick> {
        self.bricks
            .buffer()
            .expect("brick buffer capacity was not ensured")
    }
    pub fn indices(&self) -> &GpuBuffer<u32> {
        self.indices
            .buffer()
            .expect("index buffer capacity was not ensured")
    }
    pub fn materials(&self) -> &GpuBuffer<u32> {
        self.materials
            .buffer()
            .expect("material buffer capacity was not ensured")
    }
    pub fn density(&self) -> &GpuBuffer<u32> {
        self.density
            .buffer()
            .expect("density buffer capacity was not ensured")
    }
}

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

/// Ensures a growable buffer holds `required` elements and records the
/// growth (old/new bytes) when the capacity actually changed. The
/// deferred-wait design is preserved: growth copies are tracked by the
/// growable buffer and polled at the next `ensure_capacity` instead of
/// blocking under the hub lock; exceeding `max_pending` pending copies
/// errors, aborting the flush so snapshots retry next flush.
fn ensure_growable<T>(
    buffer: &mut GrowableGpuBuffer<T>,
    gpu: &dyn GpuDevice,
    required: usize,
    kind: &'static str,
) -> Result<(), GpuError> {
    let old_cap = buffer.buffer().map_or(0, |existing| existing.capacity());
    buffer.ensure_capacity(gpu, required, true)?;
    if let Some(existing) = buffer.buffer() {
        let new_cap = existing.capacity();
        if new_cap != old_cap {
            let elem_bytes = std::mem::size_of::<T>() as u64;
            record_growth(
                kind,
                old_cap as u64 * elem_bytes,
                new_cap as u64 * elem_bytes,
            );
        }
    }
    Ok(())
}
