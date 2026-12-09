//! Procedural density sources for cell generation: SDF-shaped sources composed
//! by a [`DensityComposer`] and sampled per density corner. Sources are pure
//! functions of world position (negative = inside); the shared lattice caches
//! keep adjacent cells' border samples identical.

use crate::consts::CELL_SIZE;
use bevy_math::{IVec2, IVec3, UVec3, Vec2, Vec3};
use sns_helper::prelude::{Fbm2D, Fbm3D, NoiseSampler, NoiseSettings, SimdNoiseBackend};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

pub trait DensitySource: Send + Sync {
    fn sample(&self, world: Vec3) -> f32;
}

impl DensitySource for Box<dyn DensitySource> {
    fn sample(&self, world: Vec3) -> f32 {
        (**self).sample(world)
    }
}

/// Closures compose directly, so SDF helpers can be used inline:
/// `composer.with_source(|p| sphere(p - center, 20.0), ComposeOp::Subtract, 2.0)`.
impl<F: Fn(Vec3) -> f32 + Send + Sync> DensitySource for F {
    fn sample(&self, world: Vec3) -> f32 {
        self(world)
    }
}

/// Signed distance to a sphere centered at the origin (negative inside).
/// Compose with a captured center: `|p| sphere(p - center, radius)`.
pub fn sphere(p: Vec3, radius: f32) -> f32 {
    p.length() - radius
}

/// Signed distance to an axis-aligned box (negative inside).
pub fn box_sdf(p: Vec3, min: Vec3, max: Vec3) -> f32 {
    let half = (max - min) * 0.5;
    let q = (p - (max + min) * 0.5).abs() - half;
    q.max(Vec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0)
}

/// Stateless FBM sample. Hot paths should use [`Heightfield`] / [`NoiseCaves`]
/// instead: their shared lattice caches keep border samples identical across
/// cells and avoid re-creating the sampler per call.
pub fn noise_fbm(p: Vec3, settings: NoiseSettings, seed: i32) -> f32 {
    NoiseSampler::new(SimdNoiseBackend, settings).sample_point_vec3::<Fbm3D>(p, seed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComposeOp {
    Union,
    Subtract,
    Intersect,
}

#[derive(Clone)]
struct Layer {
    source: Arc<dyn DensitySource>,
    op: ComposeOp,
    smoothing: f32,
}

fn smooth_min(a: f32, b: f32, k: f32) -> f32 {
    if k <= 0.0 {
        return a.min(b);
    }
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
    b * (1.0 - h) + a * h - k * h * (1.0 - h)
}

fn smooth_max(a: f32, b: f32, k: f32) -> f32 {
    -smooth_min(-a, -b, k)
}

#[derive(Clone, Default)]
pub struct DensityComposer {
    layers: Vec<Layer>,
}

impl DensityComposer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(
        &mut self,
        source: impl DensitySource + 'static,
        op: ComposeOp,
        smoothing: f32,
    ) -> &mut Self {
        self.layers.push(Layer {
            source: Arc::new(source),
            op,
            smoothing,
        });
        self
    }

    pub fn with_source(
        mut self,
        source: impl DensitySource + 'static,
        op: ComposeOp,
        smoothing: f32,
    ) -> Self {
        self.push(source, op, smoothing);
        self
    }

    pub fn sample(&self, world: Vec3) -> f32 {
        let mut density = f32::INFINITY;
        for layer in &self.layers {
            let value = layer.source.sample(world);
            density = match layer.op {
                ComposeOp::Union => smooth_min(density, value, layer.smoothing),
                ComposeOp::Subtract => smooth_max(density, -value, layer.smoothing),
                ComposeOp::Intersect => smooth_max(density, value, layer.smoothing),
            };
        }
        density
    }

    pub fn sample_cell(&self, cell_origin: IVec3, corner: UVec3) -> f32 {
        self.sample(
            (cell_origin * CELL_SIZE as i32).as_vec3()
                + Vec3::new(corner.x as f32, corner.y as f32, corner.z as f32),
        )
    }
}

#[derive(Clone)]
pub struct Heightfield {
    sampler: Arc<NoiseSampler<SimdNoiseBackend>>,
    seed: i32,
    scale: f32,
    base: f32,
    step: f32,
    cache: Arc<Mutex<HashMap<IVec2, f32>>>,
}

impl Heightfield {
    pub fn new(
        settings: NoiseSettings,
        seed: i32,
        scale: f32,
        base: f32,
        lattice_step: u32,
    ) -> Self {
        Self {
            sampler: Arc::new(NoiseSampler::new(SimdNoiseBackend, settings)),
            seed,
            scale,
            base,
            step: lattice_step.max(1) as f32,
            cache: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    fn lattice(&self, x: i32, z: i32) -> f32 {
        let mut cache = self.cache.lock().expect("height lattice cache poisoned");
        *cache.entry(IVec2::new(x, z)).or_insert_with(|| {
            let raw = self.sampler.sample_point_vec2::<Fbm2D>(
                Vec2::new(x as f32 * self.step, z as f32 * self.step),
                self.seed,
            );
            self.base + raw * self.scale
        })
    }

    pub fn height_at(&self, world_x: f32, world_z: f32) -> f32 {
        let lx = world_x / self.step;
        let lz = world_z / self.step;
        let ix = lx.floor() as i32;
        let iz = lz.floor() as i32;
        let fx = lx - ix as f32;
        let fz = lz - iz as f32;
        let h00 = self.lattice(ix, iz);
        let h10 = self.lattice(ix + 1, iz);
        let h01 = self.lattice(ix, iz + 1);
        let h11 = self.lattice(ix + 1, iz + 1);
        h00 * (1.0 - fx) * (1.0 - fz)
            + h10 * fx * (1.0 - fz)
            + h01 * (1.0 - fx) * fz
            + h11 * fx * fz
    }
}

impl DensitySource for Heightfield {
    fn sample(&self, world: Vec3) -> f32 {
        world.y - self.height_at(world.x, world.z)
    }
}

#[derive(Clone)]
pub struct CellHeightfield {
    #[allow(dead_code)]
    field: Heightfield,
    origin: IVec3,
    side: usize,
    step: f32,
    heights: Vec<f32>,
    min_height: f32,
    max_height: f32,
}

impl CellHeightfield {
    pub fn new(field: Heightfield, origin: IVec3) -> Self {
        let step_i = field.step.max(1.0) as usize;
        let side = CELL_SIZE / step_i + 1;
        let (base_x, base_z) = (
            origin.x * CELL_SIZE as i32 / step_i as i32,
            origin.z * CELL_SIZE as i32 / step_i as i32,
        );
        let mut cache = field.cache.lock().expect("height lattice cache poisoned");
        let mut heights = Vec::with_capacity(side * side);
        for iz in 0..side {
            for ix in 0..side {
                let lattice = IVec2::new(base_x + ix as i32, base_z + iz as i32);
                heights.push(*cache.entry(lattice).or_insert_with(|| {
                    let raw = field.sampler.sample_point_vec2::<Fbm2D>(
                        Vec2::new(lattice.x as f32 * field.step, lattice.y as f32 * field.step),
                        field.seed,
                    );
                    field.base + raw * field.scale
                }));
            }
        }
        drop(cache);
        let step = field.step;
        let mut min_height = f32::INFINITY;
        let mut max_height = f32::NEG_INFINITY;
        for h in &heights {
            min_height = min_height.min(*h);
            max_height = max_height.max(*h);
        }
        Self {
            field,
            origin,
            side,
            step,
            heights,
            min_height,
            max_height,
        }
    }

    /// Minimum lattice height over this cell's footprint (margin bound used
    /// by `sample`'s early-outs).
    pub fn min_height(&self) -> f32 {
        self.min_height
    }

    /// Maximum lattice height over this cell's footprint.
    pub fn max_height(&self) -> f32 {
        self.max_height
    }

    pub fn height_at_local(&self, local_x: f32, local_z: f32) -> f32 {
        let lx = local_x / self.step;
        let lz = local_z / self.step;
        let last = self.side - 1;
        let ix = (lx.floor() as usize).min(last);
        let iz = (lz.floor() as usize).min(last);
        let fx = (lx - ix as f32).clamp(0.0, 1.0);
        let fz = (lz - iz as f32).clamp(0.0, 1.0);
        let ix1 = (ix + 1).min(last);
        let iz1 = (iz + 1).min(last);
        let idx = |x: usize, z: usize| self.heights[z * self.side + x];
        let h00 = idx(ix, iz);
        let h10 = idx(ix1, iz);
        let h01 = idx(ix, iz1);
        let h11 = idx(ix1, iz1);
        h00 * (1.0 - fx) * (1.0 - fz)
            + h10 * fx * (1.0 - fz)
            + h01 * (1.0 - fx) * fz
            + h11 * fx * fz
    }

    /// Exact min/max of `height_at_local` over a brick's footprint (raw
    /// brick coord, cell-local voxel space), including a one-lattice-cell
    /// margin. Bilinear extrema occur at lattice vertices, so scanning the
    /// covering lattice points (plus margin) bounds every interpolated
    /// height in the footprint. Used for conservative generation skipping:
    /// a brick whose top corner is below `min` (above `max`) is provably
    /// inside (outside) the surface at every corner.
    pub fn footprint_height_range(&self, brick_raw: UVec3) -> (f32, f32) {
        let step = self.step;
        let x0 = (brick_raw.x * 8) as f32;
        let x1 = x0 + 8.0;
        let z0 = (brick_raw.z * 8) as f32;
        let z1 = z0 + 8.0;
        let hi = self.side as i32 - 1;
        let ix_lo = (((x0 - step) / step).floor() as i32).clamp(0, hi);
        let ix_hi = (((x1 + step) / step).ceil() as i32).clamp(0, hi);
        let iz_lo = (((z0 - step) / step).floor() as i32).clamp(0, hi);
        let iz_hi = (((z1 + step) / step).ceil() as i32).clamp(0, hi);
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        for iz in iz_lo..=iz_hi {
            for ix in ix_lo..=ix_hi {
                let h = self.heights[iz as usize * self.side + ix as usize];
                min = min.min(h);
                max = max.max(h);
            }
        }
        (min, max)
    }
}

impl DensitySource for CellHeightfield {
    fn sample(&self, world: Vec3) -> f32 {
        const MARGIN: f32 = 1.0;
        if world.y > self.max_height + MARGIN {
            return (world.y - self.max_height).max(crate::consts::DENSITY_UNSET * 0.5);
        }
        if world.y < self.min_height - MARGIN {
            return (world.y - self.min_height).min(-1.0);
        }
        let local = world - (self.origin * CELL_SIZE as i32).as_vec3();
        world.y - self.height_at_local(local.x, local.z)
    }
}

#[derive(Clone)]
pub struct NoiseCaves {
    sampler: Arc<NoiseSampler<SimdNoiseBackend>>,
    seed: i32,
    threshold: f32,
    step: f32,
    cache: Arc<Mutex<HashMap<IVec3, f32>>>,
}

impl NoiseCaves {
    pub fn new(settings: NoiseSettings, seed: i32, threshold: f32, lattice_step: u32) -> Self {
        Self {
            sampler: Arc::new(NoiseSampler::new(SimdNoiseBackend, settings)),
            seed,
            threshold,
            step: lattice_step.max(1) as f32,
            cache: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    fn lattice(&self, cell: IVec3) -> f32 {
        let mut cache = self.cache.lock().expect("cave lattice cache poisoned");
        *cache.entry(cell).or_insert_with(|| {
            self.sampler
                .sample_point_vec3::<Fbm3D>(cell.as_vec3() * self.step, self.seed)
        })
    }

    pub fn noise_at(&self, world: Vec3) -> f32 {
        let p = world / self.step;
        let base = IVec3::new(p.x.floor() as i32, p.y.floor() as i32, p.z.floor() as i32);
        let f = p - base.as_vec3();
        let mut value = 0.0;
        for dz in 0..2 {
            for dy in 0..2 {
                for dx in 0..2 {
                    let corner = base + IVec3::new(dx, dy, dz);
                    let wx = if dx == 0 { 1.0 - f.x } else { f.x };
                    let wy = if dy == 0 { 1.0 - f.y } else { f.y };
                    let wz = if dz == 0 { 1.0 - f.z } else { f.z };
                    value += self.lattice(corner) * wx * wy * wz;
                }
            }
        }
        value
    }
}

impl DensitySource for NoiseCaves {
    fn sample(&self, world: Vec3) -> f32 {
        self.noise_at(world) - self.threshold
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cell::BrickHubCell;
    use crate::consts::MaterialID;
    use crate::cpu::density::DensityClassifyOptions;

    const SEED: i32 = 1122;
    const ISOLEVEL: f32 = 0.0;
    const BRICK_MESH_FLAG: u32 = 1;

    fn base_heightfield() -> Heightfield {
        Heightfield::new(
            NoiseSettings::new(0.05, 2, 0.5, 2.0),
            SEED,
            31.5 * 12.0,
            20.0,
            2,
        )
    }

    fn build_cell(composer: &DensityComposer, origin: IVec3) -> BrickHubCell {
        let mut cell = BrickHubCell::default();
        cell.from_density(
            |corner| composer.sample_cell(origin, corner),
            MaterialID::default(),
            DensityClassifyOptions::with_partial_brick_flag(ISOLEVEL, BRICK_MESH_FLAG),
        );
        cell
    }

    #[test]
    fn density_is_world_space_across_cell_border() {
        let composer =
            DensityComposer::new().with_source(base_heightfield(), ComposeOp::Union, 0.0);
        let left = composer.sample_cell(IVec3::ZERO, UVec3::new(CELL_SIZE as u32, 0, 0));
        let right = composer.sample_cell(IVec3::X, UVec3::ZERO);
        assert_eq!(left, right, "cell-border density must be identical");
    }

    #[test]
    fn vertical_layers_sample_different_world_heights() {
        let composer =
            DensityComposer::new().with_source(base_heightfield(), ComposeOp::Union, 0.0);
        let corner = UVec3::new(8, 0, 8);
        let low = composer.sample_cell(IVec3::ZERO, corner);
        let high = composer.sample_cell(IVec3::Y, corner);
        assert_eq!(high - low, CELL_SIZE as f32);
    }

    #[test]
    fn closure_sdf_subtraction_carves_a_cave() {
        let center = Vec3::new(96.0, 18.0, 96.0);
        let base = DensityComposer::new().with_source(base_heightfield(), ComposeOp::Union, 0.0);
        let carved =
            base.clone()
                .with_source(move |p| sphere(p - center, 20.0), ComposeOp::Subtract, 2.0);
        assert!(base.sample(center) < ISOLEVEL);
        assert!(carved.sample(center) > ISOLEVEL);
    }

    #[test]
    fn box_sdf_is_negative_inside() {
        let min = Vec3::new(10.0, 10.0, 10.0);
        let max = Vec3::new(20.0, 20.0, 20.0);
        assert!(box_sdf(Vec3::new(15.0, 15.0, 15.0), min, max) < 0.0);
        assert!(box_sdf(Vec3::new(25.0, 15.0, 15.0), min, max) > 0.0);
        assert_eq!(box_sdf(Vec3::new(20.0, 15.0, 15.0), min, max), 0.0);
    }

    #[test]
    fn density_and_brick_counts_are_stable() {
        let composer =
            DensityComposer::new().with_source(base_heightfield(), ComposeOp::Union, 0.0);
        let origin = IVec3::new(1, 0, 1);
        let a = build_cell(&composer, origin).snapshot();
        let b = build_cell(&composer, origin).snapshot();
        assert_eq!(a.density_words.len(), b.density_words.len());
        assert_eq!(a.brick_words.len(), b.brick_words.len());
        assert_eq!(a.index_words, b.index_words);
    }
}
