use crate::cell::BrickHubCell;
use crate::sources::DensityComposer;
use crate::consts::{CellID, INDEX_WORDS_PER_CELL, MaterialID};
use crate::cpu::density::DensityClassifyOptions;
use crate::prelude::{CellSnapshot, SectionId};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

const MAGIC: u32 = 0x5445_5243; // "TERC"
// Bumped for the 3D cell key and for changes to density composition/editing.
const FORMAT_VERSION: u32 = 5; // bit 15 of packed materials now reserves the per-voxel mesh flag
/// Bump whenever the post-hoc density edit pipeline changes so cached snapshots
/// produced by an older sequence of passes cannot be hydrated.
const EDIT_PIPELINE_VERSION: u32 = 1;
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// World seed used for terrain noise and as part of the cache key.
pub const WORLD_SEED: u32 = 1122;

pub fn enabled() -> bool {
    std::env::var("SNS_TERRAIN_CACHE").as_deref() != Ok("0")
}

pub fn cache_version_dir() -> PathBuf {
    directory()
        .join(WORLD_SEED.to_string())
        .join(FORMAT_VERSION.to_string())
        .join(EDIT_PIPELINE_VERSION.to_string())
}

fn directory() -> PathBuf {
    std::env::var("SNS_TERRAIN_CACHE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("target/terrain_cache"))
}

fn path(directory: &PathBuf, seed: u32, flag: u32, x: i32, y: i32, z: i32) -> PathBuf {
    directory
        .join(seed.to_string())
        .join(FORMAT_VERSION.to_string())
        .join(EDIT_PIPELINE_VERSION.to_string())
        .join(shard_dir(x, z))
        .join(format!("{x}_{y}_{z}_{flag}.bin"))
}

/// Cache files shard into two levels of subdirectories keyed by the section
/// coordinate mod 32, so one section's files always land in one directory and
/// no single directory ever holds tens of thousands of entries.
fn shard_dir(x: i32, z: i32) -> PathBuf {
    PathBuf::from((x.rem_euclid(SHARD_MODULUS)).to_string())
        .join((z.rem_euclid(SHARD_MODULUS)).to_string())
}

const SHARD_MODULUS: i32 = 32;

/// The pre-sharding layout wrote cell files directly into the version
/// directory. Those files are unreachable through the sharded paths, so the
/// first scan after this change deletes them (once per process). Runs on the
/// background cache-scan thread.
fn delete_legacy_flat_cache(dir: &Path) {
    static REMOVED: AtomicBool = AtomicBool::new(false);
    if REMOVED.swap(true, Ordering::Relaxed) {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut removed = 0usize;
    for entry in entries.flatten() {
        let file = entry.path();
        if file.is_file()
            && file.extension().is_some_and(|ext| ext == "bin")
            && std::fs::remove_file(&file).is_ok()
        {
            removed += 1;
        }
    }
    if removed > 0 {
        eprintln!("deleted {removed} legacy flat terrain-cache files");
    }
}

pub fn cached_sections() -> Vec<SectionId> {
    if !enabled() {
        return Vec::new();
    }
    let dir = directory()
        .join(WORLD_SEED.to_string())
        .join(FORMAT_VERSION.to_string())
        .join(EDIT_PIPELINE_VERSION.to_string());
    delete_legacy_flat_cache(&dir);
    enumerate_sections_in(&dir)
}

fn enumerate_sections_in(dir: &PathBuf) -> Vec<SectionId> {
    let mut sections = Vec::new();
    let mut seen = HashSet::new();
    for ax in 0..SHARD_MODULUS {
        for az in 0..SHARD_MODULUS {
            let shard = dir.join(ax.to_string()).join(az.to_string());
            let Ok(entries) = std::fs::read_dir(&shard) else {
                continue;
            };
            for entry in entries.flatten() {
                let name = entry.file_name();
                let Some(name) = name.to_str() else {
                    continue;
                };
                if let Some((x, _y, z)) = parse_cell_file_name(name) {
                    let section = SectionId::new(x, z);
                    if seen.insert(section) {
                        sections.push(section);
                    }
                }
            }
        }
    }
    sections.sort_unstable_by_key(|section| (section.x, section.y));
    sections
}

fn parse_cell_file_name(name: &str) -> Option<(i32, i32, i32)> {
    let stem = name.strip_suffix(".bin")?;
    let parts: Vec<&str> = stem.split('_').collect();
    let [x, y, z, flag] = parts.as_slice() else {
        return None;
    };
    // The flag is a u32 written by `save_in`; reject negative or non-numeric.
    flag.parse::<u32>().ok()?;
    Some((x.parse().ok()?, y.parse().ok()?, z.parse().ok()?))
}

fn push_u32(bytes: &mut Vec<u8>, value: u32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn read_u32(bytes: &[u8], cursor: &mut usize) -> Option<u32> {
    let chunk = bytes.get(*cursor..*cursor + 4)?;
    *cursor += 4;
    Some(u32::from_le_bytes(chunk.try_into().ok()?))
}

fn read_words(bytes: &[u8], cursor: &mut usize, count: usize) -> Option<Vec<u32>> {
    let byte_count = count.checked_mul(4)?;
    let chunk = bytes.get(*cursor..*cursor + byte_count)?;
    *cursor += byte_count;
    Some(
        chunk
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect(),
    )
}

pub fn load(seed: u32, flag: u32, x: i32, y: i32, z: i32) -> Option<CellSnapshot> {
    if !enabled() {
        return None;
    }
    load_in(&directory(), seed, flag, x, y, z)
}

fn load_in(
    directory: &PathBuf,
    seed: u32,
    flag: u32,
    x: i32,
    y: i32,
    z: i32,
) -> Option<CellSnapshot> {
    let bytes = std::fs::read(path(directory, seed, flag, x, y, z)).ok()?;
    let mut cursor = 0usize;
    if read_u32(&bytes, &mut cursor)? != MAGIC
        || read_u32(&bytes, &mut cursor)? != FORMAT_VERSION
        || read_u32(&bytes, &mut cursor)? != seed
        || read_u32(&bytes, &mut cursor)? != flag
        || read_u32(&bytes, &mut cursor)? != x as u32
        || read_u32(&bytes, &mut cursor)? != y as u32
        || read_u32(&bytes, &mut cursor)? != z as u32
    {
        return None;
    }
    let material = read_u32(&bytes, &mut cursor)? as u16;
    let density_len = read_u32(&bytes, &mut cursor)? as usize;
    let index_len = read_u32(&bytes, &mut cursor)? as usize;
    let brick_len = read_u32(&bytes, &mut cursor)? as usize;
    if density_len == 0 || index_len != INDEX_WORDS_PER_CELL || brick_len % 20 != 0 {
        return None;
    }
    let snapshot = CellSnapshot {
        density_words: read_words(&bytes, &mut cursor, density_len)?,
        index_words: read_words(&bytes, &mut cursor, index_len)?,
        brick_words: read_words(&bytes, &mut cursor, brick_len)?,
        material,
    };
    if cursor != bytes.len() {
        return None;
    }
    HITS.fetch_add(1, Ordering::Relaxed);
    static ANNOUNCED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !ANNOUNCED.swap(true, Ordering::Relaxed) {
        eprintln!("terrain disk cache hit; hydrating cached cells");
    }
    Some(snapshot)
}

pub fn save(seed: u32, flag: u32, x: i32, y: i32, z: i32, snapshot: &CellSnapshot) {
    if !enabled() {
        return;
    }
    save_in(&directory(), seed, flag, x, y, z, snapshot);
}

fn save_in(
    directory: &PathBuf,
    seed: u32,
    flag: u32,
    x: i32,
    y: i32,
    z: i32,
    snapshot: &CellSnapshot,
) {
    let file = path(directory, seed, flag, x, y, z);
    if let Some(parent) = file.parent() {
        if std::fs::create_dir_all(parent).is_err() {
            return;
        }
    }
    let mut bytes = Vec::with_capacity(
        32 + (snapshot.density_words.len()
            + snapshot.index_words.len()
            + snapshot.brick_words.len())
            * 4,
    );
    push_u32(&mut bytes, MAGIC);
    push_u32(&mut bytes, FORMAT_VERSION);
    push_u32(&mut bytes, seed);
    push_u32(&mut bytes, flag);
    push_u32(&mut bytes, x as u32);
    push_u32(&mut bytes, y as u32);
    push_u32(&mut bytes, z as u32);
    push_u32(&mut bytes, snapshot.material as u32);
    push_u32(&mut bytes, snapshot.density_words.len() as u32);
    push_u32(&mut bytes, snapshot.index_words.len() as u32);
    push_u32(&mut bytes, snapshot.brick_words.len() as u32);
    for word in snapshot
        .density_words
        .iter()
        .chain(&snapshot.index_words)
        .chain(&snapshot.brick_words)
    {
        push_u32(&mut bytes, *word);
    }
    if std::fs::write(file, bytes).is_ok() {
        MISSES.fetch_add(1, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CellGenTiming {
    pub load_ms: f32,
    pub fill_ms: f32,
    pub classify_ms: f32,
    pub save_ms: f32,
    pub total_ms: f32,
}

pub fn generate_or_load_cell_timed(
    seed: u32,
    cell_id: CellID,
    composer: &DensityComposer,
    material: MaterialID,
    options: DensityClassifyOptions,
) -> (BrickHubCell, CellGenTiming) {
    let started = Instant::now();
    let mut timing = CellGenTiming::default();

    let flag = options.partial_brick_flag.unwrap_or(0);

    let phase = Instant::now();
    if let Some(snapshot) = load(seed, flag, cell_id.x, cell_id.y, cell_id.z) {
        let cell = BrickHubCell::from_snapshot(&snapshot);
        timing.load_ms = phase.elapsed().as_secs_f32() * 1000.0;
        timing.total_ms = started.elapsed().as_secs_f32() * 1000.0;
        return (cell, timing);
    }
    timing.load_ms = phase.elapsed().as_secs_f32() * 1000.0;

    let mut cell = BrickHubCell::default();
    let phase = Instant::now();
    cell.fill_density(|corner| composer.sample_cell(cell_id, corner));
    timing.fill_ms = phase.elapsed().as_secs_f32() * 1000.0;

    let phase = Instant::now();
    cell.classify_from_density(material, options);
    timing.classify_ms = phase.elapsed().as_secs_f32() * 1000.0;

    let phase = Instant::now();
    save(
        seed,
        flag,
        cell_id.x,
        cell_id.y,
        cell_id.z,
        &cell.snapshot(),
    );
    timing.save_ms = phase.elapsed().as_secs_f32() * 1000.0;
    timing.total_ms = started.elapsed().as_secs_f32() * 1000.0;
    (cell, timing)
}

pub fn generate_or_load_cell(
    seed: u32,
    cell_id: CellID,
    composer: &DensityComposer,
    material: MaterialID,
    options: DensityClassifyOptions,
) -> BrickHubCell {
    generate_or_load_cell_timed(seed, cell_id, composer, material, options).0
}
