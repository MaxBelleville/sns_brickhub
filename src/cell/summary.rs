//! Section index: which sections hold resident cells, and what is
//! missing inside a world-space region. Owns the per-section cell lists
//! and the quadtree summary aggregates above them; region queries walk
//! the tree so proven-empty subtrees aggregate instead of enumerating.

use std::collections::{HashMap, HashSet};

use bevy_math::{IVec2, IVec3, Vec3};
use sns_helper::prelude::div_floor;

use crate::directory::CellDirectory;
use crate::modifiers::MissingRegion;

/// Flat quadtree node key: `level` 0 is one section (1x1), level L covers
/// `(1<<L)^2` sections with origin `x/z << L`. Parents are coord-halved
/// (`div_euclid(2)`), so the tree is a forest of paths up to level 31.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SummaryKey {
    level: u32,
    x: i32,
    z: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SummaryNode {
    resident: u32,
}

/// Owns CPU cell state, generation tickets, and logical residency.
///
/// Cell slots live in the CellManagerNode directory (`directory`): a hash
/// map from node coordinates to either a uniform root tile or a boxed
/// 16³ node whose slots hold resident cell slots or per-cell tiles.
/// Lookup is one hash (node coord) + one array index.
#[derive(Default)]
pub(crate) struct SummaryTree {
    /// Section summary tree over resident cells. Nodes exist along every
    /// inserted cell's ancestor path, so an absent node proves its
    /// subtree has never held a cell.
    summaries: HashMap<SummaryKey, SummaryNode>,
    /// Cells by section (x/z), maintained on insert/evict.
    section_cells: HashMap<IVec2, Vec<IVec3>>,
}

impl SummaryTree {
    /// Records a newly resident cell: joins its section list and
    /// refreshes the summary leaf + ancestors.
    pub(crate) fn note_insert(&mut self, directory: &CellDirectory, id: IVec3) {
        let section = crate::residency::section_of_cell(id);
        let in_section = self.section_cells.entry(section).or_default();
        if !in_section.contains(&id) {
            in_section.push(id);
        }
        self.refresh(directory, section);
    }

    /// Records a completed eviction: leaves its section list and
    /// refreshes the summary leaf + ancestors.
    pub(crate) fn note_evict(&mut self, directory: &CellDirectory, id: IVec3) {
        let section = crate::residency::section_of_cell(id);
        if let Some(cells) = self.section_cells.get_mut(&section) {
            cells.retain(|&c| c != id);
            if cells.is_empty() {
                self.section_cells.remove(&section);
            }
        }
        self.refresh(directory, section);
    }

    /// Resident cell ids from the section index — no slot locks.
    /// Mid-eviction cells remain listed until their eviction completes
    /// (section-list pruning), matching directory residency.
    pub(crate) fn resident_ids(&self) -> HashSet<IVec3> {
        self.section_cells
            .values()
            .flat_map(|cells| cells.iter().copied())
            .collect()
    }

    fn section_resident_count(&self, directory: &CellDirectory, section: IVec2) -> u32 {
        self.section_cells
            .get(&section)
            .map(|cells| {
                cells
                    .iter()
                    .filter(|&&id| {
                        directory
                            .slot_arc(id)
                            .is_some_and(|slot| slot.lock().is_ok_and(|s| s.get_resident()))
                    })
                    .count() as u32
            })
            .unwrap_or(0)
    }

    /// Recomputes one section's summary leaf and its ancestors. Stops early
    /// when an aggregate stops changing (ancestors above are then current).
    fn refresh(&mut self, directory: &CellDirectory, section: IVec2) {
        let mut key = SummaryKey {
            level: 0,
            x: section.x,
            z: section.y,
        };
        loop {
            let resident = if key.level == 0 {
                self.section_resident_count(directory, section)
            } else {
                let mut sum = 0u32;
                for dz in 0..2 {
                    for dx in 0..2 {
                        sum += self
                            .summaries
                            .get(&SummaryKey {
                                level: key.level - 1,
                                x: key.x * 2 + dx,
                                z: key.z * 2 + dz,
                            })
                            .map(|n| n.resident)
                            .unwrap_or(0);
                    }
                }
                sum
            };
            let changed = self
                .summaries
                .get(&key)
                .map_or(true, |n| n.resident != resident);
            self.summaries.insert(key, SummaryNode { resident });
            if !changed || key.level >= 31 {
                break;
            }
            key = SummaryKey {
                level: key.level + 1,
                x: div_floor(key.x, 2),
                z: div_floor(key.z, 2),
            };
        }
    }

    /// Resident candidate cells intersecting a world-space region, plus the
    /// missing volume (covered cells that are not resident) aggregated into
    /// regions, without enumerating the region's cell volume. Sections are
    /// visited through the summary tree: proven-empty subtrees aggregate
    /// into one missing region, resident leaves contribute their live
    /// resident cells whose y layer intersects the region. Candidates are
    /// a superset of touched cells (per-cell overlap checks in the edit
    /// remain authoritative); missing regions/count exactly cover the
    /// region's non-resident cells.
    pub(crate) fn region_query(
        &self,
        directory: &CellDirectory,
        min: Vec3,
        max: Vec3,
    ) -> (Vec<IVec3>, Vec<crate::modifiers::MissingRegion>, u64) {
        let mut candidates: Vec<IVec3> = Vec::new();
        let mut regions: Vec<MissingRegion> = Vec::new();
        let mut missing_count: u64 = 0;
        // Section range, floored: section indices for negative
        // coordinates must round toward −∞ (a truncating cast would
        // silently drop the −1 sections of a region starting at −8).
        let sx0 = (min.x / 64.0).floor() as i64;
        let sx1 = (max.x / 64.0).floor() as i64;
        let sz0 = (min.z / 64.0).floor() as i64;
        let sz1 = (max.z / 64.0).floor() as i64;
        let y0 = (min.y / 64.0).floor() as i32;
        let y1 = (max.y / 64.0).floor() as i32;

        if sx0 > sx1 || sz0 > sz1 || y0 > y1 {
            return (candidates, regions, 0);
        }

        // Roots at level 31 (the always-maintained tree top), intersected
        // with the region section range.
        let span = 1i64 << 31;
        let (rx0, rx1) = (sx0.div_euclid(span), sx1.div_euclid(span));
        let (rz0, rz1) = (sz0.div_euclid(span), sz1.div_euclid(span));

        let mut stack: Vec<SummaryKey> = Vec::new();
        for rz in (rz0..=rz1).rev() {
            for rx in (rx0..=rx1).rev() {
                stack.push(SummaryKey {
                    level: 31,
                    x: rx as i32,
                    z: rz as i32,
                });
            }
        }

        while let Some(key) = stack.pop() {
            let (b0x, b0z) = ((key.x as i64) << key.level, (key.z as i64) << key.level);
            let (b1x, b1z) = (b0x + (1i64 << key.level), b0z + (1i64 << key.level));
            if b1x <= sx0 || b0x > sx1 || b1z <= sz0 || b0z > sz1 {
                continue;
            }

            let resident = self.summaries.get(&key).map(|n| n.resident).unwrap_or(0);
            // Level-0 keys fall through to the section handling below even
            // with no residents, so tile-only sections surface their tiles.
            if resident == 0 && key.level > 0 {
                // Small intersections descend to level 0 instead of
                // aggregating, so tile-only sections (no residents, hence
                // no summary nodes) still surface their tile layers as
                // candidates at level 0. Large proven-empty subtrees keep
                // the aggregated fast path.
                let (ix0, iz0) = (b0x.max(sx0), b0z.max(sz0));
                let (ix1, iz1) = ((b1x - 1).min(sx1), (b1z - 1).min(sz1));

                let intersected_sections =
                    ((ix1 - ix0 + 1) as i128 * (iz1 - iz0 + 1) as i128).max(0);
                if key.level > 0 && intersected_sections <= 4096 {
                    for dz in [1, 0] {
                        for dx in [1, 0] {
                            stack.push(SummaryKey {
                                level: key.level - 1,
                                x: key.x * 2 + dx,
                                z: key.z * 2 + dz,
                            });
                        }
                    }
                    continue;
                }
                // Absent or proven-empty subtree: aggregate the intersection.
                let region = MissingRegion {
                    section_min: IVec2::new(ix0 as i32, iz0 as i32),
                    section_max: IVec2::new(ix1 as i32, iz1 as i32),
                    y_cell_min: y0,
                    y_cell_max: y1,
                };
                missing_count += region.cell_count();
                regions.push(region);
                continue;
            }

            if key.level == 0 {
                let section = IVec2::new(key.x, key.z);
                let mut present_layers: Vec<i32> = Vec::new();
                if let Some(cells) = self.section_cells.get(&section) {
                    for &cid in cells {
                        let resident = directory
                            .slot_arc(cid)
                            .is_some_and(|slot| slot.lock().is_ok_and(|s| s.get_resident()));
                        if resident {
                            present_layers.push(cid.y);
                            if cid.y >= y0 && cid.y <= y1 {
                                candidates.push(cid);
                            }
                        }
                    }
                }
                present_layers.sort_unstable();
                present_layers.dedup();
                // Tile layers count as present: `apply_edits` materializes
                // them on admission instead of reporting them missing.
                // The scan is bounded to short regions (the summary-tree
                // pruning exists to avoid enumerating huge volumes;
                // tile-only sections — summary resident count 0 — still
                // aggregate as missing above and are not scanned here).
                if y1 - y0 < 64 {
                    for layer in y0..=y1 {
                        if present_layers.contains(&layer) {
                            continue;
                        }
                        let cid = IVec3::new(section.x, layer, section.y);
                        if directory.tile_at(cid).is_some() {
                            present_layers.push(layer);
                            candidates.push(cid);
                        }
                    }
                    present_layers.sort_unstable();
                    present_layers.dedup();
                }
                let mut next_missing = y0;
                for &layer in &present_layers {
                    if layer < y0 || layer > y1 {
                        continue;
                    }
                    if layer > next_missing {
                        let region = MissingRegion {
                            section_min: section,
                            section_max: section,
                            y_cell_min: next_missing,
                            y_cell_max: layer - 1,
                        };
                        missing_count += region.cell_count();
                        regions.push(region);
                    }
                    next_missing = layer + 1;
                }
                if next_missing <= y1 {
                    let region = MissingRegion {
                        section_min: section,
                        section_max: section,
                        y_cell_min: next_missing,
                        y_cell_max: y1,
                    };
                    missing_count += region.cell_count();
                    regions.push(region);
                }
                continue;
            }

            // Descend, pushing in reverse so pop order is ascending (dx, dz).
            for dz in [1, 0] {
                for dx in [1, 0] {
                    stack.push(SummaryKey {
                        level: key.level - 1,
                        x: key.x * 2 + dx,
                        z: key.z * 2 + dz,
                    });
                }
            }
        }

        (candidates, regions, missing_count)
    }
}
