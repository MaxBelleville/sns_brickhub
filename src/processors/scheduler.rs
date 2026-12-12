use super::{allocators, device};
use sns_helper::prelude::{
    BatchUploadBuilder, GpuBuffer, GpuCompletion, GpuDevice, GpuError, InFlightTracker, Range,
    UploadRange, coalesce_upload_ranges,
};
use std::collections::HashSet;

use super::uploads::CellUploadSnapshot;
use crate::{
    CellKey, CellStore, IVec3,
    cell::delta::StorageType,
    consts::MATERIALS_PER_WORD,
    error::{MigrationError, MigrationResolveError},
};

#[derive(Default)]
pub struct DeviceScheduler {
    migration_queue: Vec<GpuMigrationTask>,
    resolved_migrations: Vec<ResolvedMigration>,
    /// Sequence-numbered in-flight submissions (sns_helper tracker:
    /// newest-first prune, errors retained for `cell_is_idle`).
    in_flight: InFlightTracker<CellKey>,
}

#[derive(Clone, Copy)]
pub(crate) struct GpuMigrationTask {
    pub id: IVec3,
    pub key: CellKey,
    pub old_alloc: allocators::CellAllocation,
    pub new_alloc: allocators::CellAllocation,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct BufferCopy {
    pub src_offset: usize,
    pub dst_offset: usize,
    pub len: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ResolvedMigration {
    pub id: IVec3,
    pub key: CellKey,
    pub bricks: BufferCopy,
    /// Word offsets (two packed 16-bit references per u32 word).
    pub materials: BufferCopy,
    pub indices: BufferCopy,
    pub density: BufferCopy,
}

/// Collected delta-upload payloads are `UploadRange<T, HashSet<CellKey>>`
/// (meta = contributing cells, unioned on coalesce so eviction idle
/// checks still cover every cell a merged upload touches).

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MigrationBuffer {
    Bricks,
    Materials,
    Indices,
    Density,
}

impl DeviceScheduler {
    fn push_in_flight(&mut self, cells: HashSet<CellKey>, completion: Box<dyn GpuCompletion>) {
        self.in_flight.push(cells, completion);
    }

    pub fn register_gpu_use(&mut self, cells: &[CellKey], completion: Box<dyn GpuCompletion>) {
        self.push_in_flight(cells.iter().copied().collect(), completion);
    }

    /// Drops completed in-flight entries (tracker semantics: newest-first
    /// probe, head-prefix prune, retain errors). Called per flush so the
    /// list stays proportional to *unfinished* GPU work.
    pub fn prune_completed(&mut self) {
        self.in_flight.prune_completed();
    }

    pub fn cell_is_idle(&mut self, key: CellKey) -> Result<bool, GpuError> {
        self.in_flight.is_key_idle(&key)
    }

    pub fn cancel_cell_migrations(&mut self, key: CellKey) {
        self.migration_queue.retain(|task| task.key != key);
        self.resolved_migrations.retain(|task| task.key != key);
    }

    pub fn execute_delta_uploads(
        &mut self,
        snapshots: &[CellUploadSnapshot],
        cells: &CellStore,
        buffers: &device::Buffers,
        gpu: &dyn GpuDevice,
    ) -> Result<(), GpuError> {
        let _span = tracing::info_span!("execute_delta_uploads").entered();

        // Collect payloads per buffer first, then coalesce adjacent destination
        // ranges. All merged ranges across all buffers go into one batched device
        // upload: the backend does a single staging write and one submit per flush
        // instead of a lock + write_buffer + fence callback per range.
        let mut brick_uploads: Vec<UploadRange<crate::brickmap::brick::Brick, HashSet<CellKey>>> =
            Vec::new();
        let mut material_uploads: Vec<UploadRange<u32, HashSet<CellKey>>> = Vec::new();
        let mut index_uploads: Vec<UploadRange<u32, HashSet<CellKey>>> = Vec::new();
        let mut density_uploads: Vec<UploadRange<u32, HashSet<CellKey>>> = Vec::new();

        {
            let _collect_span = tracing::info_span!("execute_collect").entered();
            for snapshot in snapshots {
                let Some(slot) = cells.get_slot(snapshot.id) else {
                    continue;
                };
                let cell_state = match slot.lock() {
                    Ok(s) => s,
                    Err(_) => continue,
                };
                let cell = cell_state.cell_ref();
                for range in &snapshot.ranges {
                    let dest = range.destination;
                    let rng = Range::new(range.from, range.to);
                    let keys = std::iter::once(snapshot.key).collect();
                    match range.storage {
                        StorageType::Brick => {
                            brick_uploads.push(UploadRange {
                                dest,
                                data: cell.map().get_brick(rng).to_vec(),
                                meta: keys,
                            });
                        }
                        // `dest` is a word index (two packed 16-bit references per u32 word); element dest already covered.
                        StorageType::Material => {
                            material_uploads.push(UploadRange {
                                dest,
                                data: cell
                                    .map()
                                    .get_material_words(Range::new(range.from, range.to)),
                                meta: keys,
                            });
                        }
                        StorageType::Indices => {
                            index_uploads.push(UploadRange {
                                dest,
                                data: cell.map().get_indices(rng).to_vec(),
                                meta: keys,
                            });
                        }
                        StorageType::Density => {
                            density_uploads.push(UploadRange {
                                dest,
                                data: cell
                                    .map()
                                    .density()
                                    .word_slice(range.from, range.to)
                                    .to_vec(),
                                meta: keys,
                            });
                        }
                    }
                }
            }
        }

        let _submit_span = tracing::info_span!("execute_batch_submit").entered();
        let union_keys = |meta: &mut HashSet<CellKey>, other: &HashSet<CellKey>| {
            meta.extend(other.iter().copied());
        };
        let brick_uploads = coalesce_upload_ranges(brick_uploads, union_keys);
        let material_uploads = coalesce_upload_ranges(material_uploads, union_keys);
        let index_uploads = coalesce_upload_ranges(index_uploads, union_keys);
        let density_uploads = coalesce_upload_ranges(density_uploads, union_keys);

        let mut builder = BatchUploadBuilder::new();
        let mut batch_cells = HashSet::new();

        macro_rules! add_to_batch {
            ($uploads:expr, $buffer:expr) => {
                for upload in &$uploads {
                    batch_cells.extend(upload.meta.iter().copied());
                    builder.push($buffer, upload.dest, &upload.data)?;
                }
            };
        }
        add_to_batch!(brick_uploads, buffers.bricks());
        add_to_batch!(material_uploads, buffers.materials());
        add_to_batch!(index_uploads, buffers.indices());
        add_to_batch!(density_uploads, buffers.density());

        if builder.is_empty() {
            return Ok(());
        }

        let token = builder.submit(gpu)?;
        self.push_in_flight(batch_cells, token);
        Ok(())
    }

    pub fn enqueue_migration_for_key(
        &mut self,
        reservation: &allocators::CompactionReservation,
        key: CellKey,
    ) {
        self.migration_queue.push(GpuMigrationTask {
            id: reservation.id(),
            key,
            old_alloc: reservation.old(),
            new_alloc: reservation.new(),
        });
    }

    pub fn resolve_migrations(&mut self) -> Result<(), MigrationResolveError> {
        let resolved: Vec<_> = self
            .migration_queue
            .iter()
            .copied()
            .map(GpuMigrationTask::resolve)
            .collect::<Result<_, _>>()?;
        self.migration_queue.clear();
        self.resolved_migrations.extend(resolved);
        Ok(())
    }

    pub fn submit_migrations(
        &mut self,
        buffers: &device::Buffers,
        gpu: &dyn GpuDevice,
    ) -> Result<Vec<Box<dyn GpuCompletion>>, MigrationError> {
        let mut completions: Vec<Box<dyn GpuCompletion>> = Vec::new();
        let mut submission_error = None;
        let mut any_submitted = false;

        for migration in &self.resolved_migrations {
            if submission_error.is_some() {
                break;
            }

            if let Err(submit) = submit_copy(
                gpu,
                buffers.bricks(),
                migration.bricks,
                &mut completions,
                &mut any_submitted,
            ) {
                submission_error = Some(submit);
                break;
            }

            if let Err(submit) = submit_copy(
                gpu,
                buffers.materials(),
                migration.materials,
                &mut completions,
                &mut any_submitted,
            ) {
                submission_error = Some(submit);
                break;
            }

            if let Err(submit) = submit_copy(
                gpu,
                buffers.indices(),
                migration.indices,
                &mut completions,
                &mut any_submitted,
            ) {
                submission_error = Some(submit);
                break;
            }

            if let Err(submit) = submit_copy(
                gpu,
                buffers.density(),
                migration.density,
                &mut completions,
                &mut any_submitted,
            ) {
                submission_error = Some(submit);
                break;
            }
        }
        if let Some(error) = submission_error {
            self.resolved_migrations.clear();
            return Err(MigrationError {
                error,
                destination_uncertain: any_submitted,
            });
        }
        self.resolved_migrations.clear();
        Ok(completions)
    }
}

impl GpuMigrationTask {
    pub fn resolve(self) -> Result<ResolvedMigration, MigrationResolveError> {
        self.validate_alloc(
            self.old_alloc.get_brick().count(),
            self.new_alloc.get_brick().count(),
            MigrationBuffer::Bricks,
        )?;

        self.validate_alloc(
            self.old_alloc.get_index().count(),
            self.new_alloc.get_index().count(),
            MigrationBuffer::Indices,
        )?;

        self.validate_alloc(
            self.old_alloc.get_material().count(),
            self.new_alloc.get_material().count(),
            MigrationBuffer::Materials,
        )?;

        self.validate_alloc(
            self.old_alloc.get_density().count(),
            self.new_alloc.get_density().count(),
            MigrationBuffer::Density,
        )?;

        Ok(ResolvedMigration {
            id: self.id,
            key: self.key,
            bricks: BufferCopy {
                src_offset: self.old_alloc.get_brick().base(),
                dst_offset: self.new_alloc.get_brick().base(),
                len: self.old_alloc.get_brick().count(),
            },
            // Material reservations hold whole cells of 16-bit elements, so
            // the word conversion is an exact halving.
            materials: BufferCopy {
                src_offset: self.old_alloc.get_material().base() / MATERIALS_PER_WORD,
                dst_offset: self.new_alloc.get_material().base() / MATERIALS_PER_WORD,
                len: self.old_alloc.get_material().count() / MATERIALS_PER_WORD,
            },
            indices: BufferCopy {
                src_offset: self.old_alloc.get_index().base(),
                dst_offset: self.new_alloc.get_index().base(),
                len: self.old_alloc.get_index().count(),
            },
            density: BufferCopy {
                src_offset: self.old_alloc.get_density().base(),
                dst_offset: self.new_alloc.get_density().base(),
                len: self.old_alloc.get_density().count(),
            },
        })
    }

    fn validate_alloc(
        &self,
        old_count: usize,
        new_count: usize,
        buffer: MigrationBuffer,
    ) -> Result<(), MigrationResolveError> {
        // Compaction keeps counts equal; variable-size growth only enlarges
        // brick/material ranges. The copy length is the old count, so the
        // new territory is left for the uploads that triggered the growth.
        if new_count < old_count {
            return Err(MigrationResolveError {
                id: self.id,
                key: self.key,
                buffer,
                old_count,
                new_count,
            });
        } else {
            Ok(())
        }
    }
}

/// Submits one migration copy, skipping no-ops (zero-length or identity
/// copies — the latter arise on growth reservations carrying old
/// index/density ranges over unchanged, and the device layer rejects
/// copying a range onto itself). `copy_range_or_noop` returns `None`
/// for those without submitting.
fn submit_copy<T>(
    gpu: &dyn GpuDevice,
    buffer: &GpuBuffer<T>,
    copy: BufferCopy,
    completions: &mut Vec<Box<dyn GpuCompletion>>,
    any_submitted: &mut bool,
) -> Result<(), GpuError> {
    match buffer.copy_range_or_noop(gpu, copy.src_offset, copy.dst_offset, copy.len)? {
        Some(token) => {
            *any_submitted = true;
            completions.push(token);
        }
        None => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consts::VOXELS_PER_BRICK;
    use crate::processors::allocators::DeviceAllocator;

    #[test]
    fn materials_only_growth_resolves_to_identity_index_copy() {
        // Regression: coarse→full regen growth enlarges only materials;
        // reserve_growth carries the old index range into the new
        // allocation, and submitting that identity copy failed the
        // whole flush with OverlappingCopy on every retry.
        let mut alloc = DeviceAllocator::default();
        let cell = alloc.admit_cell(IVec3::ZERO, 0, false, 64, 2 * VOXELS_PER_BRICK);
        let bricks = cell.get_brick().count();
        let materials = cell.get_material().count();
        let reservation = alloc
            .reserve_growth(IVec3::ZERO, bricks, materials + 4 * VOXELS_PER_BRICK)
            .expect("materials-only growth reserves");

        let task = GpuMigrationTask {
            id: IVec3::ZERO,
            key: crate::cell::CellKey {
                id: IVec3::ZERO,
                generation: 1,
            },
            old_alloc: reservation.old(),
            new_alloc: reservation.new(),
        };
        let resolved = task.resolve().expect("migration resolves");

        // Index (and density) ranges carry over unchanged: identity
        // copies that submit_copy must skip via copy_range_or_noop.
        assert_eq!(resolved.indices.src_offset, resolved.indices.dst_offset);
        assert_eq!(resolved.density.src_offset, resolved.density.dst_offset);
        // Brick/material ranges are freshly allocated: real copies.
        assert_ne!(resolved.bricks.src_offset, resolved.bricks.dst_offset);
        assert!(resolved.bricks.len > 0);
        assert_ne!(resolved.materials.src_offset, resolved.materials.dst_offset);
        assert!(resolved.materials.len > 0);
    }

    struct StubCompletion {
        complete: std::sync::Arc<std::sync::atomic::AtomicBool>,
    }

    impl GpuCompletion for StubCompletion {
        fn is_complete(&self) -> Result<bool, GpuError> {
            Ok(self.complete.load(std::sync::atomic::Ordering::SeqCst))
        }

        fn wait(&self) -> Result<(), GpuError> {
            Ok(())
        }
    }

    #[test]
    fn coalesce_merges_only_exactly_adjacent_ranges() {
        let key = |generation: u64| crate::cell::CellKey {
            id: IVec3::ZERO,
            generation,
        };
        let copy = |generation: u64, dest: usize, data: Vec<u32>| UploadRange {
            dest,
            data,
            meta: std::iter::once(key(generation)).collect(),
        };
        // Deliberately unsorted. Sorted by dest: 10..13, 12..13
        // (overlaps the first range's tail — must not merge into it),
        // 13..15 (exactly adjacent to the 12..13 piece — merges with
        // it, keys unioned, final bytes still correct in upload
        // order), 20..21 (gap — separate).
        let coalesced = coalesce_upload_ranges(
            vec![
                copy(3, 20, vec![9]),
                copy(1, 13, vec![4, 5]),
                copy(0, 10, vec![1, 2, 3]),
                copy(2, 12, vec![8]),
            ],
            |meta: &mut HashSet<CellKey>, other: &HashSet<CellKey>| {
                meta.extend(other.iter().copied())
            },
        );
        assert_eq!(coalesced.len(), 3);
        assert_eq!(coalesced[0].dest, 10);
        assert_eq!(coalesced[0].data, vec![1, 2, 3]);
        assert_eq!(coalesced[0].meta.len(), 1);
        assert_eq!(coalesced[1].dest, 12);
        assert_eq!(coalesced[1].data, vec![8, 4, 5]);
        assert_eq!(coalesced[1].meta.len(), 2);
        assert_eq!(coalesced[2].dest, 20);
    }

    #[test]
    fn prune_completed_drops_only_the_completed_prefix() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let key = |generation: u64| crate::cell::CellKey {
            id: IVec3::ZERO,
            generation,
        };
        // One entry per distinct key so `cell_is_idle` outcomes expose
        // exactly which entries the tracker retained after each prune.
        let flags: Vec<_> = (0..5)
            .map(|_| std::sync::Arc::new(AtomicBool::new(false)))
            .collect::<Vec<_>>();

        let mut scheduler = DeviceScheduler::default();
        for (index, flag) in flags.iter().enumerate() {
            scheduler.register_gpu_use(
                &[key(index as u64)],
                Box::new(StubCompletion {
                    complete: std::sync::Arc::clone(flag),
                }),
            );
        }

        // Nothing complete: every key busy.
        scheduler.prune_completed();
        assert!(!scheduler.cell_is_idle(key(0)).unwrap());

        // First three complete (monotonic): prefix dropped, rest busy.
        for flag in &flags[..3] {
            flag.store(true, Ordering::SeqCst);
        }
        scheduler.prune_completed();
        assert!(scheduler.cell_is_idle(key(0)).unwrap());
        assert!(scheduler.cell_is_idle(key(2)).unwrap());
        assert!(!scheduler.cell_is_idle(key(3)).unwrap());

        // Newest completes while the head (index 3) is still incomplete:
        // the newest drops on its own confirmation, the head is retained
        // (never dropped on another entry's completion).
        flags[4].store(true, Ordering::SeqCst);
        scheduler.prune_completed();
        assert!(scheduler.cell_is_idle(key(4)).unwrap());
        assert!(!scheduler.cell_is_idle(key(3)).unwrap());

        // Head completes: everything drops.
        flags[3].store(true, Ordering::SeqCst);
        assert!(scheduler.cell_is_idle(key(3)).unwrap());
    }
}
