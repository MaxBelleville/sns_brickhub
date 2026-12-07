use super::{allocators, device};
use sns_helper::prelude::{GpuCompletion, GpuDevice, GpuError, Range};
use std::collections::HashSet;

use crate::{
    CellKey, CellStore, IVec3,
    consts::MATERIALS_PER_WORD,
    cpu::{CellUploadSnapshot, StorageType},
};

#[derive(Default)]
pub struct DeviceScheduler {
    migration_queue: Vec<GpuMigrationTask>,
    resolved_migrations: Vec<ResolvedMigration>,
    in_flight: Vec<InFlightUse>,
}

struct InFlightUse {
    cells: HashSet<CellKey>,
    completion: Box<dyn GpuCompletion>,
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MigrationBuffer {
    Bricks,
    Materials,
    Indices,
    Density,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MigrationResolveError {
    pub id: IVec3,
    pub key: CellKey,
    pub buffer: MigrationBuffer,
    pub old_count: usize,
    pub new_count: usize,
}

#[derive(Debug)]
pub(crate) struct MigrationError {
    pub error: GpuError,
    pub destination_uncertain: bool,
}

impl DeviceScheduler {
    pub fn register_gpu_use(&mut self, cells: &[CellKey], completion: Box<dyn GpuCompletion>) {
        self.in_flight.push(InFlightUse {
            cells: cells.iter().copied().collect(),
            completion,
        });
    }

    pub fn cell_is_idle(&mut self, key: CellKey) -> Result<bool, GpuError> {
        let mut remaining = Vec::with_capacity(self.in_flight.len());
        let mut first_error = None;
        let mut idle = true;

        for usage in self.in_flight.drain(..) {
            if usage.cells.contains(&key) {
                match usage.completion.is_complete() {
                    Ok(true) => {}
                    Ok(false) => {
                        idle = false;
                        remaining.push(usage);
                    }
                    Err(error) => {
                        idle = false;
                        first_error.get_or_insert(error);
                        remaining.push(usage);
                    }
                }
            } else {
                remaining.push(usage);
            }
        }

        self.in_flight = remaining;
        match first_error {
            Some(error) => Err(error),
            None => Ok(idle),
        }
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
        let mut completions: Vec<(CellKey, Box<dyn GpuCompletion>)> = Vec::new();
        let mut submission_error = None;

        'snapshots: for snapshot in snapshots {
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
                let result = match range.storage {
                    StorageType::Brick => {
                        let slice = cell.map().get_brick(rng);
                        buffers.bricks().upload_range(gpu, dest, slice)
                    }
                    // `dest` is a word index (two packed 16-bit references per
                    // u32 word); `bind_snapshot_destinations` already converted
                    // the element destination.
                    StorageType::Material => {
                        let words = cell
                            .map()
                            .get_material_words(Range::new(range.from, range.to));
                        buffers.materials().upload_range(gpu, dest, &words)
                    }
                    StorageType::Indices => {
                        let slice = cell.map().get_indices(rng);
                        buffers.indices().upload_range(gpu, dest, slice)
                    }
                    StorageType::Density => {
                        let slice = cell.map().density().word_slice(range.from, range.to);
                        buffers.density().upload_range(gpu, dest, slice)
                    }
                };
                match result {
                    Ok(token) => completions.push((snapshot.key, token)),
                    Err(error) => {
                        let storage = match range.storage {
                            crate::cpu::StorageType::Brick => "brick",
                            crate::cpu::StorageType::Material => "material",
                            crate::cpu::StorageType::Indices => "indices",
                            crate::cpu::StorageType::Density => "density",
                        };
                        tracing::warn!(
                            ?error,
                            storage,
                            dest = range.destination,
                            from = range.from,
                            to = range.to,
                            "delta upload failed",
                        );
                        submission_error = Some(error);
                        break 'snapshots;
                    }
                }
            }
        }
        for (key, token) in completions {
            self.in_flight.push(InFlightUse {
                cells: std::iter::once(key).collect(),
                completion: token,
            });
        }

        if let Some(error) = submission_error {
            Err(error)
        } else {
            Ok(())
        }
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
            let brick_copy = buffers.bricks().copy_from(
                gpu,
                buffers.bricks(),
                migration.bricks.src_offset,
                migration.bricks.dst_offset,
                migration.bricks.len,
            );
            match brick_copy {
                Ok(token) => {
                    any_submitted = true;
                    completions.push(token);
                }
                Err(error) => {
                    submission_error = Some(error);
                    break;
                }
            }
            if submission_error.is_some() {
                break;
            }
            let material_copy = buffers.materials().copy_from(
                gpu,
                buffers.materials(),
                migration.materials.src_offset,
                migration.materials.dst_offset,
                migration.materials.len,
            );

            match material_copy {
                Ok(token) => {
                    any_submitted = true;
                    completions.push(token);
                }
                Err(error) => {
                    submission_error = Some(error);
                    break;
                }
            }

            if submission_error.is_some() {
                break;
            }

            let index_copy = buffers.indices().copy_from(
                gpu,
                buffers.indices(),
                migration.indices.src_offset,
                migration.indices.dst_offset,
                migration.indices.len,
            );

            match index_copy {
                Ok(token) => {
                    any_submitted = true;
                    completions.push(token);
                }
                Err(error) => {
                    submission_error = Some(error);
                    break;
                }
            }

            if submission_error.is_some() {
                break;
            }

            let density_copy = buffers.density().copy_from(
                gpu,
                buffers.density(),
                migration.density.src_offset,
                migration.density.dst_offset,
                migration.density.len,
            );

            match density_copy {
                Ok(token) => {
                    any_submitted = true;
                    completions.push(token);
                }
                Err(error) => {
                    submission_error = Some(error);
                    break;
                }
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
        let brick_count = self.old_alloc.get_brick_count();

        if self.new_alloc.get_brick_count() != brick_count {
            return Err(MigrationResolveError {
                id: self.id,
                key: self.key,
                buffer: MigrationBuffer::Bricks,
                old_count: brick_count,
                new_count: self.new_alloc.get_brick_count(),
            });
        }
        let index_count = self.old_alloc.get_index_count();

        if self.new_alloc.get_index_count() != index_count {
            return Err(MigrationResolveError {
                id: self.id,
                key: self.key,
                buffer: MigrationBuffer::Indices,
                old_count: index_count,
                new_count: self.new_alloc.get_index_count(),
            });
        }
        let density_count = self.old_alloc.get_density_count();

        if self.new_alloc.get_density_count() != density_count {
            return Err(MigrationResolveError {
                id: self.id,
                key: self.key,
                buffer: MigrationBuffer::Density,
                old_count: density_count,
                new_count: self.new_alloc.get_density_count(),
            });
        }
        Ok(ResolvedMigration {
            id: self.id,
            key: self.key,
            bricks: BufferCopy {
                src_offset: self.old_alloc.get_brick_base(),
                dst_offset: self.new_alloc.get_brick_base(),
                len: self.old_alloc.get_brick_count(),
            },
            // Material reservations hold whole cells of 16-bit elements, so
            // the word conversion is an exact halving.
            materials: BufferCopy {
                src_offset: self.old_alloc.get_material_base() / MATERIALS_PER_WORD,
                dst_offset: self.new_alloc.get_material_base() / MATERIALS_PER_WORD,
                len: self.old_alloc.get_material_count() / MATERIALS_PER_WORD,
            },
            indices: BufferCopy {
                src_offset: self.old_alloc.get_index_base(),
                dst_offset: self.new_alloc.get_index_base(),
                len: self.old_alloc.get_index_count(),
            },
            density: BufferCopy {
                src_offset: self.old_alloc.get_density_base(),
                dst_offset: self.new_alloc.get_density_base(),
                len: self.old_alloc.get_density_count(),
            },
        })
    }
}
