//! Per-cell dirty-range tracking for GPU upload snapshots: which
//! storage ranges changed since the last snapshot, in take/restore
//! protocol with the hub flush.

#[derive(Clone, Copy, Default, Eq, PartialEq, Hash)]
pub(crate) enum StorageType {
    Brick,
    Material,
    #[default]
    Indices,
    Density,
}

#[derive(Clone, Copy, Default, Eq, PartialEq)]
pub(crate) enum DeltaState {
    #[default]
    Inactive,
    Active,
}

#[derive(Default)]
pub(crate) struct CellDelta {
    dirty_brick: CellDeltaRange,
    dirty_material: CellDeltaRange,
    dirty_indices: CellDeltaRange,
    dirty_density: CellDeltaRange,
}

impl CellDelta {
    pub(crate) fn register(&mut self, storage: StorageType, index: usize) {
        self.range_mut(storage).register(index);
    }

    pub(crate) fn register_range(&mut self, storage: StorageType, from: usize, to: usize) {
        self.range_mut(storage).register_range(from, to);
    }

    pub(crate) fn take(&mut self, storage: StorageType) -> Option<(usize, usize)> {
        self.range_mut(storage).take()
    }

    pub(crate) fn peek(&self, storage: StorageType) -> Option<(usize, usize)> {
        match storage {
            StorageType::Brick => self.dirty_brick.peek(),
            StorageType::Material => self.dirty_material.peek(),
            StorageType::Indices => self.dirty_indices.peek(),
            StorageType::Density => self.dirty_density.peek(),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.dirty_brick.clear();
        self.dirty_material.clear();
        self.dirty_indices.clear();
        self.dirty_density.clear();
    }

    fn range_mut(&mut self, storage: StorageType) -> &mut CellDeltaRange {
        match storage {
            StorageType::Brick => &mut self.dirty_brick,
            StorageType::Material => &mut self.dirty_material,
            StorageType::Indices => &mut self.dirty_indices,
            StorageType::Density => &mut self.dirty_density,
        }
    }
}

#[derive(Default)]
pub(crate) struct CellDeltaRange {
    range: sns_helper::prelude::Range<usize>,
    state: DeltaState,
}

impl CellDeltaRange {
    pub(crate) fn register(&mut self, index: usize) {
        self.register_range(index, index + 1);
    }

    pub(crate) fn register_range(&mut self, from: usize, to: usize) {
        if self.state == DeltaState::Active {
            self.range.set_start(self.range.start().min(from));
            self.range.set_end(self.range.end().max(to));
        } else {
            self.range.set_start(from);
            self.range.set_end(to);
            self.state = DeltaState::Active;
        }
    }

    pub(crate) fn take(&mut self) -> Option<(usize, usize)> {
        if self.state == DeltaState::Active {
            let range = (self.range.start(), self.range.end());
            *self = Self::default();
            Some(range)
        } else {
            None
        }
    }

    /// Non-destructive view of the pending range, for diagnostics/tests.
    pub(crate) fn peek(&self) -> Option<(usize, usize)> {
        (self.state == DeltaState::Active).then(|| (self.range.start(), self.range.end()))
    }

    pub(crate) fn clear(&mut self) {
        *self = Self::default();
    }
}
