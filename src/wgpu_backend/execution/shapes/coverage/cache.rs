use super::placement::CoveragePlacement;
use super::uploads::CoverageUploads;
use super::{CoverageAllocation, CoverageBuffers, CoverageBuilder, PathCoverage};
use crate::core::cache::{FrameCache, Tessellation};
use crate::core::vertex::InstanceTransform;
use crate::core::Viewport;
use crate::wgpu_backend::resources::ShapePipelines;
use ahash::HashSet;
use std::hash::{Hash, Hasher};
use std::mem;
use std::sync::{Arc, OnceLock};
use wgpu::{Device, Queue};

#[derive(Clone, Debug)]
pub(super) struct CoverageKey {
    tessellation: Arc<Tessellation>,
    transform: [u32; 16],
}

impl CoverageKey {
    pub(super) fn new(
        tessellation: &Arc<Tessellation>,
        transform: Option<InstanceTransform>,
    ) -> Self {
        let transform = transform.unwrap_or_else(InstanceTransform::identity);
        Self {
            tessellation: Arc::clone(tessellation),
            transform: bytemuck::cast::<_, [f32; 16]>(transform).map(|value| {
                if value == 0.0 {
                    0
                } else {
                    value.to_bits()
                }
            }),
        }
    }
}

impl PartialEq for CoverageKey {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.tessellation, &other.tessellation) && self.transform == other.transform
    }
}

impl Eq for CoverageKey {}

impl Hash for CoverageKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.tessellation).hash(state);
        self.transform.hash(state);
    }
}

pub(in crate::wgpu_backend) struct CoverageCache {
    entries: FrameCache<CoverageKey, Arc<CoverageAllocation>>,
    pending: Vec<CoverageKey>,
    builder: CoverageBuilder,
    uploads: CoverageUploads,
    buffers: Vec<CoverageBuffers>,
    released_keys: HashSet<CoverageKey>,
    retained: Vec<(CoverageKey, Arc<CoverageAllocation>)>,
}

impl CoverageCache {
    pub(in crate::wgpu_backend) fn clear_caches(&mut self) {
        // Live draws still need their pending rasters after a cache clear.
        let mut previous = mem::replace(&mut self.entries, FrameCache::new());
        self.pending.retain(|key| {
            let allocation = previous.remove(key).expect("pending coverage is cached");
            if Arc::strong_count(&allocation) == 1 {
                return false;
            }
            self.entries.insert(key.clone(), allocation);
            true
        });
        self.pending.shrink_to_fit();
        self.builder.clear_caches();
        self.uploads.clear_caches();
        self.buffers = Vec::new();
        self.released_keys = HashSet::default();
        self.retained = Vec::new();
    }

    pub(in crate::wgpu_backend) fn new() -> Self {
        Self {
            entries: FrameCache::new(),
            pending: Vec::new(),
            builder: CoverageBuilder::default(),
            uploads: CoverageUploads::default(),
            buffers: Vec::new(),
            released_keys: HashSet::default(),
            retained: Vec::new(),
        }
    }

    pub(in crate::wgpu_backend) fn prepare(
        &mut self,
        tessellation: &Arc<Tessellation>,
        transform: Option<InstanceTransform>,
        viewport: Viewport,
    ) -> PathCoverage {
        let placement = CoveragePlacement::new(transform, tessellation.local_bounds, viewport);
        let key = CoverageKey::new(tessellation, placement.transform);
        let (allocation, _) = self.entries.get_or_insert_with(key.clone(), || {
            self.pending.push(key.clone());
            Arc::default()
        });
        PathCoverage {
            key,
            allocation: Arc::clone(allocation),
            tessellation: Arc::clone(tessellation),
            transform,
            translation: placement.translation,
            clipping: OnceLock::new(),
        }
    }

    pub(in crate::wgpu_backend) fn release_draw(&mut self, coverage: PathCoverage) {
        // Only the departing draw and the cache can remain after the last use.
        if Arc::strong_count(&coverage.allocation) <= 2 {
            self.released_keys.insert(coverage.key.clone());
        }
        // A draw that survived clear_caches may have an older allocation for this key.
        self.entries
            .get_or_insert_with(coverage.key, || coverage.allocation);
    }

    pub(in crate::wgpu_backend) fn discard_unused(&mut self) {
        if self.released_keys.is_empty() {
            return;
        }
        for key in self.released_keys.drain() {
            let Some(allocation) = self.entries.remove(&key) else {
                continue;
            };
            // The same path may have been queued again before rendering.
            if Arc::strong_count(&allocation) > 1 {
                self.entries.insert(key, allocation);
            }
        }
        self.pending
            .retain(|key| self.entries.get_mut(key).is_some());
        self.uploads.discard_unused();
    }

    pub(in crate::wgpu_backend) fn reset_for_viewport(&mut self, viewport: Viewport) {
        self.entries.clear();
        self.pending.clear();
        self.released_keys.clear();
        self.uploads.clear();
        self.buffers.clear();
        self.builder.trim_row_buckets(viewport.physical_size.1);
    }

    pub(in crate::wgpu_backend) fn seal_pending(&mut self, viewport: Viewport) {
        // Several placements can replace one another before the next render.
        for key in self.pending.drain(..) {
            let allocation = self
                .entries
                .get_mut(&key)
                .expect("pending coverage is cached");
            if Arc::strong_count(allocation) == 1 {
                self.entries.remove(&key);
                continue;
            }
            let raster = self.uploads.prepare(
                &mut self.builder,
                &key.tessellation,
                Some(bytemuck::cast(key.transform)),
                viewport,
            );
            allocation
                .raster
                .set(raster)
                .expect("coverage is rasterized once");
        }
        self.uploads.seal_pending();
    }

    pub(in crate::wgpu_backend) fn upload(
        &mut self,
        device: &Device,
        queue: &Queue,
        pipelines: &ShapePipelines,
        viewport: Viewport,
    ) {
        self.seal_pending(viewport);
        self.uploads
            .upload(device, queue, pipelines, &mut self.buffers);
    }

    pub(in crate::wgpu_backend) fn finish_render(&mut self) {
        self.released_keys.clear();
        self.buffers.clear();
        for (key, coverage) in self.entries.end_frame() {
            match Arc::try_unwrap(coverage) {
                Ok(allocation) => {
                    let raster = allocation
                        .raster
                        .into_inner()
                        .expect("coverage was prepared");
                    if let Ok(shared) = Arc::try_unwrap(raster.storage) {
                        if let Some(buffers) = shared.buffers.into_inner() {
                            self.buffers.push(buffers);
                        }
                        if let Some(geometry) = shared.geometry.into_inner() {
                            self.uploads.recycle_geometry(geometry);
                        }
                    }
                }
                Err(coverage) => self.retained.push((key, coverage)),
            }
        }
        for (key, coverage) in self.retained.drain(..) {
            self.entries.insert(key, coverage);
        }
    }
}
