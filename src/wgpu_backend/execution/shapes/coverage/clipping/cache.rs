use super::ClipCoverage;
use crate::core::cache::FrameCache;
use crate::core::{UnsignedPhysicalRect, Viewport};
use crate::wgpu_backend::execution::shapes::coverage::cache::CoverageKey;
use crate::wgpu_backend::execution::shapes::coverage::placement::CoveragePlacement;
use crate::wgpu_backend::execution::shapes::coverage::projection::Projection;
use crate::wgpu_backend::execution::shapes::coverage::PathCoverage;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use wgpu::{Buffer, Device, Queue};

#[derive(Clone, Debug)]
pub(in crate::wgpu_backend::execution::shapes::coverage) struct CachedClipCoverage {
    coverage: Arc<ClipCoverage>,
}

#[derive(Clone, Debug)]
struct CoverageIdentity(Arc<ClipCoverage>);

impl PartialEq for CoverageIdentity {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}
impl Eq for CoverageIdentity {}
impl Hash for CoverageIdentity {
    fn hash<H: Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.0).hash(state);
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum SourceKey {
    Shape(CoverageKey, [u32; 2]),
    Rectangle([u64; 4]),
}

pub(in crate::wgpu_backend) struct ClipCoverageCache {
    storage: Vec<Arc<ClipCoverage>>,
    sources: FrameCache<SourceKey, Arc<ClipCoverage>>,
    intersections: FrameCache<(CoverageIdentity, CoverageIdentity), Arc<ClipCoverage>>,
    solid_samples: Vec<u64>,
    mask_storage: Vec<u32>,
}

impl ClipCoverageCache {
    pub fn new() -> Self {
        Self {
            storage: Vec::new(),
            sources: FrameCache::new(),
            intersections: FrameCache::new(),
            solid_samples: Vec::new(),
            mask_storage: Vec::new(),
        }
    }

    fn shape_rectangle(
        &mut self,
        coverage: &PathCoverage,
        viewport: Viewport,
    ) -> Option<CachedClipCoverage> {
        let bounds = coverage.tessellation.local_bounds;
        if !coverage.tessellation.is_rect {
            return None;
        }
        let placement = CoveragePlacement::new(coverage.transform, bounds, viewport);
        let projection = Projection::new(placement.transform, viewport.scale_factor, bounds)?;
        if !projection.preserves_axis_alignment() {
            return None;
        }
        let corners = bounds.map(|(x, y)| projection.project([x, y]));
        if !corners.into_iter().flatten().all(f32::is_finite) {
            return None;
        }
        let translation = coverage.translation.map(f64::from);
        let source = self.rectangle(
            [
                f64::from(corners[0][0].min(corners[1][0])) + translation[0],
                f64::from(corners[0][1].min(corners[1][1])) + translation[1],
                f64::from(corners[0][0].max(corners[1][0])) + translation[0],
                f64::from(corners[0][1].max(corners[1][1])) + translation[1],
            ],
            UnsignedPhysicalRect::from_size(viewport.physical_size.into()),
        );
        Some(CachedClipCoverage { coverage: source })
    }

    fn prepare_shape(&mut self, coverage: &PathCoverage, viewport: Viewport) -> CachedClipCoverage {
        if let Some(rectangle) = self.shape_rectangle(coverage, viewport) {
            return rectangle;
        }
        let key = SourceKey::Shape(
            coverage.key.clone(),
            [
                coverage.translation[0].to_bits(),
                coverage.translation[1].to_bits(),
            ],
        );
        let allocation = &coverage.allocation;
        let geometry = allocation
            .storage
            .geometry
            .get()
            .expect("coverage uploads were sealed");
        let start = allocation.range.tile_start as usize;
        let tiles = &geometry.tiles[start..start + allocation.range.tile_count as usize];
        if let Some(source) = self.sources.get(&key) {
            return CachedClipCoverage { coverage: source };
        }
        let mut source = ClipCoverage::from_raster(
            tiles,
            &geometry.coverage,
            coverage.allocation.bounds,
            coverage.translation,
            &mut self.storage,
            &mut self.solid_samples,
        );
        Arc::get_mut(&mut source)
            .expect("new coverage has one owner")
            .is_convex = (coverage.tessellation.is_rect
            || coverage.tessellation.rounded_rect_boundary.is_some())
            && coverage
                .transform
                .is_none_or(|transform| transform.col0[3] == 0.0 && transform.col1[3] == 0.0);
        self.sources.insert(key, Arc::clone(&source));
        CachedClipCoverage { coverage: source }
    }

    pub fn shape(&mut self, coverage: &PathCoverage, viewport: Viewport) -> Arc<ClipCoverage> {
        let cached = coverage
            .clipping
            .get_or_init(|| self.prepare_shape(coverage, viewport));
        Arc::clone(&cached.coverage)
    }

    pub fn rectangle(
        &mut self,
        bounds: [f64; 4],
        viewport: UnsignedPhysicalRect,
    ) -> Arc<ClipCoverage> {
        let key = SourceKey::Rectangle([
            bounds[0].to_bits(),
            bounds[1].to_bits(),
            bounds[2].to_bits(),
            bounds[3].to_bits(),
        ]);
        if let Some(source) = self.sources.get(&key) {
            return source;
        }
        let source = ClipCoverage::rectangle(bounds, viewport, &mut self.storage);
        self.sources.insert(key, Arc::clone(&source));
        source
    }

    pub fn intersection(
        &mut self,
        first: &Arc<ClipCoverage>,
        second: &Arc<ClipCoverage>,
    ) -> Arc<ClipCoverage> {
        if Arc::ptr_eq(first, second) {
            return Arc::clone(first);
        }
        let key = (
            CoverageIdentity(Arc::clone(first)),
            CoverageIdentity(Arc::clone(second)),
        );
        if let Some(combined) = self.intersections.get(&key) {
            return combined;
        }
        let combined = ClipCoverage::intersection(first, second, &mut self.storage);
        self.intersections.insert(key, Arc::clone(&combined));
        combined
    }

    pub fn prepare_mask_buffer(
        &mut self,
        coverage: &ClipCoverage,
        device: &Device,
        queue: &Queue,
    ) -> Buffer {
        coverage.gpu_mask(device, queue, &mut self.mask_storage)
    }

    pub fn finish_render(&mut self) {
        self.storage
            .extend(self.intersections.end_frame().map(|(_, coverage)| coverage));
        self.storage
            .extend(self.sources.end_frame().map(|(_, coverage)| coverage));
        self.storage
            .retain(|coverage| Arc::strong_count(coverage) == 1);
    }

    /// Releases all cached resources and scratch capacity.
    pub fn clear(&mut self) {
        *self = Self::new();
    }
}
