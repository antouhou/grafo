use super::composites::CompositeExecutionResources;
use crate::commands::{ShapeDraw, ShapeDrawId};
use crate::core::cache::Tessellation;
use crate::core::gradient::types::{Fill, Gradient};
use crate::core::vertex::{InstanceTransform, Vertex};
use crate::wgpu_backend::gradient::{GradientCache, GradientMaterial};
use crate::wgpu_backend::vertex::{GeometryBufferRange, InstanceColor, InstanceMetadata};
use ahash::{HashMap, HashMapExt};
use compaction::DrawBufferCompactionStorage;
use coverage::clipping::cache::ClipCoverageCache;
use coverage::{CoverageCache, PathCoverage};
use materials::TextureMaterialPool;
pub(in crate::wgpu_backend) use pipelines::{
    ShapeGeometryType, ShapePipelineLayouts, ShapePipelineVariants, ShapeShaderType, StencilAction,
};
pub(crate) use sampling::TextureSamplingCoordinatesUniform;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use wgpu::BindGroup;

mod buffers;
mod compaction;
pub(in crate::wgpu_backend) mod coverage;
mod materials;
mod pipelines;
pub(in crate::wgpu_backend) mod preparation;
mod sampling;

#[derive(Debug, Clone, Copy)]
pub(crate) struct ShapeBufferLocation {
    pub(crate) geometry_range: GeometryBufferRange,
    pub(crate) instance_index: usize,
}

#[derive(Debug)]
enum DrawGradient {
    Pending(Gradient),
    Prepared(Arc<GradientMaterial>),
}

/// GPU locations and material bindings for one CPU shape description.
#[derive(Debug, Default)]
pub(in crate::wgpu_backend) struct ShapeDrawResources {
    pub(in crate::wgpu_backend) path_coverage: Option<PathCoverage>,
    /// Retained only for draws with a shape mask effect, to identify cached coverage masks.
    pub(crate) mask_tessellation: Option<Arc<Tessellation>>,
    pub(crate) geometry_buffer_location: Option<ShapeBufferLocation>,
    gradient: Option<DrawGradient>,
    texture_material_bind_group: Option<BindGroup>,
}

impl ShapeDrawResources {
    pub(crate) fn clear_under_fill_binding(&mut self) {
        self.texture_material_bind_group = None;
    }

    fn refresh_gradient(&mut self, fill: Option<&Fill>) {
        // Offscreen paint changes can go indefinitely without a queue submission.
        self.gradient = match fill {
            Some(Fill::Gradient(gradient)) => Some(DrawGradient::Pending(gradient.clone())),
            _ => None,
        };
    }
}

#[derive(Debug, Clone)]
struct TessellationIdentity(Arc<Tessellation>);

impl PartialEq for TessellationIdentity {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for TessellationIdentity {}

impl Hash for TessellationIdentity {
    fn hash<H: Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.0).hash(state);
    }
}

/// Reusable execution storage, separate from draw descriptions and their tree.
pub(crate) struct ShapeExecutionResources {
    pub(in crate::wgpu_backend) clip_coverage: ClipCoverageCache,
    pub(in crate::wgpu_backend) coverage_cache: CoverageCache,
    pub(in crate::wgpu_backend) composites: CompositeExecutionResources,
    pub(in crate::wgpu_backend) texture_materials: TextureMaterialPool,
    pub(crate) draws: HashMap<usize, ShapeDrawResources>,
    pub(crate) gradient_cache: GradientCache,
    pub(crate) vertices: Vec<Vertex>,
    pub(crate) indices: Vec<u32>,
    geometry_ranges: HashMap<TessellationIdentity, GeometryBufferRange>,
    pub(crate) instance_transforms: Vec<InstanceTransform>,
    pub(crate) instance_colors: Vec<InstanceColor>,
    pub(crate) instance_metadata: Vec<InstanceMetadata>,
    compaction: DrawBufferCompactionStorage,
    has_unused_draw_buffers: bool,
}

impl ShapeExecutionResources {
    pub(super) fn has_transparent_paint(&self, draw: ShapeDraw) -> bool {
        let material = draw.material;
        if material.has_gradient_fill
            || material.under_fill_texture.is_some()
            || material
                .texture_sources
                .iter()
                .any(|source| source.is_present())
        {
            return false;
        }
        self.draws[&draw.id.0]
            .geometry_buffer_location
            .is_some_and(|location| self.instance_colors[location.instance_index].color[3] == 0.0)
    }

    pub(in crate::wgpu_backend) fn clear_caches(&mut self) {
        self.compact_draw_buffers();
        self.compaction = DrawBufferCompactionStorage::default();
        for draw in self.draws.values_mut() {
            draw.clear_under_fill_binding();
            if let Some(coverage) = &mut draw.path_coverage {
                coverage.clear_clipping();
            }
        }
        self.draws.shrink_to_fit();
        self.vertices.shrink_to_fit();
        self.indices.shrink_to_fit();
        self.geometry_ranges.shrink_to_fit();
        self.instance_transforms.shrink_to_fit();
        self.instance_colors.shrink_to_fit();
        self.instance_metadata.shrink_to_fit();
        self.coverage_cache.clear_caches();
        self.clip_coverage.clear();
        self.gradient_cache.clear_caches();
        self.texture_materials.clear_caches();
        self.composites.clear_caches();
    }

    pub(in crate::wgpu_backend) fn register_draw(
        &mut self,
        id: ShapeDrawId,
        resources: ShapeDrawResources,
    ) {
        if let Some(previous) = self.draws.insert(id.0, resources) {
            if let Some(coverage) = previous.path_coverage {
                self.coverage_cache.release_draw(coverage);
            }
            self.has_unused_draw_buffers |= previous.geometry_buffer_location.is_some();
        }
    }

    pub(in crate::wgpu_backend) fn remove_draws(&mut self, ids: &[ShapeDrawId]) {
        for id in ids {
            if let Some(removed) = self.draws.remove(&id.0) {
                if let Some(coverage) = removed.path_coverage {
                    self.coverage_cache.release_draw(coverage);
                }
                self.has_unused_draw_buffers |= removed.geometry_buffer_location.is_some();
            }
        }
    }

    pub(in crate::wgpu_backend) fn draw_resources(&self, id: ShapeDrawId) -> &ShapeDrawResources {
        &self.draws[&id.0]
    }

    pub(crate) fn new() -> Self {
        Self {
            clip_coverage: ClipCoverageCache::new(),
            coverage_cache: CoverageCache::new(),
            texture_materials: TextureMaterialPool::default(),
            composites: CompositeExecutionResources::default(),
            draws: HashMap::new(),
            gradient_cache: GradientCache::new(),
            vertices: Vec::new(),
            indices: Vec::new(),
            geometry_ranges: HashMap::new(),
            instance_transforms: Vec::new(),
            instance_colors: Vec::new(),
            instance_metadata: Vec::new(),
            compaction: DrawBufferCompactionStorage::default(),
            has_unused_draw_buffers: false,
        }
    }

    /// Drops draw references while retaining GPU material slots, gradients, and CPU capacity.
    pub(crate) fn clear(&mut self) {
        for (_, draw) in self.draws.drain() {
            if let Some(coverage) = draw.path_coverage {
                self.coverage_cache.release_draw(coverage);
            }
        }
        self.vertices.clear();
        self.indices.clear();
        self.geometry_ranges.clear();
        self.instance_transforms.clear();
        self.instance_colors.clear();
        self.instance_metadata.clear();
        self.has_unused_draw_buffers = false;
    }
}

#[cfg(test)]
mod tests;
