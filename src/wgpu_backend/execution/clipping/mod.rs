use super::instructions::ExecutionContext;
use super::shapes::coverage::clipping::ClipCoverage;
use super::shapes::ShapeExecutionResources;
use crate::commands::{ClipGeometry, ShapeDraw};
use crate::core::UnsignedPhysicalRect;
use std::sync::Arc;

pub(in crate::wgpu_backend) mod bindings;

pub(super) struct ClipScope {
    pub previous_coverage: Option<Arc<ClipCoverage>>,
    pub previous_stencil: u32,
}

pub(super) fn prepare_clip(
    shapes: &mut ShapeExecutionResources,
    context: &ExecutionContext<'_>,
    geometry: ClipGeometry,
    scissor: UnsignedPhysicalRect,
    parent: Option<&Arc<ClipCoverage>>,
) -> Option<Arc<ClipCoverage>> {
    let viewport = context.viewport;
    let source = match geometry {
        ClipGeometry::Rectangle(bounds) => shapes.clip_coverage.rectangle(
            [bounds.min.x, bounds.min.y, bounds.max.x, bounds.max.y]
                .map(|coordinate| f64::from(coordinate) * viewport.scale_factor),
            UnsignedPhysicalRect::from_size(viewport.physical_size.into()),
        ),
        ClipGeometry::Shape(draw) => {
            let coverage = shapes.draws[&draw.id.0].path_coverage.as_ref()?;
            shapes.clip_coverage.shape(coverage, viewport)
        }
    };
    let scissor = shapes.clip_coverage.rectangle(
        [scissor.min.x, scissor.min.y, scissor.max.x, scissor.max.y].map(f64::from),
        UnsignedPhysicalRect::from_size(viewport.physical_size.into()),
    );
    let source = shapes.clip_coverage.intersection(&source, &scissor);
    Some(match parent {
        Some(parent) => shapes.clip_coverage.intersection(parent, &source),
        None => source,
    })
}

pub(super) fn is_empty_clip_paint(shapes: &ShapeExecutionResources, draw: ShapeDraw) -> bool {
    let material = draw.material;
    if material.has_gradient_fill
        || material.under_fill_texture.is_some()
        || material
            .texture_bindings
            .iter()
            .any(|binding| binding.is_present())
    {
        return false;
    }
    shapes.draws[&draw.id.0]
        .geometry_buffer_location
        .is_some_and(|location| shapes.instance_colors[location.instance_index].color[3] == 0.0)
}
