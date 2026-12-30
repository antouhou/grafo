use super::coverage::{supports_projection, PathCoverage};
use super::{
    ShapeBufferLocation, ShapeDrawResources, ShapeExecutionResources, TessellationIdentity,
};
use crate::commands::ShapeDrawId;
use crate::core::shape::ShapeInstance;
use crate::core::vertex::{InstanceTransform, TextureUvTransform, Vertex};
use crate::core::{Fill, ShapeTextureOptions, Tessellation, TextureId, Viewport};
use crate::wgpu_backend::texture_manager::WgpuTextureManager;
use crate::wgpu_backend::texture_sampling;
use crate::wgpu_backend::types::GeometryBufferError;
use crate::wgpu_backend::vertex::{
    encode_paint_transform, GeometryBufferRange, InstanceColor, InstanceMetadata,
};
use crate::ShapeTextureFitMode;
use ahash::HashMap;
use std::sync::Arc;

/// Prepares linear premultiplied RGBA for instance color uploads.
pub(super) fn prepare_solid_fill_color(fill: Option<&Fill>) -> [f32; 4] {
    let Some(Fill::Solid(color)) = fill else {
        return [0.0; 4];
    };
    color.to_linear_premultiplied_rgba()
}

fn append_aggregated_geometry(
    temp_vertices: &mut Vec<Vertex>,
    temp_indices: &mut Vec<u32>,
    vertices: &[Vertex],
    indices: &[u32],
) -> Result<Option<GeometryBufferRange>, GeometryBufferError> {
    if vertices.is_empty() || indices.is_empty() {
        return Ok(None);
    }

    let vertex_start = i32::try_from(temp_vertices.len())
        .map_err(|_| GeometryBufferError::VertexOffsetOverflow)?;
    let index_end = temp_indices
        .len()
        .checked_add(indices.len())
        .and_then(|end| u32::try_from(end).ok())
        .ok_or(GeometryBufferError::IndexRangeOverflow)?;
    let index_start = temp_indices.len() as u32;
    temp_vertices.extend_from_slice(vertices);
    temp_indices.extend_from_slice(indices);

    Ok(Some(GeometryBufferRange {
        index_start,
        index_count: index_end - index_start,
        vertex_start,
        vertex_count: vertices.len(),
    }))
}

pub(super) fn append_aggregated_geometry_for_shape(
    cached_shape_data: &ShapeInstance,
    temp_vertices: &mut Vec<Vertex>,
    temp_indices: &mut Vec<u32>,
    geometry_dedup_map: &mut HashMap<TessellationIdentity, GeometryBufferRange>,
) -> Result<Option<GeometryBufferRange>, GeometryBufferError> {
    let Some(tessellation) = cached_shape_data.tessellation() else {
        return Ok(None);
    };
    let key = TessellationIdentity(Arc::clone(tessellation));
    if let Some(&range) = geometry_dedup_map.get(&key) {
        return Ok(Some(range));
    }
    let range = append_aggregated_geometry(
        temp_vertices,
        temp_indices,
        &tessellation.vertex_buffers.vertices,
        &tessellation.vertex_buffers.indices,
    )?;
    if let Some(range) = range {
        geometry_dedup_map.insert(key, range);
    }
    Ok(range)
}

pub(crate) fn append_instance_data(
    temp_instance_transforms: &mut Vec<InstanceTransform>,
    temp_instance_colors: &mut Vec<InstanceColor>,
    temp_instance_metadata: &mut Vec<InstanceMetadata>,
    transform: Option<InstanceTransform>,
    color: [f32; 4],
    texture_uv_transforms: [TextureUvTransform; 2],
) -> usize {
    let instance_index = temp_instance_transforms.len();
    temp_instance_transforms.push(transform.unwrap_or_else(InstanceTransform::identity));
    temp_instance_colors.push(InstanceColor { color });
    temp_instance_metadata.push(InstanceMetadata {
        coverage_translation: [0.0; 2],
        texture_uv_transform_layer0: texture_uv_transforms[0],
        texture_uv_transform_layer1: texture_uv_transforms[1],
        ..Default::default()
    });
    instance_index
}

fn compute_texture_uv_transform_for_layer(
    texture_id: Option<TextureId>,
    texture_fit_mode: ShapeTextureFitMode,
    texture_mapping_size: [f32; 2],
    texture_manager: &WgpuTextureManager,
    scale_factor: f64,
) -> TextureUvTransform {
    if texture_fit_mode == ShapeTextureFitMode::Stretch {
        return TextureUvTransform::IDENTITY;
    }

    let Some(texture_id) = texture_id else {
        return TextureUvTransform::IDENTITY;
    };

    let Some((texture_width, texture_height)) = texture_manager.texture_dimensions(texture_id)
    else {
        return TextureUvTransform::IDENTITY;
    };

    texture_fit_mode.compute_uv_transform(
        texture_mapping_size,
        (texture_width, texture_height),
        scale_factor,
    )
}

fn compute_texture_uv_transforms(
    texture_mapping_size: [f32; 2],
    textures: &[ShapeTextureOptions; 2],
    texture_manager: &WgpuTextureManager,
    scale_factor: f64,
) -> [TextureUvTransform; 2] {
    textures.each_ref().map(|texture| {
        compute_texture_uv_transform_for_layer(
            texture.texture_id,
            texture.fit_mode,
            texture_mapping_size,
            texture_manager,
            scale_factor,
        )
    })
}

fn texture_cubic_coefficients(textures: &[ShapeTextureOptions; 2]) -> [f32; 4] {
    let [background, foreground] = textures
        .each_ref()
        .map(|texture| texture_sampling::cubic_coefficients(texture.sampling));
    [background[0], background[1], foreground[0], foreground[1]]
}

impl ShapeExecutionResources {
    pub(in crate::wgpu_backend) fn refresh_paint(
        &mut self,
        id: ShapeDrawId,
        shape: &ShapeInstance,
    ) {
        let resources = self
            .draws
            .get_mut(&id.0)
            .expect("paint update requires a registered shape");
        resources.refresh_gradient(shape.fill.as_ref());
        resources.clear_under_fill_binding();
        if let Some(location) = resources.geometry_buffer_location {
            self.instance_colors[location.instance_index].color =
                prepare_solid_fill_color(shape.fill.as_ref());
            self.instance_metadata[location.instance_index].paint_transform =
                encode_paint_transform(shape.paint_transform);
        }
    }

    pub(in crate::wgpu_backend) fn refresh_uv(
        &mut self,
        id: ShapeDrawId,
        shape: &ShapeInstance,
        texture_manager: &WgpuTextureManager,
        scale_factor: f64,
    ) {
        let Some(location) = self.draw_resources(id).geometry_buffer_location else {
            return;
        };
        let [background, foreground] = compute_texture_uv_transforms(
            shape.texture_mapping_size(),
            &shape.textures,
            texture_manager,
            scale_factor,
        );
        let metadata = &mut self.instance_metadata[location.instance_index];
        metadata.texture_uv_transform_layer0 = background;
        metadata.texture_uv_transform_layer1 = foreground;
    }

    fn prepare_path_coverage(
        &mut self,
        tessellation: &Arc<Tessellation>,
        transform: Option<InstanceTransform>,
        viewport: Viewport,
    ) -> Option<PathCoverage> {
        supports_projection(transform, tessellation.local_bounds).then(|| {
            self.coverage_cache
                .prepare(tessellation, transform, viewport)
        })
    }

    fn append_draw_instance(
        &mut self,
        shape: &ShapeInstance,
        coverage: Option<&PathCoverage>,
        texture_manager: &WgpuTextureManager,
        scale_factor: f64,
    ) -> usize {
        let texture_uv_transforms = compute_texture_uv_transforms(
            shape.texture_mapping_size(),
            &shape.textures,
            texture_manager,
            scale_factor,
        );
        let color = prepare_solid_fill_color(shape.fill.as_ref());
        let index = append_instance_data(
            &mut self.instance_transforms,
            &mut self.instance_colors,
            &mut self.instance_metadata,
            shape.transform,
            color,
            texture_uv_transforms,
        );
        let metadata = &mut self.instance_metadata[index];
        metadata.texture_cubic_coefficients = texture_cubic_coefficients(&shape.textures);
        if let Some(coverage) = coverage {
            metadata.coverage_translation = coverage.translation;
        }
        metadata.paint_transform = encode_paint_transform(shape.paint_transform);
        index
    }

    /// Appends shape data to shared buffers and records its paint.
    pub(in crate::wgpu_backend) fn prepare_draw(
        &mut self,
        shape: &ShapeInstance,
        texture_manager: &WgpuTextureManager,
        scale_factor: f64,
        physical_size: (u32, u32),
    ) -> Result<ShapeDrawResources, GeometryBufferError> {
        let mut resources = ShapeDrawResources::default();
        let Some(tessellation) = shape.tessellation() else {
            return Ok(resources);
        };
        let viewport = Viewport {
            physical_size,
            scale_factor,
        };
        resources.path_coverage =
            self.prepare_path_coverage(tessellation, shape.transform, viewport);
        resources.refresh_gradient(shape.fill.as_ref());
        let geometry_range = if resources.path_coverage.is_some() {
            (!tessellation.vertex_buffers.indices.is_empty())
                .then_some(GeometryBufferRange::default())
        } else {
            append_aggregated_geometry_for_shape(
                shape,
                &mut self.vertices,
                &mut self.indices,
                &mut self.geometry_ranges,
            )?
        };
        if let Some(geometry_range) = geometry_range {
            let instance_index = self.append_draw_instance(
                shape,
                resources.path_coverage.as_ref(),
                texture_manager,
                scale_factor,
            );
            resources.geometry_buffer_location = Some(ShapeBufferLocation {
                geometry_range,
                instance_index,
            });
        }
        Ok(resources)
    }
}
