use super::buffers::upsert_gpu_buffer;
use crate::core::cache::CachedTessellation;
use crate::core::vertex::InstanceTransform;
use crate::core::{geometry as core_geometry, MathRect};
use crate::wgpu_backend::execution::render_pass::RenderPass;
use crate::wgpu_backend::resources::ShapePipelines;
pub(in crate::wgpu_backend) use cache::CoverageCache;
use cache::CoverageKey;
use clipping::cache::CachedClipCoverage;
pub(crate) use geometry::CoverageBuilder;
use std::{
    ops::Range,
    sync::{Arc, OnceLock},
};
use tiles::CoverageDrawRange;
pub(crate) use tiles::CoverageGeometry;
pub(in crate::wgpu_backend) use uploads::{CoverageAllocation, CoverageUpload};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, Buffer, BufferUsages, Device,
    IndexFormat, Queue, RenderPipeline,
};

mod cache;
pub(in crate::wgpu_backend) mod clipping;
mod geometry;
mod path_sweep;
mod placement;
mod projection;
mod rectangles;
mod rounded_rect;
mod scanline;
mod tiles;
mod uploads;

pub(in crate::wgpu_backend) fn supports_projection(
    transform: Option<InstanceTransform>,
    bounds: [(f32, f32); 2],
) -> bool {
    core_geometry::transformed_bounds_to_logical_screen_rect(
        MathRect::new(bounds[0].into(), bounds[1].into()),
        transform,
    )
    .is_finite()
}

#[derive(Clone, Debug)]
pub(in crate::wgpu_backend) struct CoverageBuffers {
    tiles: Option<Buffer>,
    projections: Option<Buffer>,
    indices: Option<Buffer>,
    coverage: Option<Buffer>,
    pub bind_group: BindGroup,
    pub decrement_bind_group: BindGroup,
    range: CoverageDrawRange,
}

pub(in crate::wgpu_backend) fn create_bind_group(
    device: &Device,
    layout: &BindGroupLayout,
    uniform: &Buffer,
    storage: [&Buffer; 3],
    clip_mask: Option<&Buffer>,
) -> BindGroup {
    let [coverage, tiles, projections] = storage;
    let mut entries = [
        BindGroupEntry {
            binding: 0,
            resource: uniform.as_entire_binding(),
        },
        BindGroupEntry {
            binding: 1,
            resource: coverage.as_entire_binding(),
        },
        BindGroupEntry {
            binding: 2,
            resource: tiles.as_entire_binding(),
        },
        BindGroupEntry {
            binding: 3,
            resource: projections.as_entire_binding(),
        },
        BindGroupEntry {
            binding: 4,
            resource: coverage.as_entire_binding(),
        },
    ];
    if let Some(mask) = clip_mask {
        entries[4].resource = mask.as_entire_binding();
    }
    device.create_bind_group(&BindGroupDescriptor {
        label: Some("path_coverage"),
        layout,
        entries: &entries[..if clip_mask.is_some() { 5 } else { 4 }],
    })
}

fn upload_buffers(
    device: &Device,
    queue: &Queue,
    mesh: CoverageUpload<'_>,
    slots: [&mut Option<Buffer>; 3],
) -> bool {
    let [tiles, projections, coverage] = slots;
    let mut needs_rebind = false;
    for (buffer, label, bytes, minimum_size) in [
        (
            tiles,
            "path_coverage_tiles",
            bytemuck::cast_slice(mesh.geometry.tiles.as_slice()),
            32,
        ),
        (
            projections,
            "path_coverage_projections",
            bytemuck::cast_slice(mesh.geometry.projections.as_slice()),
            64,
        ),
        (
            coverage,
            "path_coverage_values",
            bytemuck::cast_slice(mesh.geometry.coverage.as_slice()),
            16,
        ),
    ] {
        let mut padded = [0_u8; 64];
        let bytes = if bytes.len() < minimum_size {
            padded[..bytes.len()].copy_from_slice(bytes);
            &padded[..minimum_size]
        } else {
            bytes
        };
        needs_rebind |= buffer
            .as_ref()
            .is_none_or(|buffer| buffer.size() < bytes.len() as u64);
        upsert_gpu_buffer(
            device,
            queue,
            buffer,
            label,
            bytes,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        );
    }
    needs_rebind
}

fn prepare_indices(
    device: &Device,
    queue: &Queue,
    buffer: &mut Option<Buffer>,
    index_storage: &mut Vec<u32>,
    tile_count: usize,
) {
    let count = tile_count.max(1) as u32;
    if buffer
        .as_ref()
        .is_some_and(|buffer| buffer.size() >= u64::from(count) * 24)
    {
        return;
    }
    let first_tile = index_storage.len() as u32 / 6;
    index_storage.extend(
        (first_tile..count).flat_map(|tile| [0, 1, 2, 0, 2, 3].map(|index| tile * 4 + index)),
    );
    upsert_gpu_buffer(
        device,
        queue,
        buffer,
        "path_coverage_quad_indices",
        bytemuck::cast_slice(&index_storage[..count as usize * 6]),
        BufferUsages::INDEX | BufferUsages::COPY_DST,
    );
}

impl CoverageBuffers {
    pub(in crate::wgpu_backend) fn storage(&self) -> [&Buffer; 3] {
        [&self.coverage, &self.tiles, &self.projections]
            .map(|buffer| buffer.as_ref().expect("coverage buffers were uploaded"))
    }

    pub(in crate::wgpu_backend) fn bind(&self, pass: &mut RenderPass<'_>) {
        pass.set_index_buffer(
            self.indices
                .as_ref()
                .expect("coverage indices were uploaded")
                .slice(..),
            IndexFormat::Uint32,
        );
    }

    pub(in crate::wgpu_backend) fn draw(
        &self,
        pass: &mut RenderPass<'_>,
        pipelines: [&RenderPipeline; 2],
        instances: Range<u32>,
    ) {
        self.range
            .draw(pass, |boundary| pipelines[boundary as usize], instances);
    }

    pub(in crate::wgpu_backend) fn create_mask_bind_group(
        &self,
        device: &Device,
        layout: &BindGroupLayout,
        uniform: &Buffer,
    ) -> BindGroup {
        create_bind_group(
            device,
            layout,
            uniform,
            self.storage(),
            Some(self.storage()[0]),
        )
    }

    pub(in crate::wgpu_backend) fn new(
        device: &Device,
        queue: &Queue,
        mesh: CoverageUpload<'_>,
        pipelines: &ShapePipelines,
        index_storage: &mut Vec<u32>,
    ) -> Self {
        let mut tiles = None;
        let mut projections = None;
        let mut indices = None;
        let mut coverage = None;
        upload_buffers(
            device,
            queue,
            mesh,
            [&mut tiles, &mut projections, &mut coverage],
        );
        prepare_indices(
            device,
            queue,
            &mut indices,
            index_storage,
            mesh.geometry.tiles.len(),
        );
        let storage = [&coverage, &tiles, &projections]
            .map(|buffer| buffer.as_ref().expect("coverage buffers were uploaded"));
        let bind_group = create_bind_group(
            device,
            &pipelines.layouts.uniform,
            &pipelines.and_uniform_buffer,
            storage,
            Some(&pipelines.empty_coverage),
        );
        let decrement_bind_group = create_bind_group(
            device,
            &pipelines.layouts.uniform,
            &pipelines.decrementing_uniform_buffer,
            storage,
            Some(&pipelines.empty_coverage),
        );
        Self {
            tiles,
            projections,
            indices,
            coverage,
            bind_group,
            decrement_bind_group,
            range: CoverageDrawRange {
                tile_start: 0,
                tile_count: mesh.geometry.tiles.len() as u32,
                solid_tile_count: mesh.solid_tile_count,
            },
        }
    }

    pub(in crate::wgpu_backend) fn update(
        &mut self,
        device: &Device,
        queue: &Queue,
        mesh: CoverageUpload<'_>,
        pipelines: &ShapePipelines,
        index_storage: &mut Vec<u32>,
    ) {
        if upload_buffers(
            device,
            queue,
            mesh,
            [&mut self.tiles, &mut self.projections, &mut self.coverage],
        ) {
            self.rebind(device, pipelines);
        }
        prepare_indices(
            device,
            queue,
            &mut self.indices,
            index_storage,
            mesh.geometry.tiles.len(),
        );
        self.range.tile_count = mesh.geometry.tiles.len() as u32;
        self.range.solid_tile_count = mesh.solid_tile_count;
    }

    pub(in crate::wgpu_backend) fn rebind(&mut self, device: &Device, pipelines: &ShapePipelines) {
        self.bind_group = create_bind_group(
            device,
            &pipelines.layouts.uniform,
            &pipelines.and_uniform_buffer,
            self.storage(),
            Some(&pipelines.empty_coverage),
        );
        self.decrement_bind_group = create_bind_group(
            device,
            &pipelines.layouts.uniform,
            &pipelines.decrementing_uniform_buffer,
            self.storage(),
            Some(&pipelines.empty_coverage),
        );
    }
}

#[derive(Clone, Debug)]
pub(in crate::wgpu_backend) struct PathCoverage {
    pub allocation: Arc<CoverageAllocation>,
    pub translation: [f32; 2],
    key: CoverageKey,
    pub tessellation: Arc<CachedTessellation>,
    pub transform: Option<InstanceTransform>,
    clipping: OnceLock<CachedClipCoverage>,
}

impl PathCoverage {
    pub(in crate::wgpu_backend) fn clear_clipping(&mut self) {
        self.clipping.take();
    }
}

#[cfg(test)]
mod tests;
