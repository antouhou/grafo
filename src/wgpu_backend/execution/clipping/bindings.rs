use crate::core::slot_pool::SlotPool;
use crate::wgpu_backend::execution::shapes::coverage::{self, CoverageBuffers};
use crate::wgpu_backend::resources::ShapePipelines;
use wgpu::{BindGroup, BindGroupLayout, Buffer, Device};

struct ClipBinding {
    mask: Buffer,
    storage: [Buffer; 3],
    layout: BindGroupLayout,
    binding: BindGroup,
}

#[derive(Default)]
pub(in crate::wgpu_backend) struct ClipBindings {
    bindings: SlotPool<Option<ClipBinding>>,
}

impl ClipBindings {
    pub fn begin_render(&mut self) {
        self.bindings.reset();
    }

    pub fn finish_render(&mut self) {
        self.bindings.truncate_unused();
    }

    pub fn prepare_shape_binding(
        &mut self,
        device: &Device,
        pipelines: &ShapePipelines,
        mask: &Buffer,
        coverage: Option<&CoverageBuffers>,
    ) -> BindGroup {
        let storage = coverage.map_or([&pipelines.empty_coverage; 3], CoverageBuffers::storage);
        let slot = self.bindings.acquire(|| None);
        if slot.as_ref().is_none_or(|binding| {
            binding.mask != *mask
                || binding.layout != pipelines.layouts.uniform
                || binding
                    .storage
                    .iter()
                    .zip(storage)
                    .any(|(previous, next)| previous != next)
        }) {
            *slot = Some(ClipBinding {
                mask: mask.clone(),
                storage: storage.map(Clone::clone),
                layout: pipelines.layouts.uniform.clone(),
                binding: coverage::create_bind_group(
                    device,
                    &pipelines.layouts.uniform,
                    &pipelines.and_uniform_buffer,
                    storage,
                    Some(mask),
                ),
            });
        }
        slot.as_ref()
            .expect("clip binding was prepared")
            .binding
            .clone()
    }
}
