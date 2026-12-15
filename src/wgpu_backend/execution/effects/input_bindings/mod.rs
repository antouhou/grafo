use crate::core::cache::FrameCache;
use smallvec::SmallVec;
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindingResource, Device,
    Sampler, TextureView,
};

#[derive(PartialEq, Eq, Hash)]
struct EffectInputBindingKey {
    layout: BindGroupLayout,
    sampler: Sampler,
    views: Vec<TextureView>,
}

fn create_input_bind_group(device: &Device, key: &EffectInputBindingKey) -> BindGroup {
    let sampler_binding = key.views.len() as u32;
    let mut entries: SmallVec<[BindGroupEntry<'_>; 5]> = key
        .views
        .iter()
        .enumerate()
        .map(|(binding, view)| BindGroupEntry {
            binding: binding as u32,
            resource: BindingResource::TextureView(view),
        })
        .collect();
    entries.push(BindGroupEntry {
        binding: sampler_binding,
        resource: BindingResource::Sampler(&key.sampler),
    });
    device.create_bind_group(&BindGroupDescriptor {
        label: Some("effect_inputs"),
        layout: &key.layout,
        entries: &entries,
    })
}

pub(super) struct EffectInputBindings {
    entries: FrameCache<EffectInputBindingKey, BindGroup>,
    lookup_key: Option<EffectInputBindingKey>,
    key_buffers: Vec<Vec<TextureView>>,
}

impl Default for EffectInputBindings {
    fn default() -> Self {
        Self {
            entries: FrameCache::new(),
            lookup_key: None,
            key_buffers: Vec::new(),
        }
    }
}

impl EffectInputBindings {
    pub(super) fn prepare<'texture>(
        &mut self,
        device: &Device,
        layout: &BindGroupLayout,
        sampler: &Sampler,
        inputs: impl ExactSizeIterator<Item = &'texture TextureView>,
    ) -> BindGroup {
        let input_count = inputs.len();
        let lookup_key = self
            .lookup_key
            .get_or_insert_with(|| EffectInputBindingKey {
                layout: layout.clone(),
                sampler: sampler.clone(),
                views: Vec::with_capacity(input_count),
            });
        lookup_key.layout = layout.clone();
        lookup_key.sampler = sampler.clone();
        lookup_key.views.reserve(input_count);
        lookup_key.views.extend(inputs.cloned());
        if let Some(binding) = self.entries.get(lookup_key) {
            lookup_key.views.clear();
            return binding;
        }

        let mut views = self.key_buffers.pop().unwrap_or_default();
        views.extend(lookup_key.views.iter().cloned());
        let key = EffectInputBindingKey {
            layout: layout.clone(),
            sampler: sampler.clone(),
            views,
        };
        let binding = create_input_bind_group(device, &key);
        self.entries.insert(key, binding.clone());
        lookup_key.views.clear();
        binding
    }

    pub(super) fn finish_render(&mut self) {
        for (mut key, _) in self.entries.end_frame() {
            key.views.clear();
            self.key_buffers.push(key.views);
        }
    }
}

#[cfg(test)]
mod tests;
