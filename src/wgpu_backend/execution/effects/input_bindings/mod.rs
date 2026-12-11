use crate::core::cache::FrameCache;
use smallvec::SmallVec;
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindingResource, Device,
    Sampler, Texture, TextureView,
};

#[derive(PartialEq, Eq, Hash)]
struct EffectInputBindingKey {
    layout: BindGroupLayout,
    sampler: Sampler,
    textures: Vec<Texture>,
}

fn create_input_bind_group<'view>(
    device: &Device,
    key: &EffectInputBindingKey,
    views: impl ExactSizeIterator<Item = &'view TextureView>,
) -> BindGroup {
    let sampler_binding = views.len() as u32;
    let mut entries: SmallVec<[BindGroupEntry<'_>; 5]> = views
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
    key_buffers: Vec<Vec<Texture>>,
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
    /// Each input pairs a texture with its default sampling view.
    pub(super) fn prepare<'texture>(
        &mut self,
        device: &Device,
        layout: &BindGroupLayout,
        sampler: &Sampler,
        inputs: impl ExactSizeIterator<Item = (&'texture Texture, &'texture TextureView)> + Clone,
    ) -> BindGroup {
        let input_count = inputs.len();
        let lookup_key = self
            .lookup_key
            .get_or_insert_with(|| EffectInputBindingKey {
                layout: layout.clone(),
                sampler: sampler.clone(),
                textures: Vec::with_capacity(input_count),
            });
        lookup_key.layout = layout.clone();
        lookup_key.sampler = sampler.clone();
        lookup_key.textures.reserve(input_count);
        lookup_key
            .textures
            .extend(inputs.clone().map(|(texture, _)| texture.clone()));
        if let Some(binding) = self.entries.get(lookup_key) {
            lookup_key.textures.clear();
            return binding;
        }

        let mut textures = self.key_buffers.pop().unwrap_or_default();
        textures.extend(lookup_key.textures.iter().cloned());
        let key = EffectInputBindingKey {
            layout: layout.clone(),
            sampler: sampler.clone(),
            textures,
        };
        let binding = create_input_bind_group(device, &key, inputs.map(|(_, view)| view));
        self.entries.insert(key, binding.clone());
        lookup_key.textures.clear();
        binding
    }

    pub(super) fn finish_render(&mut self) {
        for (mut key, _) in self.entries.end_frame() {
            key.textures.clear();
            self.key_buffers.push(key.textures);
        }
    }
}

#[cfg(test)]
mod tests;
