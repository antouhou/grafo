use super::{EffectCaptureTextures, PooledTexture};
use crate::core::{EffectInputSource, TextureId};
use crate::wgpu_backend::texture_manager::WgpuTextureManager;
use wgpu::TextureView;

#[cfg(test)]
mod tests;

/// Managed inputs for the current effect and pooled outputs retained until submission.
#[derive(Default)]
pub(super) struct EffectPassTextures {
    texture_inputs: Vec<TextureView>,
    outputs: Vec<Option<PooledTexture>>,
    available: Vec<PooledTexture>,
    retained: Vec<PooledTexture>,
}

impl EffectPassTextures {
    pub(super) fn begin(
        &mut self,
        pass_count: usize,
        texture_manager: &WgpuTextureManager,
        texture_ids: &[TextureId],
    ) {
        texture_manager.resolve_texture_inputs(texture_ids, &mut self.texture_inputs);
        self.outputs.resize_with(pass_count, || None);
    }

    pub(super) fn take_reusable(&mut self) -> Option<PooledTexture> {
        self.available.pop()
    }

    pub(super) fn input<'a>(
        &'a self,
        source: EffectInputSource,
        captures: EffectCaptureTextures<'a>,
    ) -> &'a TextureView {
        let texture = match source {
            EffectInputSource::Mask => captures.mask.expect("effect mask input was captured"),
            EffectInputSource::Backdrop => captures
                .backdrop
                .expect("effect backdrop input was captured"),
            EffectInputSource::Content => {
                captures.content.expect("effect content input was captured")
            }
            EffectInputSource::PassOutput(index) => self.outputs[index]
                .as_ref()
                .expect("validated pass inputs remain live until their last consumer"),
            EffectInputSource::Texture(index) => return &self.texture_inputs[index],
        };
        texture.sampling_view()
    }

    pub(super) fn store(&mut self, pass_index: usize, texture: PooledTexture) {
        self.outputs[pass_index] = Some(texture);
    }

    pub(super) fn release(&mut self, outputs: &[usize]) {
        for &index in outputs {
            self.available.push(
                self.outputs[index]
                    .take()
                    .expect("each intermediate output is released once"),
            );
        }
    }

    pub(super) fn finish(&mut self) -> PooledTexture {
        let result = self
            .outputs
            .last_mut()
            .and_then(Option::take)
            .expect("the final pass produces the effect result");
        self.texture_inputs.clear();
        self.outputs.clear();
        self.retained.append(&mut self.available);
        result
    }

    pub(super) fn recycle_submitted(&mut self, textures: &mut Vec<PooledTexture>) {
        textures.append(&mut self.retained);
    }
}
