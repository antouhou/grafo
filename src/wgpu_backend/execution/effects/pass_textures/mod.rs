use super::PooledTexture;
use crate::core::EffectInputSource;

#[cfg(test)]
mod tests;

/// Live graph outputs and scratch textures retained until submission.
#[derive(Default)]
pub(super) struct EffectPassTextures {
    outputs: Vec<Option<PooledTexture>>,
    available: Vec<PooledTexture>,
    retained: Vec<PooledTexture>,
}

impl EffectPassTextures {
    pub(super) fn begin(&mut self, pass_count: usize) {
        debug_assert!(self.outputs.is_empty());
        debug_assert!(self.available.is_empty());
        self.outputs.resize_with(pass_count, || None);
    }

    pub(super) fn take_reusable(&mut self) -> Option<PooledTexture> {
        self.available.pop()
    }

    pub(super) fn input<'a>(
        &'a self,
        source: EffectInputSource,
        original: &'a PooledTexture,
    ) -> &'a PooledTexture {
        match source {
            EffectInputSource::Source => original,
            EffectInputSource::PassOutput(index) => self.outputs[index]
                .as_ref()
                .expect("validated pass inputs remain live until their last consumer"),
        }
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
        debug_assert!(self.outputs.iter().all(Option::is_none));
        self.outputs.clear();
        self.retained.append(&mut self.available);
        result
    }

    pub(super) fn recycle_submitted(&mut self, textures: &mut Vec<PooledTexture>) {
        textures.append(&mut self.retained);
    }
}
