use super::bindings::create_effect_input_bind_group_layout;
use super::shaders::{compile_effect, LoadedEffect};
use crate::core::EffectPass;
use crate::wgpu_backend::errors::EffectResourceError;
use ahash::{HashMap, HashMapExt};
use naga::valid::{Capabilities, ValidationFlags, Validator};
use wgpu::{BindGroupLayout, Device, TextureFormat};

/// Registered shaders and reusable validation storage, owned by execution.
pub(crate) struct EffectRegistry {
    pub(super) loaded: HashMap<u64, LoadedEffect>,
    input_bind_group_layouts: HashMap<u32, BindGroupLayout>,
    maximum_input_count: u32,
    validator: Validator,
}

impl EffectRegistry {
    pub(in crate::wgpu_backend) fn clear_caches(&mut self) {
        self.loaded.shrink_to_fit();
        self.input_bind_group_layouts.shrink_to_fit();
        self.validator = Validator::new(ValidationFlags::all(), Capabilities::default());
    }

    pub(crate) fn new(device: &Device) -> Self {
        let limits = device.limits();
        Self {
            loaded: HashMap::new(),
            input_bind_group_layouts: HashMap::new(),
            maximum_input_count: limits
                .max_sampled_textures_per_shader_stage
                .min(limits.max_bindings_per_bind_group.saturating_sub(1)),
            validator: Validator::new(ValidationFlags::all(), Capabilities::default()),
        }
    }

    pub(super) fn prepare_input_bind_group_layout(
        &mut self,
        device: &Device,
        input_count: usize,
    ) -> Result<&BindGroupLayout, EffectResourceError> {
        if input_count > self.maximum_input_count as usize {
            return Err(EffectResourceError::TooManyInputs {
                requested: input_count,
                maximum: self.maximum_input_count,
            });
        }
        Ok(self
            .input_bind_group_layouts
            .entry(input_count as u32)
            .or_insert_with(|| create_effect_input_bind_group_layout(device, input_count as u32)))
    }

    /// Returns whether compilation replaced the registration. Failure preserves it.
    pub(crate) fn load(
        &mut self,
        device: &Device,
        format: TextureFormat,
        effect_id: u64,
        passes: &[EffectPass<'_>],
    ) -> Result<bool, EffectResourceError> {
        if self
            .loaded
            .get(&effect_id)
            .is_some_and(|effect| effect.matches(passes))
        {
            return Ok(false);
        }
        let input_bind_group_layouts = passes
            .iter()
            .map(|pass| {
                self.prepare_input_bind_group_layout(device, pass.inputs.len())
                    .cloned()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let effect = compile_effect(
            device,
            passes,
            format,
            &input_bind_group_layouts,
            &mut self.validator,
        )?;
        self.loaded.insert(effect_id, effect);
        Ok(true)
    }

    pub(crate) fn unload(&mut self, effect_id: u64) {
        self.loaded.remove(&effect_id);
    }

    /// Rebuilds pipelines from retained shaders when the target format changes.
    pub(crate) fn recreate_pipelines(&mut self, device: &Device, format: TextureFormat) {
        for effect in self.loaded.values_mut() {
            for pass in &mut effect.passes {
                pass.recreate_pipeline(device, format);
            }
        }
    }

    #[cfg(feature = "render_metrics")]
    pub(crate) fn pass_count(&self, effect_id: u64) -> usize {
        self.loaded[&effect_id].passes.len()
    }

    pub(crate) fn validate_arguments(
        &self,
        effect_id: u64,
        params: &[u8],
        texture_ids: &[u64],
    ) -> Result<(), EffectResourceError> {
        let effect = self
            .loaded
            .get(&effect_id)
            .ok_or(EffectResourceError::EffectNotLoaded(effect_id))?;
        if texture_ids.len() != effect.texture_input_count {
            return Err(EffectResourceError::InvalidTextureInputCount {
                effect_id,
                expected: effect.texture_input_count,
                provided: texture_ids.len(),
            });
        }
        let expects_params = effect.params_bind_group_layout.is_some();
        if expects_params && params.is_empty() {
            return Err(EffectResourceError::InvalidParams(format!(
                "effect {effect_id} expects parameters but none were provided"
            )));
        }
        if !expects_params && !params.is_empty() {
            return Err(EffectResourceError::InvalidParams(format!(
                "effect {effect_id} does not accept parameters but {} bytes were provided",
                params.len()
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
