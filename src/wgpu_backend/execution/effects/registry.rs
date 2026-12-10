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
    input_bind_group_layout: BindGroupLayout,
    validator: Validator,
}

impl EffectRegistry {
    pub(in crate::wgpu_backend) fn clear_caches(&mut self) {
        self.loaded.shrink_to_fit();
        self.validator = Validator::new(ValidationFlags::all(), Capabilities::default());
    }

    pub(crate) fn new(device: &Device) -> Self {
        Self {
            loaded: HashMap::new(),
            input_bind_group_layout: create_effect_input_bind_group_layout(device),
            validator: Validator::new(ValidationFlags::all(), Capabilities::default()),
        }
    }

    /// Returns whether compilation replaced the registration. Failure preserves it.
    pub(crate) fn load(
        &mut self,
        device: &Device,
        format: TextureFormat,
        effect_id: u64,
        passes: &[EffectPass<'_>],
    ) -> Result<bool, EffectResourceError> {
        if self.loaded.get(&effect_id).is_some_and(|effect| {
            effect.pass_sources.len() == passes.len()
                && effect
                    .pass_sources
                    .iter()
                    .zip(passes)
                    .all(|(stored, requested)| stored.as_ref() == requested.source)
        }) {
            return Ok(false);
        }
        let effect = compile_effect(
            device,
            passes,
            format,
            &self.input_bind_group_layout,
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

    pub(crate) fn input_bind_group_layout(&self) -> &BindGroupLayout {
        &self.input_bind_group_layout
    }

    pub(crate) fn validate_params(
        &self,
        effect_id: u64,
        params: &[u8],
    ) -> Result<(), EffectResourceError> {
        let effect = self
            .loaded
            .get(&effect_id)
            .ok_or(EffectResourceError::EffectNotLoaded(effect_id))?;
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
