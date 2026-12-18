use super::{DrawPlanner, DrawPlanningInput};
use crate::commands::{
    EffectCommandConfig, EffectInputTextures, RenderOperation, ShapeTextureLayer,
    ShapeTextureSource, TextureSamplingCoordinates,
};
use crate::core::{geometry, TextureSampling};
use crate::planner::commands::TraversalCommands;
use crate::planner::TextureIdAllocator;

impl DrawPlanner {
    /// Produces a texture containing the filtered preceding color.
    pub(super) fn plan_backdrop_texture<'scene>(
        &self,
        node_id: usize,
        input: &DrawPlanningInput<'scene, '_>,
        output: &mut TraversalCommands<'scene>,
        texture_ids: &mut TextureIdAllocator,
    ) -> Option<ShapeTextureLayer> {
        let effect = input.backdrop_effects.get(&node_id)?;
        let bounds = effect.capture_bounds?;
        let capture = output.capture_backdrop(
            self.current.backdrop_source,
            bounds,
            geometry::compute_downsampled_dimensions(
                bounds.size().to_u32(),
                effect.config.downsample,
            ),
            input.physical_size,
            texture_ids,
        );
        let filtered = texture_ids.allocate();
        let parameters = input.parameters_storage.get(effect.effect.parameters);
        output.push(RenderOperation::ApplyEffect(EffectCommandConfig {
            effect_id: effect.effect.effect_id,
            parameters,
            texture_ids: input.texture_ids_storage.get(effect.effect.textures),
            texture_ids_hash: effect.effect.textures.hash,
            inputs: EffectInputTextures {
                mask: None,
                backdrop: Some(capture),
                content: None,
            },
            output: filtered,
        }));
        Some(ShapeTextureLayer {
            source: ShapeTextureSource::Intermediate(filtered),
            sampling_coordinates: TextureSamplingCoordinates::TargetPixels(bounds),
            sampling: TextureSampling::default(),
        })
    }
}
