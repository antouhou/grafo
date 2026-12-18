use super::{DrawPlanner, DrawPlanningInput};
use crate::commands::{
    CaptureConfig, EffectCommandConfig, EffectInputTextures, RenderOperation, ShapeTextureLayer,
    ShapeTextureSource, TextureSamplingCoordinates,
};
use crate::core::{geometry, TextureSampling, UnsignedPhysicalRect};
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
        let source = self.current.backdrop_source;
        let effect = input.backdrop_effects.get(&node_id)?;
        let bounds = effect.capture_bounds?;
        let source_rect = bounds
            .to_i64()
            .intersection(&UnsignedPhysicalRect::from_size(input.physical_size).to_i64())
            .map(|bounds| bounds.to_u32());
        let capture = texture_ids.allocate();
        let filtered = texture_ids.allocate();
        output.push(RenderOperation::Capture(CaptureConfig {
            source,
            source_rect,
            destination_bounds: bounds,
            output: capture,
            sampling_size: geometry::compute_downsampled_dimensions(
                bounds.size().to_u32(),
                effect.config.downsample,
            ),
        }));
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
