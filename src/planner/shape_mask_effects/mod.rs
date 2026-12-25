use crate::commands::{
    DrawClip, EffectCommandConfig, EffectInputTextures, MaskTarget, RenderOperation, ShapeDrawId,
    ShapeMaskDraw, Target, TextureComposite, TexturePlacement,
};
use crate::core::vertex::TextureUvTransform;
use crate::core::{geometry, BlendMode, MathRect, UnsignedPhysicalRect, Viewport};
use crate::planner::commands::TraversalCommands;
use crate::planner::content_captures::content_intersects_damage;
use crate::planner::TextureIdAllocator;
use crate::scene_state::content_captures::ContentCaptureData;
use crate::scene_state::effects::argument_storage::{
    EffectParameterStorage, EffectTextureIdsStorage,
};
use crate::scene_state::effects::ShapeMaskEffectInstance;
use crate::scene_state::types::DrawTreeNode;
use ahash::HashMap;
use easy_tree::Tree;

/// There's a nuance here. Let's say a square has a shadow and a blur subtree effect. Since the outer
/// part of the blur effect intersect with the damage, we need to redraw there. But to do so, we first
/// need to reconstruct effect's output. Since the mask is not really in the damage area,
/// it's going to be excluded from the draw commands. But the blur might spread the mask's output
/// outwards. Hence, to fully reconstruct the blur effects' output, we need to emit the draw
/// command for the mask, even though the mask itself is not in the region that's going to be redrawn.
pub(super) fn should_prepare_shape_mask_effect(
    node_id: usize,
    effect: &ShapeMaskEffectInstance,
    content_captures: &HashMap<usize, ContentCaptureData>,
    damage: MathRect,
    scale_factor: f64,
) -> bool {
    effect.bounds.logical_screen_bounds.intersects(&damage)
        || content_intersects_damage(content_captures.get(&node_id), damage, scale_factor)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn append_shape_mask_effect<'scene>(
    commands: &mut TraversalCommands<'scene>,
    texture_ids: &mut TextureIdAllocator,
    composites: &mut HashMap<usize, TextureComposite>,
    tree: &Tree<DrawTreeNode>,
    node_id: usize,
    effect: &ShapeMaskEffectInstance,
    parameters_storage: &'scene EffectParameterStorage,
    texture_ids_storage: &'scene EffectTextureIdsStorage,
    viewport: Viewport,
    maximum_texture_dimension: u32,
) {
    let Some(node @ DrawTreeNode::CachedShape(shape)) = tree.get(node_id) else {
        return;
    };
    if !effect.can_render(node, viewport, maximum_texture_dimension) {
        if shape.has_geometry() {
            tracing::warn!(node_id, "skipping oversized shape mask effect texture");
        }
        return;
    }
    let bounds = effect.bounds;
    let mask = texture_ids.allocate();
    let output = texture_ids.allocate();
    commands.push(RenderOperation::BeginTarget(Target::Mask(MaskTarget {
        texture: mask,
        size: bounds.texture_size,
    })));
    commands.push(RenderOperation::DrawShapeMask(ShapeMaskDraw {
        shape: ShapeDrawId(node_id),
        clip: DrawClip {
            scissor: UnsignedPhysicalRect::from_size(bounds.texture_size.into()),
            stencil_reference: 0,
        },
        local_physical_origin: bounds.local_physical_origin,
        local_bounds: bounds.local_bounds,
        scale_factor: viewport.scale_factor,
        downsample: effect.config.downsample,
    }));
    commands.push(RenderOperation::EndTarget);
    let parameters = parameters_storage.get(effect.parameters);
    commands.push(RenderOperation::ApplyEffect(EffectCommandConfig {
        effect_id: effect.effect_id,
        parameters,
        texture_ids: texture_ids_storage.get(effect.textures),
        texture_ids_hash: effect.textures.hash,
        inputs: EffectInputTextures {
            mask: Some(mask),
            backdrop: None,
            content: None,
        },
        output,
    }));
    composites.insert(
        node_id,
        TextureComposite {
            source: output,
            blend_mode: BlendMode::SourceOver,
            placement: TexturePlacement::Local {
                transform: geometry::unit_quad_transform(
                    bounds.local_bounds,
                    shape.instance.transform,
                ),
                sampling: TextureUvTransform::IDENTITY,
            },
        },
    );
}

#[cfg(test)]
mod tests;
