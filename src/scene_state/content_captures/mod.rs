use super::effect_damage::{EffectDamageEntry, EffectDamageKind};
use super::effects::{ShapeMaskEffectInstance, SubtreeEffectInstance};
use super::types::DrawTreeNode;
use super::SceneState;
use crate::core::effect::content_capture_output_bounds;
use crate::core::{geometry, BlendMode, MathRect, PhysicalRect, UnsignedPhysicalRect, Viewport};

pub(super) fn requires_content_capture(
    node: &DrawTreeNode,
    effect: Option<SubtreeEffectInstance>,
) -> bool {
    effect.is_some()
        || matches!(node, DrawTreeNode::CachedShape(shape) if shape.blend_mode != BlendMode::SourceOver)
}

fn content_input_bounds_for_node(
    node: &DrawTreeNode,
    shape_mask_effect: Option<&ShapeMaskEffectInstance>,
    viewport: Viewport,
    maximum_texture_dimension: u32,
) -> MathRect {
    let bounds = node.logical_screen_bounds();
    match shape_mask_effect {
        Some(mask) if mask.can_render(node, viewport, maximum_texture_dimension) => {
            bounds.union(&mask.bounds.logical_screen_bounds)
        }
        _ => bounds,
    }
}

/// A content capture's optional effect and physical input and output bounds.
#[derive(Clone, Copy)]
pub(crate) struct ContentCaptureData {
    pub(crate) effect: Option<SubtreeEffectInstance>,
    /// Viewport-clipped input pixels, or `None` when the input is offscreen or invalid.
    pub(crate) input_bounds: Option<UnsignedPhysicalRect>,
    pub(crate) output_bounds: Option<PhysicalRect>,
}

impl ContentCaptureData {
    pub(crate) fn needs_backdrop(&self) -> bool {
        self.effect.is_some_and(|effect| effect.needs_backdrop)
    }

    pub(crate) fn new(
        effect: Option<SubtreeEffectInstance>,
        node: &DrawTreeNode,
        shape_mask_effect: Option<&ShapeMaskEffectInstance>,
        viewport: Viewport,
        maximum_texture_dimension: u32,
    ) -> Self {
        let config = effect.map(|effect| effect.config).unwrap_or_default();
        let logical_input_bounds = content_input_bounds_for_node(
            node,
            shape_mask_effect,
            viewport,
            maximum_texture_dimension,
        );
        let input_bounds =
            geometry::logical_rect_to_physical_rect(logical_input_bounds, viewport.scale_factor)
                .and_then(|bounds| {
                    geometry::clip_physical_rect_to_viewport(bounds, viewport.physical_size.into())
                });
        Self {
            effect,
            input_bounds,
            output_bounds: content_capture_output_bounds(
                logical_input_bounds,
                config,
                viewport,
                maximum_texture_dimension,
            ),
        }
    }
}

pub(super) fn resolve_content_capture(
    node_id: usize,
    node: &DrawTreeNode,
    effect: Option<SubtreeEffectInstance>,
    shape_mask_effect: Option<&ShapeMaskEffectInstance>,
    viewport: Viewport,
    maximum_texture_dimension: u32,
) -> (ContentCaptureData, Option<EffectDamageEntry>) {
    let capture = ContentCaptureData::new(
        effect,
        node,
        shape_mask_effect,
        viewport,
        maximum_texture_dimension,
    );
    let entry = EffectDamageEntry::content(
        node_id,
        capture.output_bounds,
        viewport.physical_size.into(),
    );
    (capture, entry)
}

impl SceneState {
    pub(super) fn replace_content_capture(
        &mut self,
        node_id: usize,
        capture: ContentCaptureData,
        entry: Option<EffectDamageEntry>,
    ) {
        self.effect_damage
            .replace(EffectDamageKind::Content, node_id, entry);
        self.content_captures.insert(node_id, capture);
    }

    pub(super) fn refresh_content_capture_bounds(
        &mut self,
        node_id: usize,
        maximum_texture_dimension: u32,
    ) {
        let Some(node) = self.draw_tree.get(node_id) else {
            return;
        };
        let effect = self
            .content_captures
            .get(&node_id)
            .and_then(|capture| capture.effect);
        if !requires_content_capture(node, effect) {
            if self.content_captures.remove(&node_id).is_some() {
                self.effect_damage
                    .remove(EffectDamageKind::Content, node_id);
            }
            return;
        }
        let (updated, entry) = resolve_content_capture(
            node_id,
            node,
            effect,
            self.shape_mask_effects.get(&node_id),
            self.viewport,
            maximum_texture_dimension,
        );
        self.replace_content_capture(node_id, updated, entry);
    }

    pub(super) fn refresh_all_content_capture_bounds(&mut self, maximum_texture_dimension: u32) {
        self.content_captures.retain(|&node_id, capture| {
            let Some(node) = self.draw_tree.get(node_id) else {
                self.effect_damage
                    .remove(EffectDamageKind::Content, node_id);
                return false;
            };
            if !requires_content_capture(node, capture.effect) {
                self.effect_damage
                    .remove(EffectDamageKind::Content, node_id);
                return false;
            }
            let (updated, entry) = resolve_content_capture(
                node_id,
                node,
                capture.effect,
                self.shape_mask_effects.get(&node_id),
                self.viewport,
                maximum_texture_dimension,
            );
            *capture = updated;
            self.effect_damage
                .replace(EffectDamageKind::Content, node_id, entry);
            true
        });
    }
}

#[cfg(test)]
mod tests;
