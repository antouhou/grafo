use super::types::{CachedShapeDrawData, DrawTreeNode};
use super::{SceneError, SceneState, SCENE_ROOT};
use crate::core::{geometry, Fill, GradientUnits, TransformInstance};
use ahash::HashMap;
use easy_tree::Tree;
use lyon::geom::euclid::default::Transform3D;
use std::ptr;

pub(crate) fn fills_match(left: Option<&Fill>, right: Option<&Fill>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(Fill::Solid(left)), Some(Fill::Solid(right))) => left == right,
        (Some(Fill::Gradient(left)), Some(Fill::Gradient(right))) => {
            ptr::eq(left.data(), right.data())
        }
        _ => false,
    }
}

#[derive(Debug)]
pub(crate) struct BundleFill {
    fill: Fill,
    scene_to_paint_transform: Option<Transform3D<f64>>,
}

impl BundleFill {
    pub(crate) fn new(
        fill: Option<Fill>,
        transform: Option<TransformInstance>,
    ) -> Result<Option<Self>, SceneError> {
        let Some(fill) = fill else {
            return Ok(None);
        };
        let scene_to_paint_transform = match &fill {
            Fill::Gradient(gradient) if gradient.data().units == GradientUnits::Local => Some(
                geometry::inverse_projected_transform(
                    transform.unwrap_or_else(TransformInstance::identity),
                )
                .ok_or(SceneError::InvalidPaintTransform)?,
            ),
            _ => None,
        };
        Ok(Some(Self {
            fill,
            scene_to_paint_transform,
        }))
    }

    fn shape_to_paint_transform(&self, transform: Option<TransformInstance>) -> Transform3D<f32> {
        self.scene_to_paint_transform
            .map_or_else(Transform3D::identity, |inverse| {
                geometry::project_transform(transform.unwrap_or_else(TransformInstance::identity))
                    .then(&inverse)
                    .cast()
            })
    }
}

fn resolve_inherited_fill<'tree>(
    tree: &'tree mut Tree<DrawTreeNode>,
    bundle_fills: &HashMap<usize, BundleFill>,
    id: usize,
    source: Option<usize>,
) -> Option<&'tree CachedShapeDrawData> {
    let DrawTreeNode::CachedShape(shape) = tree.get_unchecked(id) else {
        return None;
    };
    if !shape.inherits_fill {
        return None;
    }
    let bundle_fill = source.and_then(|source| bundle_fills.get(&source));
    let fill = bundle_fill.map(|paint| &paint.fill);
    let transform = bundle_fill.map_or_else(Transform3D::identity, |paint| {
        paint.shape_to_paint_transform(shape.instance.transform)
    });
    if fills_match(shape.instance.fill.as_ref(), fill)
        && shape.instance.paint_transform == transform
    {
        return None;
    }
    let fill = fill.cloned();
    let DrawTreeNode::CachedShape(shape) = tree.get_mut(id)? else {
        return None;
    };
    shape.instance.fill = fill;
    shape.instance.paint_transform = transform;
    Some(shape)
}

impl SceneState {
    pub(crate) fn bundle_default_fill(&self, root: usize) -> Option<&Fill> {
        self.bundle_fills.get(&root).map(|paint| &paint.fill)
    }

    pub(crate) fn bundle_fill_needs_update(
        &self,
        root: usize,
        fill: Option<&Fill>,
        moved: bool,
    ) -> bool {
        let previous = self.bundle_fills.get(&root);
        !fills_match(previous.map(|paint| &paint.fill), fill)
            || (moved && previous.is_some_and(|paint| paint.scene_to_paint_transform.is_some()))
    }

    pub(crate) fn prepare_inherited_fills(
        &mut self,
        mut updated: impl FnMut(usize, &CachedShapeDrawData),
    ) {
        if !self.has_pending_fill_changes {
            return;
        }
        self.fill_source_scratch.clear();
        self.fill_source_scratch.push((SCENE_ROOT, None));
        while let Some((id, mut source)) = self.fill_source_scratch.pop() {
            if self.bundle_fills.contains_key(&id) {
                source = Some(id);
            }
            if let Some(shape) =
                resolve_inherited_fill(&mut self.draw_tree, &self.bundle_fills, id, source)
            {
                updated(id, shape);
            }
            self.fill_source_scratch.extend(
                self.draw_tree
                    .children(id)
                    .iter()
                    .map(|&child| (child, source)),
            );
        }
        self.has_pending_fill_changes = false;
    }
}
