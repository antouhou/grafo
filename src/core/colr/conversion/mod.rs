use super::{Glyph, Paint, PaintCommand};
use crate::core::bundle::BundleNode;
use crate::core::{
    BlendMode, Bundle, BundleDrawOptions, BundleError, BundleNodeId, Color, Fill, GradientUnits,
    MathRect, PathShape, Shape, ShapeDrawOptions, TransformInstance,
};
use ahash::HashMap;
use lyon::geom::euclid::default::{Transform2D, Transform3D};
use lyon::math::{Point, Vector};
use lyon::path::{FillRule, Path, PathEvent};
use std::collections::hash_map::Entry;
use std::mem;
use std::ops::Range;
use thiserror::Error;

// Our Scene allows us to go deeper, but most renderers don't, and I don't want to code around
//  stack overflows, so let it be 128
const MAX_SCOPE_NESTING: usize = 128;

#[derive(Debug, Error)]
pub enum BundleConversionError {
    #[error("Color glyph path range {0:?} is out of bounds")]
    InvalidPathRange(Range<usize>),
    #[error("Color glyph paths must contain complete contours with finite coordinates")]
    InvalidPath,
    #[error("Color glyph transforms must be finite and affine in two dimensions")]
    InvalidTransform,
    #[error("Color glyph gradient transform is not invertible")]
    InvalidPaintTransform,
    #[error("Color glyph commands have unbalanced scopes")]
    UnbalancedCommands,
    #[error("Color glyph scope nesting limit was exceeded")]
    ExcessiveNesting,
    #[error("Color glyph fill has no bounded enclosing extent")]
    UnboundedFill,
    #[error(transparent)]
    Bundle(#[from] BundleError),
}

fn affine_transform(
    transform: TransformInstance,
) -> Result<Transform2D<f32>, BundleConversionError> {
    let transform = Transform3D::from_arrays(transform.as_cols());
    if !transform.is_2d() || !transform.to_array().iter().all(|value| value.is_finite()) {
        return Err(BundleConversionError::InvalidTransform);
    }
    Ok(transform.to_2d())
}

fn instance_transform(transform: Transform2D<f32>) -> TransformInstance {
    TransformInstance::from_cols(transform.to_3d().to_arrays())
}

fn build_path(events: &[PathEvent]) -> Result<(Path, bool), BundleConversionError> {
    let mut builder = Path::builder();
    let mut is_open = false;
    let mut origin = Point::zero().to_f64();
    let mut direction = Vector::zero().to_f64();
    let mut can_have_area = false;
    for &event in events {
        let points = match event {
            PathEvent::Begin { at } if !is_open => {
                origin = at.to_f64();
                direction = Vector::zero().to_f64();
                [at; 3]
            }
            PathEvent::Line { to, .. } if is_open => [to; 3],
            PathEvent::Quadratic { ctrl, to, .. } if is_open => [ctrl, to, to],
            PathEvent::Cubic {
                ctrl1, ctrl2, to, ..
            } if is_open => [ctrl1, ctrl2, to],
            PathEvent::End { .. } if is_open => [origin.to_f32(); 3],
            _ => return Err(BundleConversionError::InvalidPath),
        };
        if !event.from().is_finite()
            || !event.to().is_finite()
            || !points.iter().all(|point| point.is_finite())
        {
            return Err(BundleConversionError::InvalidPath);
        }
        for point in points {
            let offset = point.to_f64() - origin;
            if direction.square_length() == 0.0 {
                direction = offset;
            }
            can_have_area |= direction.cross(offset) != 0.0;
        }
        is_open = !matches!(event, PathEvent::End { .. });
        builder.path_event(event);
    }
    if is_open {
        return Err(BundleConversionError::InvalidPath);
    }
    Ok((builder.build(), can_have_area))
}

#[derive(Clone, Copy)]
enum ClipGeometry {
    PathTemplate(usize),
    Rectangle(MathRect),
}

#[derive(Clone, Copy)]
struct Clip {
    geometry: ClipGeometry,
    transform: Transform2D<f32>,
    bounds: Option<MathRect>,
}

#[derive(Clone)]
struct ClipBundle {
    bundle: Bundle,
    clip: BundleNodeId,
}

impl ClipBundle {
    fn new(shape: Shape) -> Result<Self, BundleError> {
        let bounds = shape.local_bounds();
        let mut bundle = Bundle::new_with_bounds((bounds.max.x.max(0.0), bounds.max.y.max(0.0)));
        let clip = bundle.add_shape(
            shape,
            bundle.root(),
            None,
            ShapeDrawOptions::new().color(Color::TRANSPARENT),
        )?;
        Ok(Self { bundle, clip })
    }
}

struct ClipTemplate {
    index: usize,
    shape: Shape,
    can_have_area: bool,
}

impl ClipTemplate {
    fn new(
        index: usize,
        events: &[PathEvent],
        fill_rule: FillRule,
    ) -> Result<Self, BundleConversionError> {
        let (path, can_have_area) = build_path(events)?;
        Ok(Self {
            index,
            shape: PathShape::new(path).fill_rule(fill_rule).into(),
            can_have_area,
        })
    }

    fn placed(&self, transform: Transform2D<f32>) -> Result<Clip, BundleConversionError> {
        let bounds = (self.can_have_area && transform.determinant() != 0.0)
            .then(|| self.shape.transformed_bounds(instance_transform(transform)));
        if bounds.is_some_and(|bounds| !bounds.is_finite()) {
            return Err(BundleConversionError::InvalidTransform);
        }
        Ok(Clip {
            geometry: ClipGeometry::PathTemplate(self.index),
            transform,
            bounds,
        })
    }

    fn into_bundle(self) -> Result<ClipBundle, BundleError> {
        ClipBundle::new(self.shape)
    }
}

impl Clip {
    fn enclosing(clips: impl Iterator<Item = Clip>) -> Option<Clip> {
        let mut clips = clips.peekable();
        let fallback = clips.peek().copied();
        let mut clips = clips.filter(|clip| clip.bounds.is_some_and(|bounds| !bounds.is_empty()));
        let Some(first) = clips.next() else {
            return fallback;
        };
        let remaining_bounds = clips
            .filter_map(|clip| clip.bounds)
            .reduce(|left, right| left.union(&right));
        let Some(remaining_bounds) = remaining_bounds else {
            return Some(first);
        };
        let bounds = first.bounds.map(|bounds| bounds.union(&remaining_bounds));
        Some(Self::rectangle(bounds))
    }

    fn rectangle(bounds: Option<MathRect>) -> Clip {
        let rectangle = bounds.unwrap_or_else(MathRect::zero);
        Clip {
            geometry: ClipGeometry::Rectangle(rectangle),
            transform: Transform2D::identity(),
            bounds,
        }
    }
}

struct Member {
    fill: Option<Fill>,
    shape_transform: TransformInstance,
    children: Vec<Member>,
    options: BundleDrawOptions,
    root: Clip,
    is_fill: bool,
}

impl Clip {
    fn transparent(self) -> Member {
        Member {
            fill: Some(Fill::Solid(Color::TRANSPARENT)),
            shape_transform: instance_transform(self.transform),
            children: Vec::new(),
            options: BundleDrawOptions::new(),
            root: self,
            is_fill: false,
        }
    }

    fn paint(
        self,
        paint: Paint,
        transform: Transform2D<f32>,
    ) -> Result<Member, BundleConversionError> {
        let mut shape_transform = self.transform;
        let mut options = BundleDrawOptions::new();
        let fill = match paint {
            Paint::Intrinsic(Fill::Gradient(gradient))
                if gradient.data().units == GradientUnits::Local && transform != self.transform =>
            {
                let inverse = transform
                    .inverse()
                    .ok_or(BundleConversionError::InvalidPaintTransform)?;
                shape_transform = shape_transform.then(&inverse);
                if !shape_transform
                    .to_array()
                    .iter()
                    .all(|value| value.is_finite())
                {
                    return Err(BundleConversionError::InvalidPaintTransform);
                }
                options = options
                    .default_fill(Fill::Gradient(gradient))
                    .transform(instance_transform(transform));
                None
            }
            Paint::Intrinsic(fill) => Some(fill),
            Paint::TextFill { opacity } => {
                // TODO: Apply foreground opacity when painting inherited text fills
                (opacity == 0.0).then_some(Fill::Solid(Color::TRANSPARENT))
            }
        };
        Ok(Member {
            fill,
            shape_transform: instance_transform(shape_transform),
            children: Vec::new(),
            options,
            root: self,
            is_fill: true,
        })
    }
}

fn clears_with_transparent_source(blend_mode: BlendMode) -> bool {
    matches!(
        blend_mode,
        BlendMode::Clear
            | BlendMode::Source
            | BlendMode::SourceIn
            | BlendMode::SourceOut
            | BlendMode::DestinationIn
            | BlendMode::DestinationAtop
    )
}

impl Member {
    fn can_inline(&self) -> bool {
        self.options.compositing.blend_mode == BlendMode::SourceOver
            && self.options.compositing.transform.is_none()
            && self.options.default_fill.is_none()
    }

    fn build(
        self,
        path_bundles: &mut [Option<ClipBundle>],
        remaining_uses: &mut [usize],
    ) -> Result<(Bundle, BundleDrawOptions), BundleConversionError> {
        let ClipBundle { mut bundle, clip } = match self.root.geometry {
            ClipGeometry::PathTemplate(template) => {
                remaining_uses[template] -= 1;
                let definition = &mut path_bundles[template];
                if remaining_uses[template] == 0 {
                    definition
                        .take()
                        .expect("path template remains until its last use")
                } else {
                    definition
                        .as_ref()
                        .expect("path template remains until its last use")
                        .clone()
                }
            }
            ClipGeometry::Rectangle(rectangle) => {
                ClipBundle::new(Shape::rect([rectangle.min.into(), rectangle.max.into()]))?
            }
        };
        let BundleNode::Shape { source, options } = bundle.tree.get_unchecked_mut(clip.0) else {
            unreachable!("a clip template contains a shape");
        };
        options.paint.fill = self.fill;
        options.compositing.transform = Some(self.shape_transform);
        options.compositing.blend_mode = self.options.compositing.blend_mode;
        let bounds = source.shape.transformed_bounds(self.shape_transform);
        bundle.set_bounds((bounds.max.x.max(0.0), bounds.max.y.max(0.0)));
        for child in self.children {
            let (child, options) = child.build(path_bundles, remaining_uses)?;
            bundle.add_bundle(child, clip, options)?;
        }
        Ok((bundle, self.options.blend_mode(BlendMode::SourceOver)))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ContentExtent {
    Empty,
    Bounded,
    Unbounded,
}

impl ContentExtent {
    fn clipped(self, clip: Option<Clip>) -> Self {
        match clip {
            Some(_) if self == Self::Empty => Self::Empty,
            Some(clip) if clip.bounds.is_some_and(|bounds| !bounds.is_empty()) => Self::Bounded,
            Some(_) => Self::Empty,
            None => self,
        }
    }

    fn composited(self, source: Self, blend_mode: BlendMode) -> Self {
        match blend_mode {
            BlendMode::Clear => Self::Empty,
            BlendMode::Source | BlendMode::SourceOut | BlendMode::DestinationAtop => source,
            BlendMode::Destination | BlendMode::DestinationOut | BlendMode::SourceAtop => self,
            BlendMode::SourceIn | BlendMode::DestinationIn => match (self, source) {
                (Self::Empty, _) | (_, Self::Empty) => Self::Empty,
                (Self::Unbounded, Self::Unbounded) => Self::Unbounded,
                _ => Self::Bounded,
            },
            _ => match (self, source) {
                (Self::Unbounded, _) | (_, Self::Unbounded) => Self::Unbounded,
                (Self::Empty, Self::Empty) => Self::Empty,
                _ => Self::Bounded,
            },
        }
    }
}

enum ScopeKind {
    Clip(Clip),
    Layer {
        blend_mode: BlendMode,
        clip: Option<Clip>,
    },
}

enum ScopeMember<'paint> {
    Paint {
        paint: &'paint Paint,
        transform: Transform2D<f32>,
        clip: Option<Clip>,
    },
    Scope {
        scope: Scope<'paint>,
        root: Option<Clip>,
    },
}

impl ScopeMember<'_> {
    fn root(&self) -> Option<Clip> {
        match self {
            Self::Paint { clip, .. } => *clip,
            Self::Scope { root, .. } => *root,
        }
    }

    fn finish(self, enclosing_clip: Option<Clip>) -> Result<Member, BundleConversionError> {
        match self {
            Self::Paint {
                paint,
                transform,
                clip,
            } => clip
                .or(enclosing_clip)
                .ok_or(BundleConversionError::UnboundedFill)?
                .paint(paint.clone(), transform),
            Self::Scope { scope, root } => scope.finish(root, enclosing_clip),
        }
    }
}

struct Scope<'paint> {
    kind: ScopeKind,
    members: Vec<ScopeMember<'paint>>,
    content_extent: ContentExtent,
}

impl<'paint> Scope<'paint> {
    fn new(kind: ScopeKind) -> Self {
        Self {
            kind,
            members: Vec::new(),
            content_extent: ContentExtent::Empty,
        }
    }

    fn add(&mut self, member: ScopeMember<'paint>) {
        let (blend_mode, source_extent) = match &member {
            ScopeMember::Paint { clip, .. } => (
                BlendMode::SourceOver,
                ContentExtent::Unbounded.clipped(*clip),
            ),
            ScopeMember::Scope { scope, .. } => (
                scope.blend_mode(),
                scope.content_extent.clipped(scope.clip()),
            ),
        };
        self.content_extent = self.content_extent.composited(source_extent, blend_mode);
        self.members.push(member);
    }

    fn clip(&self) -> Option<Clip> {
        match &self.kind {
            ScopeKind::Clip(clip) => Some(*clip),
            ScopeKind::Layer { clip, .. } => *clip,
        }
    }

    fn should_emit(&self) -> bool {
        !self.members.is_empty() || clears_with_transparent_source(self.blend_mode())
    }

    fn blend_mode(&self) -> BlendMode {
        match self.kind {
            ScopeKind::Clip(_) => BlendMode::SourceOver,
            ScopeKind::Layer { blend_mode, .. } => blend_mode,
        }
    }

    fn root(&self) -> Option<Clip> {
        let content = Clip::enclosing(self.members.iter().filter_map(ScopeMember::root));
        let Some(mut clip) = self.clip() else {
            return match self.content_extent {
                ContentExtent::Empty => Some(content.unwrap_or_else(|| Clip::rectangle(None))),
                ContentExtent::Bounded => {
                    content.filter(|root| root.bounds.is_some_and(|bounds| !bounds.is_empty()))
                }
                ContentExtent::Unbounded => None,
            };
        };
        if !clears_with_transparent_source(self.blend_mode())
            && content.is_none_or(|root| root.bounds.is_none_or(|bounds| bounds.is_empty()))
        {
            clip.bounds = None;
        }
        Some(clip)
    }

    fn into_member(self) -> ScopeMember<'paint> {
        let root = self.root();
        ScopeMember::Scope { scope: self, root }
    }

    fn finish_clip(clip: Clip, mut members: Vec<Member>, blend_mode: BlendMode) -> Member {
        if clip.bounds.is_none_or(|bounds| bounds.is_empty()) {
            let mut root = clip.transparent();
            root.options = root.options.blend_mode(blend_mode);
            return root;
        }
        let mut root = if members
            .first()
            .is_some_and(|first| first.is_fill && first.can_inline())
        {
            members.remove(0)
        } else {
            clip.transparent()
        };
        if !members.is_empty() {
            root.children = members;
        }
        root.options = root.options.blend_mode(blend_mode);
        root.root = clip;
        root
    }

    fn finish_layer(mut members: Vec<Member>, blend_mode: BlendMode, root: Option<Clip>) -> Member {
        members.retain(|member| member.root.bounds.is_some_and(|bounds| !bounds.is_empty()));
        if members.len() == 1 {
            let mut member = members.pop().expect("one layer member is present");
            if blend_mode == BlendMode::SourceOver {
                return member;
            }
            if member.options.compositing.blend_mode == BlendMode::SourceOver {
                member.options = member.options.blend_mode(blend_mode);
                return member;
            }
            let mut root = member.root.transparent();
            root.options = root.options.blend_mode(blend_mode);
            members.push(member);
            root.children = members;
            return root;
        }
        let clip = root
            .or_else(|| Clip::enclosing(members.iter().map(|member| member.root)))
            .unwrap_or_else(|| Clip::rectangle(None));
        let mut root = clip.transparent();
        root.options = root.options.blend_mode(blend_mode);
        if !members.is_empty() {
            root.children = members;
        }
        root
    }

    fn finish(
        self,
        root: Option<Clip>,
        enclosing_clip: Option<Clip>,
    ) -> Result<Member, BundleConversionError> {
        let has_clip = self.clip().is_some();
        let blend_mode = self.blend_mode();
        let clip = if has_clip || !clears_with_transparent_source(blend_mode) {
            root.or(enclosing_clip)
        } else {
            enclosing_clip
        };
        if let Some(clip) = clip.filter(|clip| clip.bounds.is_none_or(|bounds| bounds.is_empty())) {
            return Ok(Self::finish_clip(clip, Vec::new(), blend_mode));
        }
        let members = self
            .members
            .into_iter()
            .map(|member| member.finish(clip))
            .collect::<Result<Vec<_>, _>>()?;
        let mut member = match clip {
            Some(clip) if has_clip || clears_with_transparent_source(blend_mode) => {
                Self::finish_clip(clip, members, blend_mode)
            }
            root => Self::finish_layer(members, blend_mode, root),
        };
        member.is_fill = false;
        Ok(member)
    }

    fn into_bundle(
        self,
        templates: impl ExactSizeIterator<Item = ClipTemplate>,
    ) -> Result<Bundle, BundleConversionError> {
        let clip = self.root();
        let bounds = clip
            .and_then(|clip| clip.bounds)
            .unwrap_or_else(MathRect::zero);
        let dimensions = (bounds.max.x.max(0.0), bounds.max.y.max(0.0));
        if clip.is_some_and(|clip| clip.bounds.is_none_or(|bounds| bounds.is_empty())) {
            return Ok(Bundle::new_with_bounds(dimensions));
        }
        let mut members = self
            .members
            .into_iter()
            .map(|member| member.finish(clip))
            .collect::<Result<Vec<_>, _>>()?;
        members.retain(|member| member.root.bounds.is_some_and(|bounds| !bounds.is_empty()));
        let mut remaining_uses = vec![0; templates.len()];
        {
            let mut pending: Vec<_> = members.iter().collect();
            while let Some(member) = pending.pop() {
                if let ClipGeometry::PathTemplate(template) = member.root.geometry {
                    remaining_uses[template] += 1;
                }
                pending.extend(&member.children);
            }
        }
        let mut path_bundles = Vec::with_capacity(remaining_uses.len());
        path_bundles.resize_with(remaining_uses.len(), || None);
        for template in templates {
            let index = template.index;
            if remaining_uses[index] != 0 {
                path_bundles[index] = Some(template.into_bundle()?);
            }
        }
        if members.len() == 1 {
            let (bundle, _) = members
                .pop()
                .expect("one glyph member is present")
                .build(&mut path_bundles, &mut remaining_uses)?;
            return Ok(bundle);
        }
        let mut bundle = Bundle::new_with_bounds(dimensions);
        for member in members {
            let (child, options) = member.build(&mut path_bundles, &mut remaining_uses)?;
            bundle.add_bundle(child, bundle.root(), options)?;
        }
        Ok(bundle)
    }
}

impl Glyph<'_> {
    /// Converts the glyph's clips, paints and blend scopes to a reusable bundle.
    /// Transforms must be affine in two dimensions. Foreground opacity other than
    /// zero or one is not applied yet.
    /// Blend modes that change the destination for a transparent source use the
    /// enclosing scope's extent.
    /// Up to 128 clip and layer scopes may be nested.
    ///
    /// Returns an error for invalid paths, transforms or unbalanced scopes, or a
    /// fill with no bounded enclosing extent. Geometry is prepared when the bundle is loaded.
    pub fn to_bundle(&self) -> Result<Bundle, BundleConversionError> {
        let mut clip_templates = HashMap::default();
        let mut transforms = Vec::new();
        let mut transform = Transform2D::identity();
        let mut parents = Vec::new();
        let mut scope = Scope::new(ScopeKind::Layer {
            blend_mode: BlendMode::SourceOver,
            clip: None,
        });
        for command in self.commands {
            if matches!(
                command,
                PaintCommand::PushClip { .. } | PaintCommand::PushLayer(_)
            ) && parents.len() >= MAX_SCOPE_NESTING
            {
                return Err(BundleConversionError::ExcessiveNesting);
            }
            match command {
                PaintCommand::PushTransform(local) => {
                    transforms.push(transform);
                    transform = affine_transform(*local)?.then(&transform);
                    if !transform.to_array().iter().all(|value| value.is_finite()) {
                        return Err(BundleConversionError::InvalidTransform);
                    }
                }
                PaintCommand::PopTransform => {
                    transform = transforms
                        .pop()
                        .ok_or(BundleConversionError::UnbalancedCommands)?;
                }
                PaintCommand::PushClip {
                    path_events,
                    fill_rule,
                } => {
                    let key = (
                        path_events.start,
                        path_events.end,
                        *fill_rule == FillRule::EvenOdd,
                    );
                    let next_template_index = clip_templates.len();
                    let clip_template = match clip_templates.entry(key) {
                        Entry::Occupied(entry) => entry.into_mut(),
                        Entry::Vacant(entry) => {
                            let events =
                                self.path_events.get(path_events.clone()).ok_or_else(|| {
                                    BundleConversionError::InvalidPathRange(path_events.clone())
                                })?;
                            entry.insert(ClipTemplate::new(
                                next_template_index,
                                events,
                                *fill_rule,
                            )?)
                        }
                    };
                    let clip = clip_template.placed(transform)?;
                    parents.push(mem::replace(&mut scope, Scope::new(ScopeKind::Clip(clip))));
                }
                PaintCommand::PushLayer(mode) => {
                    let layer = Scope::new(ScopeKind::Layer {
                        blend_mode: *mode,
                        clip: scope.clip(),
                    });
                    parents.push(mem::replace(&mut scope, layer));
                }
                PaintCommand::Fill(paint) => {
                    let clip = scope.clip();
                    scope.add(ScopeMember::Paint {
                        paint,
                        transform,
                        clip,
                    });
                }
                PaintCommand::PopClip | PaintCommand::PopLayer => {
                    if !matches!(
                        (&scope.kind, command),
                        (ScopeKind::Clip(_), PaintCommand::PopClip)
                            | (ScopeKind::Layer { .. }, PaintCommand::PopLayer)
                    ) {
                        return Err(BundleConversionError::UnbalancedCommands);
                    }
                    let parent = parents
                        .pop()
                        .ok_or(BundleConversionError::UnbalancedCommands)?;
                    let closed = mem::replace(&mut scope, parent);
                    if closed.should_emit() {
                        scope.add(closed.into_member());
                    }
                }
            }
        }
        if !parents.is_empty() || !transforms.is_empty() {
            return Err(BundleConversionError::UnbalancedCommands);
        }
        scope.into_bundle(clip_templates.into_values())
    }
}

#[cfg(test)]
mod tests;
