use crate::commands::{
    CaptureSource, ClipDraw, ClipGeometry, IntermediateTextureId, RenderOperation,
    ShapeTextureSource, Target, TextureComposite,
};
use crate::core::effect::{BackdropEffectConfig, SubtreeEffectConfig};
use crate::core::shape::{CachedShapeHandle, ShapeResources};
use crate::core::{BlendMode, EffectId, UnsignedPhysicalRect, Viewport};
use crate::planner::commands::TraversalCommands;
use crate::planner::draws::{DrawPlanner, DrawPlanningInput};
use crate::planner::tests::RecordedCommands;
use crate::planner::TextureIdAllocator;
use crate::scene_state::content_captures::ContentCaptureData;
use crate::scene_state::effects::argument_storage::{
    EffectParameterStorage, EffectTextureIdsStorage,
};
use crate::scene_state::effects::{BackdropEffectInstance, EffectInstance, SubtreeEffectInstance};
use crate::scene_state::types::CachedShapeDrawData;
use crate::scene_state::types::{ClipRectDrawData, DrawTreeNode};
use crate::{Shape, ShapeDrawOptions, Size};
use ahash::{HashMap, HashMapExt};
use easy_tree::Tree;
use std::mem;

#[derive(Debug, PartialEq, Eq)]
enum Command {
    Begin(Option<usize>),
    End,
    Capture(usize),
    Effect(EffectId, usize, usize),
    Composite(usize),
}

fn planned_index(texture: IntermediateTextureId) -> usize {
    let IntermediateTextureId::Planned(index) = texture else {
        panic!("capture resources must use planned texture IDs");
    };
    index
}

fn target_texture(target: Target) -> Option<IntermediateTextureId> {
    match target {
        Target::Surface => None,
        Target::Texture { texture, .. } => Some(texture),
        Target::Mask(mask) => Some(mask.texture),
    }
}

/// Checks resource dependencies in the yielded command order.
fn validate_dependencies(plan: &RecordedCommands) {
    let mut produced = Vec::new();
    let mut targets = Vec::new();
    let mut surface_count = 0;
    for command in &plan.instructions {
        match &command.operation {
            RenderOperation::BeginTarget(target) => {
                if matches!(target, Target::Surface) {
                    surface_count += 1;
                }
                if let Some(texture) = target_texture(*target) {
                    assert_eq!(planned_index(texture), produced.len());
                    produced.push(false);
                }
                targets.push(*target);
            }
            RenderOperation::EndTarget => {
                if let Some(texture) = target_texture(targets.pop().unwrap()) {
                    produced[planned_index(texture)] = true;
                }
            }
            RenderOperation::ApplyEffect(effect) => {
                for texture in [
                    effect.inputs.mask,
                    effect.inputs.backdrop,
                    effect.inputs.content,
                ]
                .into_iter()
                .flatten()
                {
                    assert!(produced[planned_index(texture)]);
                }
                assert_eq!(planned_index(effect.output), produced.len());
                produced.push(true);
            }
            RenderOperation::Capture(capture) => {
                assert!(!targets.is_empty());
                if let CaptureSource::Layered { base, .. } = capture.source {
                    assert!(produced[planned_index(base)]);
                }
                assert_eq!(planned_index(capture.output), produced.len());
                produced.push(true);
            }
            operation => {
                assert!(!targets.is_empty());
                let texture = match operation {
                    RenderOperation::CompositeTexture(composite) => Some(composite.source),
                    RenderOperation::DrawShape(draw)
                    | RenderOperation::DrawShapeAndIncrementStencil(ClipDraw {
                        geometry: ClipGeometry::Shape(draw),
                        ..
                    }) => draw
                        .material
                        .under_fill_texture
                        .and_then(|layer| match layer.source {
                            ShapeTextureSource::Intermediate(texture) => Some(texture),
                            _ => None,
                        }),
                    _ => None,
                };
                if let Some(IntermediateTextureId::Planned(index)) = texture {
                    assert!(produced[index]);
                }
            }
        }
    }
    assert!(targets.is_empty());
    assert_eq!(surface_count, 1);
    assert!(produced.into_iter().all(|is_produced| is_produced));
}

fn snapshot(plan: &RecordedCommands) -> Vec<Command> {
    plan.instructions
        .iter()
        .map(|command| match &command.operation {
            RenderOperation::BeginTarget(Target::Texture { texture, .. }) => {
                Command::Begin(Some(planned_index(*texture)))
            }
            RenderOperation::BeginTarget(Target::Surface) => Command::Begin(None),
            RenderOperation::EndTarget => Command::End,
            RenderOperation::Capture(capture) => Command::Capture(planned_index(capture.output)),
            RenderOperation::ApplyEffect(effect) => Command::Effect(
                effect.effect_id,
                planned_index(effect.inputs.content.or(effect.inputs.backdrop).unwrap()),
                planned_index(effect.output),
            ),
            RenderOperation::CompositeTexture(composite) => {
                Command::Composite(planned_index(composite.source))
            }
            _ => panic!("unexpected command in clip-only scene"),
        })
        .collect()
}

struct Scene {
    parameters_storage: EffectParameterStorage,
    texture_ids_storage: EffectTextureIdsStorage,
    tree: Tree<DrawTreeNode>,
    content_captures: HashMap<usize, ContentCaptureData>,
    backdrops: HashMap<usize, BackdropEffectInstance>,
    shapes: HashMap<usize, TextureComposite>,
    scale_factor: f64,
}

impl Scene {
    fn new() -> Self {
        Self {
            parameters_storage: EffectParameterStorage::default(),
            texture_ids_storage: EffectTextureIdsStorage::default(),
            tree: Tree::new(),
            content_captures: HashMap::new(),
            backdrops: HashMap::new(),
            shapes: HashMap::new(),
            scale_factor: 1.0,
        }
    }

    fn add(&mut self, parent: Option<usize>) -> usize {
        let node = DrawTreeNode::ClipRect(ClipRectDrawData::new(
            [(0.0, 0.0), (100.0, 100.0)],
            None,
            true,
        ));
        if let Some(parent) = parent {
            self.tree.add_child(parent, node)
        } else {
            self.tree.add_node(node)
        }
    }

    fn add_with_subtree_effect(&mut self, parent: Option<usize>, effect_id: EffectId) -> usize {
        let node = self.add(parent);
        self.attach_subtree_effect(node, effect_id, SubtreeEffectConfig::default());
        node
    }

    fn attach_subtree_effect(
        &mut self,
        node: usize,
        effect_id: EffectId,
        config: SubtreeEffectConfig,
    ) {
        self.content_captures.insert(
            node,
            ContentCaptureData::new(
                Some(SubtreeEffectInstance {
                    needs_backdrop: false,
                    effect_id,
                    parameters: self.parameters_storage.store(&effect_id.0.to_le_bytes()),
                    textures: self.texture_ids_storage.store(&[]),
                    config,
                }),
                self.tree.get(node).unwrap(),
                None,
                Viewport {
                    physical_size: (100, 100),
                    scale_factor: self.scale_factor,
                },
                4096,
            ),
        );
    }

    fn backdrop(&mut self, parent: usize) -> usize {
        let shape = CachedShapeHandle::new(
            &Shape::rect([(10.0, 10.0), (40.0, 40.0)]),
            &mut ShapeResources::new(),
            None,
        )
        .unwrap();
        let node = self.tree.add_child(
            parent,
            DrawTreeNode::CachedShape(CachedShapeDrawData::new(shape, ShapeDrawOptions::new())),
        );
        self.backdrops.insert(
            node,
            BackdropEffectInstance::new(
                EffectInstance {
                    effect_id: EffectId(99),
                    parameters: self.parameters_storage.store(&[9; 4]),
                    textures: self.texture_ids_storage.store(&[]),
                },
                BackdropEffectConfig::new().padding(4.0).downsample(0.5),
                self.tree.get(node).unwrap().logical_screen_bounds(),
                Viewport {
                    physical_size: (100, 100),
                    scale_factor: self.scale_factor,
                },
                1024,
            ),
        );
        node
    }

    fn input(&self) -> DrawPlanningInput<'_, '_> {
        DrawPlanningInput {
            tree: &self.tree,
            parameters_storage: &self.parameters_storage,
            texture_ids_storage: &self.texture_ids_storage,
            content_captures: &self.content_captures,
            backdrop_effects: &self.backdrops,
            shape_mask_effects: &self.shapes,
            scale_factor: self.scale_factor,
            physical_size: Size::new(100, 100),
            damaged_region: Some(
                UnsignedPhysicalRect::from_size(Size::new(100, 100)).to_f32()
                    / self.scale_factor as f32,
            ),
        }
    }

    fn plan<'scene>(
        &'scene self,
        planner: &mut DrawPlanner,
        output: &mut RecordedCommands<'scene>,
    ) {
        output.clear_commands();
        output.push(RenderOperation::BeginTarget(Target::Surface));
        let input = self.input();
        planner.start(&input);
        let mut commands = TraversalCommands::default();
        let mut texture_ids = TextureIdAllocator::default();
        while planner.advance(&input, &mut commands, &mut texture_ids) {
            output.instructions.extend(mem::take(&mut commands));
        }
        output.push(RenderOperation::EndTarget);
    }
}

#[test]
fn nested_captures_close_into_their_parent_targets() {
    let mut output = RecordedCommands::default();
    let mut scene = Scene::new();
    let outer = scene.add_with_subtree_effect(None, EffectId(1));
    let inner = scene.add_with_subtree_effect(Some(outer), EffectId(2));
    scene.add_with_subtree_effect(Some(inner), EffectId(3));
    scene.plan(&mut DrawPlanner::default(), &mut output);
    validate_dependencies(&output);
    let blend_modes: Vec<_> = output
        .instructions
        .iter()
        .filter_map(|command| match command.operation {
            RenderOperation::CompositeTexture(composite) => Some(composite.blend_mode),
            _ => None,
        })
        .collect();
    assert_eq!(blend_modes, [BlendMode::SourceOver; 3]);
    assert_eq!(
        snapshot(&output),
        [
            Command::Begin(None),
            Command::Begin(Some(0)),
            Command::Begin(Some(1)),
            Command::Begin(Some(2)),
            Command::End,
            Command::Effect(EffectId(3), 2, 3),
            Command::Composite(3),
            Command::End,
            Command::Effect(EffectId(2), 1, 4),
            Command::Composite(4),
            Command::End,
            Command::Effect(EffectId(1), 0, 5),
            Command::Composite(5),
            Command::End,
        ]
    );
    let effects = output
        .instructions
        .iter()
        .map(|command| &command.operation)
        .filter_map(|operation| {
            if let RenderOperation::ApplyEffect(effect) = operation {
                Some(effect)
            } else {
                None
            }
        });
    for effect in effects {
        assert_eq!(effect.parameters.bytes, effect.effect_id.0.to_le_bytes());
    }
}

#[test]
fn uneven_captures_resume_the_parent_between_siblings() {
    let mut output = RecordedCommands::default();
    let mut scene = Scene::new();
    let root = scene.add(None);
    let first = scene.add_with_subtree_effect(Some(root), EffectId(1));
    let inner = scene.add_with_subtree_effect(Some(first), EffectId(2));
    scene.add_with_subtree_effect(Some(inner), EffectId(3));
    scene.add_with_subtree_effect(Some(root), EffectId(4));
    scene.plan(&mut DrawPlanner::default(), &mut output);
    validate_dependencies(&output);
    assert_eq!(
        snapshot(&output),
        [
            Command::Begin(None),
            Command::Begin(Some(0)),
            Command::Begin(Some(1)),
            Command::Begin(Some(2)),
            Command::End,
            Command::Effect(EffectId(3), 2, 3),
            Command::Composite(3),
            Command::End,
            Command::Effect(EffectId(2), 1, 4),
            Command::Composite(4),
            Command::End,
            Command::Effect(EffectId(1), 0, 5),
            Command::Composite(5),
            Command::Begin(Some(6)),
            Command::End,
            Command::Effect(EffectId(4), 6, 7),
            Command::Composite(7),
            Command::End,
        ]
    );
}

#[test]
fn layered_backdrop_sources_capture_preceding_parent_content() {
    let mut output = RecordedCommands::default();
    let mut scene = Scene::new();
    let root = scene.add(None);
    scene.backdrop(root);
    let outer = scene.add_with_subtree_effect(Some(root), EffectId(1));
    scene.backdrop(outer);
    let inner = scene.add_with_subtree_effect(Some(outer), EffectId(2));
    scene.backdrop(inner);
    scene.backdrop(root);
    scene.plan(&mut DrawPlanner::default(), &mut output);
    validate_dependencies(&output);
    let captures: Vec<_> = output
        .instructions
        .windows(2)
        .filter_map(
            |commands| match (&commands[0].operation, &commands[1].operation) {
                (RenderOperation::Capture(capture), RenderOperation::ApplyEffect(effect))
                    if effect.effect_id == EffectId(99) =>
                {
                    Some(capture)
                }
                _ => None,
            },
        )
        .collect();
    assert_eq!(captures.len(), 4);
    assert_eq!(captures[0].source, CaptureSource::Target);
    assert_eq!(
        captures[1].source,
        CaptureSource::Layered {
            base: IntermediateTextureId::Planned(2),
            origin: [6, 6],
        }
    );
    assert_eq!(
        captures[2].source,
        CaptureSource::Layered {
            base: IntermediateTextureId::Planned(6),
            origin: [6, 6],
        }
    );
    assert_eq!(captures[3].source, CaptureSource::Target);
    for capture in &captures {
        assert_eq!(capture.sampling_size, Size::new(19, 19));
    }
    let background_sources: Vec<_> = output
        .instructions
        .iter()
        .filter_map(|command| match command.operation {
            RenderOperation::Capture(capture)
                if capture.output == IntermediateTextureId::Planned(2)
                    || capture.output == IntermediateTextureId::Planned(6) =>
            {
                Some(capture.source)
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        background_sources,
        [CaptureSource::Target, captures[1].source]
    );
}

#[test]
fn queue_rebuilds_reuse_scheduling_storage_and_empty_scenes_clear_the_surface() {
    let mut planner = DrawPlanner::default();
    let mut scene = Scene::new();
    let node_id = scene.add_with_subtree_effect(None, EffectId(1));
    scene.backdrop(node_id);
    let mut output = RecordedCommands::default();
    scene.plan(&mut planner, &mut output);
    let capacities = (
        planner.subtree_backdrop_regions.capacity(),
        planner.node_order.capacity(),
    );
    for _ in 0..3 {
        let mut rebuilt = Scene::new();
        let node_id = rebuilt.add_with_subtree_effect(None, EffectId(7));
        rebuilt.backdrop(node_id);
        let mut output = RecordedCommands::default();
        rebuilt.plan(&mut planner, &mut output);
        validate_dependencies(&output);
        assert_eq!(
            capacities,
            (
                planner.subtree_backdrop_regions.capacity(),
                planner.node_order.capacity()
            )
        );
    }
    let empty = Scene::new();
    let mut output = RecordedCommands::default();
    empty.plan(&mut planner, &mut output);
    validate_dependencies(&output);
    assert_eq!(snapshot(&output), [Command::Begin(None), Command::End]);
    assert!(planner.subtree_backdrop_regions.is_empty());
}

mod bounds;
mod destinations;
mod eligibility;
