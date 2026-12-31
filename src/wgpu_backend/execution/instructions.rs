use super::clipping::{self, ClipScope};
use super::draws::DrawPass;
use super::effects::instructions::{execute_effect, EffectContext};
use super::effects::EffectExecutionResources;
use super::leaf_batches::LeafBatch;
use super::render_pass::RenderPass;
use super::shape_mask_effects::ShapeMaskEffectExecutionResources;
use super::shapes::ShapeExecutionResources;
use super::target_uniforms;
use super::targets::{ActiveTarget, SurfaceTarget};
use super::textures::{IntermediateTextureResources, PlannedTexture};
use crate::commands::{
    ClipGeometry, DrawClip, IntermediateTextureId, RenderCommand, RenderOperation, ShapeDraw,
    Target, TexturePlacement,
};
use crate::core::vertex::{InstanceTransform, TextureUvTransform};
use crate::core::{BlendMode, UnsignedPhysicalRect, Viewport};
#[cfg(feature = "render_metrics")]
use crate::wgpu_backend::metrics::{PipelineSwitchCounts, ShapeMaskEffectCacheMetrics};
use crate::wgpu_backend::resources::{Buffers, RendererPipelineResources};
use crate::wgpu_backend::types::BackdropContext;
use std::mem;
use wgpu::{CommandEncoder, Device, Queue, TextureFormat};

pub(in crate::wgpu_backend) struct ExecutionContext<'a> {
    pub viewport: Viewport,
    pub device: &'a Device,
    pub queue: &'a Queue,
    pub pipelines: &'a RendererPipelineResources,
    pub effects: EffectContext<'a>,
    pub backdrops: BackdropContext<'a>,
    pub format: TextureFormat,
    pub sample_count: u32,
}

pub(in crate::wgpu_backend) struct ExecutionResources<'a> {
    pub context: &'a ExecutionContext<'a>,
    pub buffers: &'a Buffers,
    pub shapes: &'a mut ShapeExecutionResources,
    pub effects: &'a mut EffectExecutionResources,
    pub textures: &'a mut IntermediateTextureResources,
    #[cfg(feature = "render_metrics")]
    pub shape_mask_effect_metrics: &'a mut ShapeMaskEffectCacheMetrics,
}

#[derive(Default)]
pub(in crate::wgpu_backend) struct ExecutionMetrics {
    #[cfg(feature = "render_metrics")]
    pub pipeline_switches: PipelineSwitchCounts,
}

impl ExecutionMetrics {
    fn accumulate(&mut self, _pass: &RenderPass<'_>) {
        #[cfg(feature = "render_metrics")]
        self.pipeline_switches
            .accumulate(&_pass.pipeline_switch_counts());
    }
}

impl ExecutionResources<'_> {
    fn mask_resources(&mut self) -> ShapeMaskEffectExecutionResources<'_> {
        let effects = &self.context.effects;
        ShapeMaskEffectExecutionResources {
            device: self.context.device,
            queue: self.context.queue,
            registry: effects.registry,
            sampler: effects.sampler,
            composite_layout: &self.context.pipelines.shapes.layouts.background_texture,
            format: self.context.format,
            pipelines: &self.context.pipelines.shape_mask_effects,
            shape_pipelines: &self.context.pipelines.shapes,
            buffers: self.buffers,
            shapes: self.shapes,
            effects: self.effects,
            textures: self.textures,
            #[cfg(feature = "render_metrics")]
            metrics: self.shape_mask_effect_metrics,
        }
    }

    fn begin_target(
        &mut self,
        encoder: &mut CommandEncoder,
        target: Target,
        surface: &SurfaceTarget<'_>,
    ) {
        let texture = match target {
            Target::Surface => {
                assert!(
                    self.textures.active_targets.is_empty(),
                    "the surface is the root target"
                );
                None
            }
            Target::Texture {
                texture, bounds, ..
            } => {
                self.textures.reserve_planned(texture);
                let size = bounds.size().to_u32();
                Some(self.textures.pool.acquire_with_depth(
                    self.context.device,
                    size.width,
                    size.height,
                    self.context.format,
                    self.context.sample_count,
                ))
            }
            Target::Mask(mask) => {
                self.textures.reserve_planned(mask.texture);
                None
            }
        };
        let uniform_index = if matches!(target, Target::Mask(_)) {
            None
        } else {
            let pipelines = &self.context.pipelines.shapes;
            let mut uniforms = pipelines.and_uniforms;
            if let Target::Texture { bounds, .. } = target {
                uniforms.canvas_size = bounds
                    .size()
                    .to_f32()
                    .to_array()
                    .map(|value| value / uniforms.scale_factor);
                uniforms.target_origin = bounds.min.to_f32().to_array();
            }
            let index = self.textures.target_uniforms.prepare(
                self.context.device,
                self.context.queue,
                uniforms,
            );
            // Surface uniforms are initialized on resize and restored after child targets.
            if matches!(target, Target::Texture { .. }) {
                target_uniforms::activate(
                    encoder,
                    self.textures.target_uniforms.buffer(index),
                    pipelines,
                );
            }
            Some(index)
        };
        let clips = self.textures.clip_scopes.pop().unwrap_or_default();
        self.textures.active_targets.push(ActiveTarget {
            clips,
            coverage: None,
            stencil_reference: 0,
            target,
            texture,
            uniform_index,
            needs_clear: if matches!(target, Target::Surface) {
                surface.output.needs_clear
            } else {
                true
            },
        });
    }

    fn end_target(&mut self, encoder: &mut CommandEncoder, surface: &SurfaceTarget<'_>) {
        let target = self
            .textures
            .active_targets
            .pop()
            .expect("EndTarget requires an open target");
        assert!(target.clips.is_empty(), "target must close its clip scopes");
        if matches!(target.target, Target::Mask(_)) {
            assert!(!target.needs_clear, "mask target must produce its coverage");
            self.textures.clip_scopes.push(target.clips);
            return;
        }
        target.attachments(surface).clear_if_needed(encoder);
        self.textures.clip_scopes.push(target.clips);
        if let Target::Texture { texture, .. } = target.target {
            let mut output = target.texture.expect("target owns its texture");
            let context = &self.context.effects;
            output.composite_bind_group(context.device, context.composite_layout, context.sampler);
            self.textures.insert_planned(texture, output);
        }
        if let Some(index) = self
            .textures
            .active_targets
            .last()
            .and_then(|target| target.uniform_index)
        {
            target_uniforms::activate(
                encoder,
                self.textures.target_uniforms.buffer(index),
                &self.context.pipelines.shapes,
            );
        }
    }
}

fn should_end_draw_pass(command: &RenderCommand, has_clip_mask: bool) -> bool {
    match command.operation {
        RenderOperation::DrawShape(draw) => draw.material.under_fill_texture.is_some(),
        RenderOperation::DrawShapeAndIncrementStencil(draw) => matches!(draw.geometry,
            ClipGeometry::Shape(shape) if shape.material.under_fill_texture.is_some()),
        RenderOperation::CompositeTexture(composite) => {
            composite.requires_destination_texture(has_clip_mask)
        }
        RenderOperation::DecrementStencil(_) => false,
        _ => true,
    }
}

fn prepare_shape_draw(
    pass: &mut DrawPass<'_, '_>,
    draw: ShapeDraw,
    shapes: &mut ShapeExecutionResources,
    context: &ExecutionContext<'_>,
) {
    // Under-fill textures need the gradient before the pass starts for the buffer copy.
    if draw.material.has_gradient_fill && draw.material.under_fill_texture.is_none() {
        shapes.prepare_gradient(draw.id, context);
    }
    pass.prepared_clip_mask = pass.clip_coverage.as_ref().and_then(|clip| {
        let is_fully_inside =
            shapes.draws[&draw.id.0]
                .path_coverage
                .as_ref()
                .is_some_and(|source| {
                    let bounds = source
                        .allocation
                        .raster()
                        .bounds
                        .to_i32()
                        .translate(source.translation.map(|value| value as i32).into());
                    clip.covers_rect(bounds)
                });
        (!is_fully_inside).then(|| {
            shapes
                .clip_coverage
                .prepare_mask_buffer(clip, context.device, context.queue)
        })
    });
}

fn execute_draw_command(
    pass: &mut DrawPass<'_, '_>,
    command: RenderCommand,
    shapes: &mut ShapeExecutionResources,
    context: &ExecutionContext<'_>,
    pending_batch: &mut Option<LeafBatch>,
    scopes: &mut Vec<ClipScope>,
) {
    let effective_clip = DrawClip {
        scissor: command.clip.scissor,
        stencil_reference: pass.stencil_reference,
    };
    match command.operation {
        RenderOperation::DrawShape(draw) => {
            prepare_shape_draw(pass, draw, shapes, context);
            pass.queue_leaf_draw(draw, effective_clip, shapes, pending_batch);
        }
        RenderOperation::DrawShapeAndIncrementStencil(draw) => {
            pass.flush_leaf_batch(pending_batch);
            let combined = clipping::resolve_clip_coverage(
                shapes,
                context,
                draw.geometry,
                command.clip.scissor,
                pass.clip_coverage.as_ref(),
            );
            let previous_stencil = pass.stencil_reference;
            if let ClipGeometry::Shape(shape) = draw.geometry {
                prepare_shape_draw(pass, shape, shapes, context);
                if combined.is_some() {
                    if !shapes.has_transparent_paint(shape) {
                        pass.set_scissor(effective_clip.scissor);
                        pass.draw_shape(
                            previous_stencil,
                            shape.material,
                            shapes.draw_resources(shape.id),
                        );
                    }
                } else {
                    pass.set_scissor(effective_clip.scissor);
                    pass.draw_shape_and_increment_stencil(
                        previous_stencil,
                        shape.material,
                        shapes.draw_resources(shape.id),
                    );
                    pass.stencil_reference += 1;
                }
            }
            scopes.push(ClipScope {
                previous_coverage: pass.clip_coverage.take(),
                previous_stencil,
            });
            pass.clip_coverage = combined.or_else(|| {
                scopes
                    .last()
                    .and_then(|scope| scope.previous_coverage.clone())
            });
        }
        RenderOperation::DecrementStencil(draw) => {
            pass.flush_leaf_batch(pending_batch);
            let scope = scopes.pop().expect("clip scopes are balanced");
            if pass.stencil_reference != scope.previous_stencil {
                let ClipGeometry::Shape(shape) = draw.geometry else {
                    unreachable!("rectangle clips use coverage")
                };
                pass.prepared_clip_mask = None;
                pass.set_scissor(effective_clip.scissor);
                pass.decrement_stencil(pass.stencil_reference, shapes.draw_resources(shape.id));
            }
            pass.stencil_reference = scope.previous_stencil;
            pass.clip_coverage = scope.previous_coverage;
        }
        RenderOperation::CompositeTexture(mut composite) => {
            pass.flush_leaf_batch(pending_batch);
            pass.prepared_clip_mask = pass.clip_coverage.as_ref().map(|clip| {
                shapes
                    .clip_coverage
                    .prepare_mask_buffer(clip, context.device, context.queue)
            });
            if matches!(composite.placement, TexturePlacement::Target)
                && pass.prepared_clip_mask.is_some()
            {
                let bounds = pass
                    .target_clip
                    .map(|(bounds, _)| bounds)
                    .unwrap_or_else(|| {
                        UnsignedPhysicalRect::from_size(context.viewport.physical_size.into())
                            .to_i32()
                    });
                let scale = context.viewport.scale_factor as f32;
                composite.placement = TexturePlacement::Local {
                    transform: InstanceTransform::affine_2d(
                        bounds.width() as f32 / scale,
                        0.0,
                        0.0,
                        bounds.height() as f32 / scale,
                        bounds.min.x as f32 / scale,
                        bounds.min.y as f32 / scale,
                    ),
                    sampling: TextureUvTransform::IDENTITY,
                };
            }
            if composite.blend_mode != BlendMode::SourceOver {
                pass.composite_blended_texture(
                    composite,
                    effective_clip,
                    &mut shapes.composites,
                    context.device,
                    context.queue,
                );
            } else {
                match composite.placement {
                    TexturePlacement::Target => {
                        pass.set_scissor(effective_clip.scissor);
                        pass.composite_texture(effective_clip.stencil_reference, composite.source);
                    }
                    TexturePlacement::Local { .. } => pass.composite_local_texture(
                        composite,
                        effective_clip,
                        &mut shapes.composites,
                        context.device,
                        context.queue,
                    ),
                }
            }
        }
        _ => unreachable!("draw passes execute only draw commands"),
    }
}

/// Returns a consumed command that still needs execution after this pass closes.
fn execute_draw_pass<'scene>(
    encoder: &mut CommandEncoder,
    pending_command: RenderCommand<'scene>,
    commands: &mut impl Iterator<Item = RenderCommand<'scene>>,
    surface: &SurfaceTarget<'_>,
    resources: &mut ExecutionResources<'_>,
    metrics: &mut ExecutionMetrics,
) -> Option<RenderCommand<'scene>> {
    let material_draw = match pending_command.operation {
        RenderOperation::DrawShape(draw) => Some(draw),
        RenderOperation::DrawShapeAndIncrementStencil(draw) => match draw.geometry {
            ClipGeometry::Shape(shape) => Some(shape),
            _ => None,
        },
        _ => None,
    };
    if let Some(draw) = material_draw {
        resources.shapes.prepare_texture_material(
            encoder,
            draw,
            resources.context,
            resources.textures,
        );
    }
    let target = resources
        .textures
        .active_targets
        .last_mut()
        .expect("draw requires an open target");
    let coverage = target.coverage.take();
    let stencil_reference = target.stencil_reference;
    let mut scopes = mem::take(&mut target.clips);
    let mut attachments = target.attachments(surface);
    let blend_destination = match pending_command.operation {
        RenderOperation::CompositeTexture(composite)
            if composite.requires_destination_texture(coverage.is_some()) =>
        {
            attachments.clear_if_needed(encoder);
            Some(
                resources.shapes.composites.destination_snapshots.prepare(
                    resources.context.device,
                    encoder,
                    attachments.color_texture(),
                    &resources
                        .context
                        .pipelines
                        .blending
                        .destination_texture_layout,
                ),
            )
        }
        _ => None,
    };
    let root_scissor = matches!(target.target, Target::Surface).then_some(surface.root_scissor);
    let target_clip = match target.target {
        Target::Texture {
            bounds,
            draw_scissor,
            ..
        } => Some((bounds, draw_scissor)),
        _ => None,
    };
    let mut render_pass = RenderPass::new(attachments.begin_pass(encoder, "command_draws"));
    target.needs_clear = false;
    let mut pass = DrawPass {
        blend_destination,
        clip_coverage: coverage,
        prepared_clip_mask: None,
        stencil_reference,
        device: resources.context.device,
        root_scissor,
        target_clip,
        render_pass: &mut render_pass,
        pipelines: resources.context.pipelines,
        buffers: resources.buffers,
        textures: resources.textures,
    };
    let mut pending_batch = None;
    execute_draw_command(
        &mut pass,
        pending_command,
        resources.shapes,
        resources.context,
        &mut pending_batch,
        &mut scopes,
    );
    let mut next_command = None;
    for command in commands {
        if should_end_draw_pass(&command, pass.clip_coverage.is_some()) {
            next_command = Some(command);
            break;
        }
        execute_draw_command(
            &mut pass,
            command,
            resources.shapes,
            resources.context,
            &mut pending_batch,
            &mut scopes,
        );
    }
    pass.flush_leaf_batch(&mut pending_batch);
    metrics.accumulate(pass.render_pass);
    let coverage = pass.clip_coverage.take();
    let stencil_reference = pass.stencil_reference;
    drop(pass);
    let target = resources
        .textures
        .active_targets
        .last_mut()
        .expect("draw requires a target");
    target.coverage = coverage;
    target.stencil_reference = stencil_reference;
    target.clips = scopes;
    next_command
}

pub(in crate::wgpu_backend) fn execute_commands<'scene>(
    encoder: &mut CommandEncoder,
    mut commands: impl Iterator<Item = RenderCommand<'scene>>,
    surface: SurfaceTarget<'_>,
    mut resources: ExecutionResources<'_>,
) -> ExecutionMetrics {
    let mut metrics = ExecutionMetrics::default();
    resources.shapes.composites.begin_render();
    resources.textures.target_uniforms.begin_render();
    resources.textures.clip_bindings.begin_render();
    let mut pending_command = commands.next();
    while let Some(command) = pending_command {
        match &command.operation {
            RenderOperation::BeginTarget(target) => {
                resources.begin_target(encoder, *target, &surface)
            }
            RenderOperation::EndTarget => resources.end_target(encoder, &surface),
            RenderOperation::DrawShapeMask(draw) => {
                let target = resources
                    .textures
                    .active_targets
                    .last_mut()
                    .expect("mask requires a target");
                let Target::Mask(mask) = target.target else {
                    unreachable!("mask draw requires a mask target")
                };
                assert!(
                    target.needs_clear,
                    "a mask command produces the whole coverage texture"
                );
                target.needs_clear = false;
                let mask = resources.mask_resources().draw_mask(encoder, mask, *draw);
                resources.textures.insert_mask(mask);
            }
            RenderOperation::ApplyEffect(effect) => {
                let mask = if let Some(IntermediateTextureId::Planned(index)) = effect.inputs.mask {
                    match resources.textures.planned[index] {
                        PlannedTexture::Mask(index) => {
                            Some(resources.textures.masks[index].clone())
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(mask) = mask {
                    resources
                        .mask_resources()
                        .apply_effect(encoder, effect, mask);
                } else {
                    execute_effect(
                        encoder,
                        effect,
                        &resources.context.effects,
                        true,
                        resources.effects,
                        resources.textures,
                    );
                }
            }
            RenderOperation::Capture(capture) => resources.capture(encoder, *capture, &surface),
            RenderOperation::DrawShape(_)
            | RenderOperation::DrawShapeAndIncrementStencil(_)
            | RenderOperation::DecrementStencil(_)
            | RenderOperation::CompositeTexture(_) => {
                pending_command = execute_draw_pass(
                    encoder,
                    command,
                    &mut commands,
                    &surface,
                    &mut resources,
                    &mut metrics,
                );
                continue;
            }
        }
        pending_command = commands.next();
    }
    assert!(
        resources.textures.active_targets.is_empty(),
        "command stream must close every target"
    );
    resources.textures.finish_plan();
    resources
        .shapes
        .composites
        .destination_snapshots
        .finish_render();
    metrics
}
