use crate::commands::ShapeTextureSource;
use crate::core::vertex::{CustomVertex, InstanceTransform};
use crate::wgpu_backend::pipeline;
use crate::wgpu_backend::resources::ShapePipelines;
use crate::wgpu_backend::vertex::{InstanceColor, InstanceMetadata};
use smallvec::{smallvec, SmallVec};
use std::sync::{Arc, OnceLock};
use wgpu::{
    BindGroupLayout, BlendState, ColorTargetState, ColorWrites, Device, FragmentState,
    MultisampleState, PipelineCompilationOptions, PipelineLayout, PipelineLayoutDescriptor,
    RenderPipeline, RenderPipelineDescriptor, ShaderModule, ShaderModuleDescriptor, ShaderSource,
    TextureFormat, VertexBufferLayout, VertexState,
};

pub(super) fn gradient_dither_range(format: TextureFormat) -> f64 {
    match format.remove_srgb_suffix() {
        TextureFormat::Rgba8Unorm | TextureFormat::Bgra8Unorm => 1.0 / 255.0,
        TextureFormat::Rgb10a2Unorm => 1.0 / 1023.0,
        _ => 0.0,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::wgpu_backend) enum ShapeGeometryType {
    Tessellated,
    CoverageInterior,
    CoverageBoundary,
}

impl ShapeGeometryType {
    pub fn coverage(is_boundary: bool) -> Self {
        if is_boundary {
            Self::CoverageBoundary
        } else {
            Self::CoverageInterior
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::wgpu_backend) enum StencilAction {
    Keep,
    Increment,
    Decrement,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::wgpu_backend) enum ShapeTextureLayers {
    None,
    Background,
    Foreground,
    Both,
}

impl From<[ShapeTextureSource; 2]> for ShapeTextureLayers {
    fn from(sources: [ShapeTextureSource; 2]) -> Self {
        match sources.map(|source| source.is_present()) {
            [false, false] => Self::None,
            [true, false] => Self::Background,
            [false, true] => Self::Foreground,
            [true, true] => Self::Both,
        }
    }
}

impl ShapeTextureLayers {
    fn has_background(self) -> bool {
        matches!(self, Self::Background | Self::Both)
    }

    fn has_foreground(self) -> bool {
        matches!(self, Self::Foreground | Self::Both)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::wgpu_backend) enum ShapeShaderType {
    Solid,
    Textured(ShapeTextureLayers),
    Gradient(ShapeTextureLayers),
    UnderFillTexture(ShapeTextureLayers),
    GradientUnderFillTexture(ShapeTextureLayers),
}

impl ShapeShaderType {
    pub fn uses_texture_bindings(self) -> bool {
        self != Self::Solid
    }

    fn uses_gradient(self) -> bool {
        matches!(self, Self::Gradient(_) | Self::GradientUnderFillTexture(_))
    }

    fn texture_layers(self) -> ShapeTextureLayers {
        match self {
            Self::Solid => ShapeTextureLayers::None,
            Self::Textured(layers)
            | Self::Gradient(layers)
            | Self::UnderFillTexture(layers)
            | Self::GradientUnderFillTexture(layers) => layers,
        }
    }

    fn vertex_entry_point(self, geometry_type: ShapeGeometryType, is_solid: bool) -> &'static str {
        let uses_coverage = geometry_type != ShapeGeometryType::Tessellated;
        match (uses_coverage, is_solid, self.uses_gradient()) {
            (false, true, _) => "vs_solid",
            (true, true, _) => "vs_coverage_solid",
            (false, false, false) => "vs_main",
            (false, false, true) => "vs_main_gradient",
            (true, false, false) => "vs_coverage",
            (true, false, true) => "vs_coverage_gradient",
        }
    }

    fn fragment_entry_point(self, stencil: StencilAction) -> &'static str {
        if stencil == StencilAction::Decrement {
            "fs_stencil_only"
        } else {
            match self {
                Self::Solid => "fs_solid",
                Self::Textured(_) => "fs_main",
                Self::Gradient(_) => "fs_main_gradient",
                Self::UnderFillTexture(_) => "fs_texture_material",
                Self::GradientUnderFillTexture(_) => "fs_texture_material_gradient",
            }
        }
    }
}

pub(in crate::wgpu_backend) struct ShapePipelineLayouts {
    pub uniform: BindGroupLayout,
    pub background_texture: Arc<BindGroupLayout>,
    pub foreground_texture: Arc<BindGroupLayout>,
    pub gradient: BindGroupLayout,
    pub under_fill: BindGroupLayout,
    pub gradient_under_fill: BindGroupLayout,
}

impl ShapePipelineLayouts {
    pub fn new(device: &Device, gradient: Option<BindGroupLayout>) -> Self {
        Self {
            uniform: pipeline::create_uniform_bind_group_layout(device),
            background_texture: Arc::new(pipeline::create_shape_texture_bind_group_layout(
                device,
                "shape_background_texture",
            )),
            foreground_texture: Arc::new(pipeline::create_shape_texture_bind_group_layout(
                device,
                "shape_foreground_texture",
            )),
            gradient: gradient
                .unwrap_or_else(|| pipeline::create_gradient_bind_group_layout(device)),
            under_fill: pipeline::create_texture_material_bind_group_layout(device),
            gradient_under_fill: pipeline::create_gradient_texture_material_bind_group_layout(
                device,
            ),
        }
    }

    fn create_pipeline_layout(
        &self,
        device: &Device,
        shader: ShapeShaderType,
        is_solid: bool,
    ) -> PipelineLayout {
        let material_layout = match shader {
            ShapeShaderType::Gradient(_) => Some(&self.gradient),
            ShapeShaderType::UnderFillTexture(_) => Some(&self.under_fill),
            ShapeShaderType::GradientUnderFillTexture(_) => Some(&self.gradient_under_fill),
            _ => None,
        };
        let bind_group_layouts = [
            Some(&self.uniform),
            Some(self.background_texture.as_ref()),
            Some(self.foreground_texture.as_ref()),
            material_layout,
        ];
        let layout_count = if is_solid {
            1
        } else if material_layout.is_some() {
            4
        } else {
            3
        };
        device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("shape_pipeline_layout"),
            bind_group_layouts: &bind_group_layouts[..layout_count],
            immediate_size: 0,
        })
    }
}

fn vertex_buffer_layouts(
    geometry_type: ShapeGeometryType,
    is_solid: bool,
) -> SmallVec<[Option<VertexBufferLayout<'static>>; 4]> {
    if geometry_type != ShapeGeometryType::Tessellated {
        return smallvec![
            Some(InstanceColor::desc()),
            Some(if is_solid {
                InstanceMetadata::coverage_desc()
            } else {
                InstanceMetadata::desc()
            }),
        ];
    }
    let mut layouts = smallvec![
        Some(if is_solid {
            CustomVertex::solid_desc()
        } else {
            CustomVertex::desc()
        }),
        Some(InstanceTransform::desc()),
        Some(InstanceColor::desc()),
    ];
    if !is_solid {
        layouts.push(Some(InstanceMetadata::desc()));
    }
    layouts
}

struct ShapePipelineCompiler {
    device: Device,
    shader: ShaderModule,
    format: TextureFormat,
    sample_count: u32,
}

impl ShapePipelineCompiler {
    fn create(
        &self,
        layouts: &ShapePipelineLayouts,
        geometry_type: ShapeGeometryType,
        shader: ShapeShaderType,
        stencil: StencilAction,
        uses_clip_mask: bool,
    ) -> RenderPipeline {
        let is_solid = shader == ShapeShaderType::Solid;
        let layout = layouts.create_pipeline_layout(&self.device, shader, is_solid);
        let vertex_entry_point = shader.vertex_entry_point(geometry_type, is_solid);
        let fragment_entry_point = shader.fragment_entry_point(stencil);
        let vertex_buffer_layouts = vertex_buffer_layouts(geometry_type, is_solid);
        self.device
            .create_render_pipeline(&RenderPipelineDescriptor {
                label: Some(fragment_entry_point),
                layout: Some(&layout),
                vertex: VertexState {
                    module: &self.shader,
                    entry_point: Some(vertex_entry_point),
                    compilation_options: Default::default(),
                    buffers: &vertex_buffer_layouts,
                },
                fragment: Some(FragmentState {
                    module: &self.shader,
                    entry_point: Some(fragment_entry_point),
                    compilation_options: PipelineCompilationOptions {
                        constants: &[
                            (
                                "evaluates_path_coverage",
                                f64::from(geometry_type == ShapeGeometryType::CoverageBoundary),
                            ),
                            ("uses_clip_mask", f64::from(uses_clip_mask)),
                            (
                                "uses_background_texture",
                                f64::from(shader.texture_layers().has_background()),
                            ),
                            (
                                "uses_foreground_texture",
                                f64::from(shader.texture_layers().has_foreground()),
                            ),
                            ("gradient_dither_range", gradient_dither_range(self.format)),
                        ],
                        ..Default::default()
                    },
                    targets: &[Some(ColorTargetState {
                        format: self.format,
                        blend: Some(BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        write_mask: if stencil == StencilAction::Decrement {
                            ColorWrites::empty()
                        } else {
                            ColorWrites::ALL
                        },
                    })],
                }),
                primitive: Default::default(),
                depth_stencil: Some(match stencil {
                    StencilAction::Keep => pipeline::create_equal_keep_depth_state(),
                    StencilAction::Increment => pipeline::create_equal_increment_depth_state(),
                    StencilAction::Decrement => pipeline::create_equal_decrement_depth_state(),
                }),
                multisample: MultisampleState {
                    count: self.sample_count,
                    ..Default::default()
                },
                multiview_mask: None,
                cache: None,
            })
    }
}

#[derive(Default)]
struct TextureLayerPipelines {
    none: OnceLock<RenderPipeline>,
    background: OnceLock<RenderPipeline>,
    foreground: OnceLock<RenderPipeline>,
    both: OnceLock<RenderPipeline>,
}

impl TextureLayerPipelines {
    fn slot(&self, layers: ShapeTextureLayers) -> &OnceLock<RenderPipeline> {
        match layers {
            ShapeTextureLayers::None => &self.none,
            ShapeTextureLayers::Background => &self.background,
            ShapeTextureLayers::Foreground => &self.foreground,
            ShapeTextureLayers::Both => &self.both,
        }
    }
}

#[derive(Default)]
struct MaterialPipelines {
    solid: OnceLock<RenderPipeline>,
    textured: TextureLayerPipelines,
    gradient: TextureLayerPipelines,
    under_fill_texture: TextureLayerPipelines,
    gradient_under_fill_texture: TextureLayerPipelines,
}

impl MaterialPipelines {
    fn slot(&self, shader: ShapeShaderType) -> &OnceLock<RenderPipeline> {
        match shader {
            ShapeShaderType::Solid => &self.solid,
            ShapeShaderType::Textured(layers) => self.textured.slot(layers),
            ShapeShaderType::Gradient(layers) => self.gradient.slot(layers),
            ShapeShaderType::UnderFillTexture(layers) => self.under_fill_texture.slot(layers),
            ShapeShaderType::GradientUnderFillTexture(layers) => {
                self.gradient_under_fill_texture.slot(layers)
            }
        }
    }
}

#[derive(Default)]
struct StencilPipelines {
    keep: MaterialPipelines,
    increment: MaterialPipelines,
    decrement: OnceLock<RenderPipeline>,
}

#[derive(Default)]
struct GeometryPipelines {
    tessellated: StencilPipelines,
    coverage_interior: StencilPipelines,
    coverage_boundary: StencilPipelines,
}

#[derive(Default)]
struct ClipMaskPipelines {
    without_clip_mask: GeometryPipelines,
    with_clip_mask: GeometryPipelines,
}

pub(in crate::wgpu_backend) struct ShapePipelineVariants {
    compiler: ShapePipelineCompiler,
    geometry: ClipMaskPipelines,
}

impl ShapePipelineVariants {
    pub fn new(device: &Device, format: TextureFormat, sample_count: u32) -> Self {
        let compiler = ShapePipelineCompiler {
            device: device.clone(),
            shader: device.create_shader_module(ShaderModuleDescriptor {
                label: Some("shape_shader"),
                source: ShaderSource::Wgsl(pipeline::SHAPE_SHADER.into()),
            }),
            format,
            sample_count,
        };
        Self {
            compiler,
            geometry: Default::default(),
        }
    }
}

impl ShapePipelines {
    /// Creates a variant on first use and reuses it until format or MSAA changes.
    pub(in crate::wgpu_backend) fn get(
        &self,
        geometry_type: ShapeGeometryType,
        shader: ShapeShaderType,
        stencil: StencilAction,
        uses_clip_mask: bool,
    ) -> &RenderPipeline {
        let geometry_pipelines = if uses_clip_mask {
            &self.variants.geometry.with_clip_mask
        } else {
            &self.variants.geometry.without_clip_mask
        };
        let pipelines = match geometry_type {
            ShapeGeometryType::Tessellated => &geometry_pipelines.tessellated,
            ShapeGeometryType::CoverageInterior => &geometry_pipelines.coverage_interior,
            ShapeGeometryType::CoverageBoundary => &geometry_pipelines.coverage_boundary,
        };
        let (slot, shader) = match stencil {
            StencilAction::Keep => (pipelines.keep.slot(shader), shader),
            StencilAction::Increment => (pipelines.increment.slot(shader), shader),
            StencilAction::Decrement => (&pipelines.decrement, ShapeShaderType::Solid),
        };
        slot.get_or_init(|| {
            self.variants.compiler.create(
                &self.layouts,
                geometry_type,
                shader,
                stencil,
                uses_clip_mask,
            )
        })
    }
}
