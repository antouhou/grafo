use super::{DrawCommandError, RenderBackend, Scene};
use crate::commands::{
    ClipDraw, ClipGeometry, RenderCommand, RenderOperation, ShapeDrawId, Target,
};
use crate::core::{
    Color, EffectArguments, EffectId, EffectInput, EffectInputSource, EffectPass, GeometryKey,
    NodeId, Shape, ShapeDrawOptions, ShapeInstance, ShapeMaskEffectConfig, SubtreeEffectConfig,
    TextureId, UnsignedPhysicalRect, Viewport,
};
use crate::render_backend::render_target::{
    Pixmap, PixmapFormat, PixmapLayout, PixmapMut, RenderTarget, RenderTargetError, Surface,
};
use crate::render_backend::texture_manager::{
    AlphaMode, TextureManager, TextureMipmaps, TexturePixels, TextureStorageFormat,
    TextureStreamError, TextureUpdatePublisher, TextureUploadLayout,
};
use crate::render_backend::{MaskEffectOutputCacheKey, Msaa, RenderContext, UnsupportedMsaa};
use crate::scene_state::{SceneError, SceneStateContext};
use ahash::HashSet;
use futures::StreamExt;
use futures_core::Stream;
use lyon::math::{point, Transform};
use lyon::path::Path;
use std::pin::pin;
use std::sync::{Arc, Mutex};
use thiserror::Error;

mod bundles;
mod content_capture_lifecycle;
mod content_captures;
mod damage;
mod effect_kinds;
mod geometry;
mod lod;
mod removal;
mod replacement;
mod strokes;
mod text;
mod texture_streams;

const FIXTURE_EFFECT_IDS: [EffectId; 7] = [
    EffectId(1),
    EffectId(7),
    EffectId(8),
    EffectId(9),
    EffectId(10),
    EffectId(11),
    EffectId(12),
];

#[derive(Default)]
struct TestSurface {
    draws: Vec<NodeId>,
    shape_masks: usize,
    effects: Vec<EffectId>,
}

enum TestTarget<'target> {
    Surface(&'target mut Surface<TestSurface>),
    Pixmap(PixmapMut<'target>),
}

impl RenderTarget for TestTarget<'_> {
    fn size(&self) -> (u32, u32) {
        match self {
            Self::Surface(surface) => surface.size(),
            Self::Pixmap(pixels) => pixels.size(),
        }
    }
}

impl<'target> From<&'target mut Surface<TestSurface>> for TestTarget<'target> {
    fn from(surface: &'target mut Surface<TestSurface>) -> Self {
        Self::Surface(surface)
    }
}

impl<'target> From<&'target mut Pixmap> for TestTarget<'target> {
    fn from(pixels: &'target mut Pixmap) -> Self {
        Self::Pixmap(pixels.into())
    }
}

impl<'target> From<PixmapMut<'target>> for TestTarget<'target> {
    fn from(pixels: PixmapMut<'target>) -> Self {
        Self::Pixmap(pixels)
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
#[error("backend unavailable")]
pub(crate) struct TestBackendError;

impl From<RenderTargetError> for TestBackendError {
    fn from(_: RenderTargetError) -> Self {
        Self
    }
}

async fn consume_texture_stream<Source, Chunk, SourceError>(
    layout: TextureUploadLayout,
    source: Source,
) -> Result<(), TextureStreamError<TestBackendError, SourceError>>
where
    Source: Stream<Item = Result<Chunk, SourceError>>,
    Chunk: AsRef<[u8]>,
{
    let required = layout
        .byte_len()
        .map_err(|_| TextureStreamError::Backend(TestBackendError))?;
    let mut source = pin!(source);
    let mut remaining = required;
    while remaining != 0 {
        let chunk = source
            .next()
            .await
            .ok_or(TextureStreamError::Backend(TestBackendError))?
            .map_err(TextureStreamError::Source)?;
        remaining -= chunk.as_ref().len().min(remaining);
    }
    Ok(())
}

struct TestTextureUpload {
    texture_id: TextureId,
    storage_format: TextureStorageFormat,
    mipmaps: TextureMipmaps,
    layout: TextureUploadLayout,
    bytes: Vec<u8>,
}

#[derive(Clone, Default)]
pub(crate) struct TestTextureManager {
    textures: Arc<Mutex<HashSet<TextureId>>>,
    updates: TextureUpdatePublisher,
    last_upload: Arc<Mutex<Option<TestTextureUpload>>>,
    failed_upload: Option<TextureId>,
}

impl TextureManager for TestTextureManager {
    type Error = TestBackendError;

    fn allocate_texture_with_format(
        &self,
        texture_id: TextureId,
        size: (u32, u32),
        _: TextureStorageFormat,
        _: TextureMipmaps,
    ) -> Result<(), Self::Error> {
        if size.0 == 0 || size.1 == 0 {
            return Err(TestBackendError);
        }
        self.textures.lock().unwrap().insert(texture_id);
        self.updates.publish(texture_id);
        Ok(())
    }

    fn allocate_texture_with_pixels(
        &self,
        texture_id: TextureId,
        storage_format: TextureStorageFormat,
        mipmaps: TextureMipmaps,
        pixels: TexturePixels<'_>,
    ) -> Result<(), Self::Error> {
        let bytes = pixels.validated_bytes().map_err(|_| TestBackendError)?;
        if self.failed_upload == Some(texture_id) {
            return Err(TestBackendError);
        }
        self.allocate_texture_with_format(texture_id, pixels.layout.size, storage_format, mipmaps)?;
        *self.last_upload.lock().unwrap() = Some(TestTextureUpload {
            texture_id,
            storage_format,
            mipmaps,
            layout: pixels.layout,
            bytes: bytes.to_vec(),
        });
        Ok(())
    }

    async fn allocate_texture_with_stream<Source, Chunk, SourceError>(
        &self,
        texture_id: TextureId,
        storage_format: TextureStorageFormat,
        mipmaps: TextureMipmaps,
        layout: TextureUploadLayout,
        source: Source,
    ) -> Result<(), TextureStreamError<Self::Error, SourceError>>
    where
        Source: Stream<Item = Result<Chunk, SourceError>>,
        Chunk: AsRef<[u8]>,
    {
        consume_texture_stream(layout, source).await?;
        self.allocate_texture_with_format(texture_id, layout.size, storage_format, mipmaps)
            .map_err(TextureStreamError::Backend)
    }

    fn load_data_into_texture(
        &self,
        texture_id: TextureId,
        _: (u32, u32),
        pixels: TexturePixels<'_>,
    ) -> Result<(), Self::Error> {
        pixels.validated_bytes().map_err(|_| TestBackendError)?;
        if !self.is_texture_loaded(texture_id) {
            return Err(TestBackendError);
        }
        self.updates.publish(texture_id);
        Ok(())
    }

    async fn stream_data_into_texture<Source, Chunk, SourceError>(
        &self,
        texture_id: TextureId,
        _: (u32, u32),
        layout: TextureUploadLayout,
        source: Source,
    ) -> Result<(), TextureStreamError<Self::Error, SourceError>>
    where
        Source: Stream<Item = Result<Chunk, SourceError>>,
        Chunk: AsRef<[u8]>,
    {
        consume_texture_stream(layout, source).await?;
        if !self.is_texture_loaded(texture_id) {
            return Err(TextureStreamError::Backend(TestBackendError));
        }
        self.updates.publish(texture_id);
        Ok(())
    }

    fn remove_texture(&self, texture_id: TextureId) {
        if self.textures.lock().unwrap().remove(&texture_id) {
            self.updates.publish(texture_id);
        }
    }

    fn is_texture_loaded(&self, texture_id: TextureId) -> bool {
        self.textures.lock().unwrap().contains(&texture_id)
    }
}

impl RenderContext for TestTextureManager {
    fn remove_texture(&self, texture_id: TextureId) {
        TextureManager::remove_texture(self, texture_id);
    }

    fn clear_caches(&self) {}
}

#[derive(Default)]
struct TestBackend {
    msaa: Msaa,
    texture_manager: TestTextureManager,
    root_scissor: Option<UnsignedPhysicalRect>,
    is_dirty_region_overlay_enabled: bool,
    next_geometry: u64,
    registered_shapes: Vec<NodeId>,
    registrations: usize,
    refreshed_transforms: Vec<NodeId>,
    refreshed_textures: Vec<NodeId>,
    refreshed_uvs: Vec<NodeId>,
    refreshed_paints: Vec<NodeId>,
    mask_invalidation_calls: usize,
    invalidated_mask_result_keys: Vec<MaskEffectOutputCacheKey>,
    should_fail: bool,
    registration_failure: Option<NodeId>,
    texture_input_counts: &'static [(EffectId, usize)],
    size: Option<(u32, u32)>,
    texture_upload_during_render: Option<TextureId>,
}

impl TestBackend {
    fn validate_upload(
        &self,
        id: ShapeDrawId,
        shape: &ShapeInstance,
    ) -> Result<(), TestBackendError> {
        if self.should_fail || self.registration_failure == Some(NodeId(id.0)) {
            return Err(TestBackendError);
        }
        if let Some(geometry) = shape.vertex_buffers() {
            assert_eq!(geometry.vertices.is_empty(), geometry.indices.is_empty());
        }
        Ok(())
    }
}

impl RenderBackend for TestBackend {
    type Target<'target> = TestTarget<'target>;
    type Error = TestBackendError;
    type TextureManager = TestTextureManager;
    fn register_shape(
        &mut self,
        id: ShapeDrawId,
        shape: &ShapeInstance,
    ) -> Result<(), TestBackendError> {
        self.validate_upload(id, shape)?;
        self.registrations += 1;
        if !self.registered_shapes.contains(&NodeId(id.0)) {
            self.registered_shapes.push(NodeId(id.0));
        }
        Ok(())
    }

    fn refresh_transform(
        &mut self,
        id: ShapeDrawId,
        shape: &ShapeInstance,
    ) -> Result<(), TestBackendError> {
        assert!(self.registered_shapes.contains(&NodeId(id.0)));
        self.validate_upload(id, shape)?;
        self.refreshed_transforms.push(NodeId(id.0));
        Ok(())
    }

    fn refresh_textures(&mut self, id: ShapeDrawId, _: &ShapeInstance) {
        self.refreshed_textures.push(NodeId(id.0));
        assert!(self.registered_shapes.contains(&NodeId(id.0)));
    }

    fn refresh_uv(&mut self, id: ShapeDrawId, shape: &ShapeInstance) {
        assert!(self.registered_shapes.contains(&NodeId(id.0)));
        assert!(shape
            .textures
            .iter()
            .any(|texture| texture.texture_id.is_some()));
        self.refreshed_uvs.push(NodeId(id.0));
    }

    fn refresh_paint(&mut self, id: ShapeDrawId, _: &ShapeInstance) {
        assert!(self.registered_shapes.contains(&NodeId(id.0)));
        self.refreshed_paints.push(NodeId(id.0));
    }

    fn unregister_shapes(&mut self, ids: &[ShapeDrawId]) {
        self.registered_shapes
            .retain(|&registered| !ids.contains(&ShapeDrawId(registered.0)));
    }

    fn clear(&mut self) {
        self.registered_shapes.clear();
    }

    fn clear_caches(&mut self) {}

    fn texture_manager(&self) -> &TestTextureManager {
        &self.texture_manager
    }

    fn maximum_texture_dimension(&self) -> u32 {
        4096
    }

    fn viewport(&self) -> Viewport {
        Viewport {
            physical_size: self.size.unwrap_or((32, 32)),
            scale_factor: 1.0,
        }
    }

    fn load_effect(&mut self, _: EffectId, _: &[EffectPass<'_>]) -> Result<bool, TestBackendError> {
        Ok(true)
    }

    fn validate_effect_arguments(
        &self,
        arguments: EffectArguments<'_>,
    ) -> Result<(), TestBackendError> {
        let expected = self
            .texture_input_counts
            .iter()
            .find(|(id, _)| *id == arguments.effect_id)
            .map_or(0, |(_, count)| *count);
        if arguments.params.len() == 4 && arguments.textures.len() == expected {
            Ok(())
        } else {
            Err(TestBackendError)
        }
    }

    fn unload_effect(&mut self, _: EffectId) {}
    fn invalidate_effect(&mut self, _: EffectId) {}
    fn invalidate_mask_results(&mut self, keys: &[MaskEffectOutputCacheKey]) {
        self.mask_invalidation_calls += 1;
        self.invalidated_mask_result_keys.extend_from_slice(keys);
    }

    fn set_shape_mask_effect_geometry(&mut self, id: ShapeDrawId, _: &ShapeInstance) {
        assert!(self.registered_shapes.contains(&NodeId(id.0)));
    }

    fn remove_shape_mask_effect(&mut self, _: ShapeDrawId) {}
    fn remove_backdrop_effect(&mut self, _: ShapeDrawId) {}
    fn resize(&mut self, viewport: Viewport) {
        self.size = Some(viewport.physical_size);
    }
    fn set_msaa(&mut self, requested: Msaa) -> Result<(), UnsupportedMsaa> {
        self.msaa = requested;
        Ok(())
    }

    fn requested_msaa(&self) -> Msaa {
        self.msaa
    }

    fn effective_msaa(&self) -> Msaa {
        self.msaa
    }
    fn set_dirty_region_overlay_enabled(&mut self, enabled: bool) {
        self.is_dirty_region_overlay_enabled = enabled;
    }

    fn is_dirty_region_overlay_enabled(&self) -> bool {
        self.is_dirty_region_overlay_enabled
    }

    fn prepare_target(&mut self, _: &mut Self::Target<'_>) -> Result<bool, Self::Error> {
        Ok(false)
    }

    fn render<'scene>(
        &mut self,
        root_scissor: Option<UnsignedPhysicalRect>,
        commands: impl Iterator<Item = RenderCommand<'scene>>,
        target: Self::Target<'_>,
    ) -> Result<(), Self::Error> {
        if self.should_fail {
            return Err(TestBackendError);
        }
        if let Some(texture_id) = self.texture_upload_during_render.take() {
            self.texture_manager.load_data_into_texture(
                texture_id,
                (0, 0),
                TexturePixels::rgba8_srgb(&[255; 4], (1, 1), AlphaMode::Opaque),
            )?;
        }
        self.root_scissor = root_scissor;
        let surface = match target {
            TestTarget::Surface(surface) => surface.resource_mut(),
            TestTarget::Pixmap(mut pixels) => {
                let layout = pixels.layout();
                for row in 0..layout.size().1 as usize {
                    let start = row * layout.bytes_per_row();
                    pixels.pixels_mut()[start..start + layout.size().0 as usize * 4].fill(71);
                }
                return Ok(());
            }
        };
        surface.draws.clear();
        surface.effects.clear();
        surface.shape_masks = 0;
        let mut targets = Vec::new();
        for command in commands {
            match &command.operation {
                RenderOperation::BeginTarget(target) => targets.push(*target),
                RenderOperation::EndTarget => {
                    targets.pop().expect("balanced target scopes");
                }
                RenderOperation::DrawShapeMask(mask) => {
                    assert!(matches!(targets.last(), Some(Target::Mask(_))));
                    assert!(self.registered_shapes.contains(&NodeId(mask.shape.0)));
                    surface.shape_masks += 1;
                }
                RenderOperation::ApplyEffect(effect) => {
                    assert_eq!(effect.parameters.bytes, &[1, 2, 3, 4]);
                    surface.effects.push(effect.effect_id);
                }
                operation => {
                    assert!(!targets.is_empty());
                    let shape = match operation {
                        RenderOperation::DrawShape(draw)
                        | RenderOperation::DrawShapeAndIncrementStencil(ClipDraw {
                            geometry: ClipGeometry::Shape(draw),
                            ..
                        })
                        | RenderOperation::DecrementStencil(ClipDraw {
                            geometry: ClipGeometry::Shape(draw),
                            ..
                        }) => draw.id,
                        RenderOperation::CompositeTexture(_) | RenderOperation::Capture(_) => {
                            continue
                        }
                        _ => panic!("unexpected operation"),
                    };
                    assert!(self.registered_shapes.contains(&NodeId(shape.0)));
                    surface.draws.push(NodeId(shape.0));
                }
            }
        }
        assert!(targets.is_empty());
        Ok(())
    }
}

fn path_with_nan_positions() -> Path {
    let mut path = Path::builder();
    path.begin(point(0.0, 0.0));
    path.line_to(point(4.0, 0.0));
    path.line_to(point(0.0, 4.0));
    path.close();
    path.build()
        .transformed(&Transform::translation(f32::NAN, f32::NAN))
}

impl Scene<TestBackend> {
    fn load_test_geometry(&mut self, shape: impl AsRef<Shape>) -> Result<GeometryKey, SceneError> {
        let key = GeometryKey(u64::MAX - self.backend.next_geometry);
        self.backend.next_geometry += 1;
        self.load_geometry(shape, key)?;
        Ok(key)
    }

    fn add_test_shape(
        &mut self,
        shape: impl AsRef<Shape>,
        parent: Option<NodeId>,
        options: ShapeDrawOptions,
    ) -> Result<NodeId, DrawCommandError<TestBackendError>> {
        let key = self.load_test_geometry(shape)?;
        self.add_shape(key, parent, options)
    }

    fn replace_test_shape(
        &mut self,
        node_id: NodeId,
        shape: impl AsRef<Shape>,
        options: ShapeDrawOptions,
    ) -> Result<(), DrawCommandError<TestBackendError>> {
        let key = self.load_test_geometry(shape)?;
        self.replace_with_shape(node_id, key, options)
    }
}

fn queue_shape(scene: &mut Scene<TestBackend>, with_effects: bool) -> NodeId {
    scene
        .load_geometry(Shape::rect([(0.0, 0.0), (16.0, 16.0)]), GeometryKey(1))
        .unwrap();
    let id = scene
        .add_shape(
            GeometryKey(1),
            None,
            ShapeDrawOptions::new().color(Color::rgb(255, 0, 0)),
        )
        .unwrap();
    if with_effects {
        scene
            .load_effect(
                EffectId(7),
                &[EffectPass {
                    source: "shape mask effect",
                    inputs: &[EffectInput {
                        name: "image",
                        source: EffectInputSource::Mask,
                    }],
                }],
            )
            .unwrap();
        scene
            .load_effect(
                EffectId(8),
                &[EffectPass {
                    source: "subtree effect",
                    inputs: &[EffectInput {
                        name: "image",
                        source: EffectInputSource::Content,
                    }],
                }],
            )
            .unwrap();
        scene
            .set_subtree_effect(
                id,
                EffectArguments::new(EffectId(8)).params(&[1, 2, 3, 4]),
                SubtreeEffectConfig::default(),
            )
            .unwrap();
        scene
            .set_shape_mask_effect(
                id,
                EffectArguments::new(EffectId(7)).params(&[1, 2, 3, 4]),
                ShapeMaskEffectConfig::default(),
            )
            .unwrap();
    }
    id
}

fn load_fixture_effects(scene: &mut Scene<TestBackend>) {
    let passes = [EffectPass {
        source: "@fragment fn effect_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }",
        inputs: &[],
    }];
    for effect_id in FIXTURE_EFFECT_IDS {
        scene.load_effect(effect_id, &passes).unwrap();
    }
}

fn attach_effects(scene: &mut Scene<TestBackend>, node: NodeId) {
    let params = &[1, 2, 3, 4];
    scene
        .set_subtree_effect(
            node,
            EffectArguments::new(EffectId(8)).params(params),
            Default::default(),
        )
        .unwrap();
    scene
        .set_shape_mask_effect(
            node,
            EffectArguments::new(EffectId(7)).params(params),
            Default::default(),
        )
        .unwrap();
    scene
        .set_backdrop_effect(
            node,
            EffectArguments::new(EffectId(9)).params(params),
            Default::default(),
        )
        .unwrap();
}

fn scene() -> Scene<TestBackend> {
    let backend = TestBackend::default();
    let context = SceneStateContext::new(backend.texture_manager.updates.clone());
    let mut scene = Scene::from_parts(backend, context);
    load_fixture_effects(&mut scene);
    scene
}

fn surface() -> Surface<TestSurface> {
    Surface::from_resource(TestSurface::default(), (32, 32), true)
}

#[test]
fn render_submits_planned_shapes_and_effects() {
    let mut scene = scene();
    let mut surface = surface();
    let shape = queue_shape(&mut scene, true);
    scene.render(&mut surface).unwrap();
    assert_eq!(surface.resource().draws, [shape]);
    assert_eq!(surface.resource().shape_masks, 1);
    assert_eq!(surface.resource().effects, [EffectId(7), EffectId(8)]);
}

#[test]
fn clearing_queue_removes_planned_draws_and_effects() {
    let mut scene = scene();
    let mut surface = surface();
    queue_shape(&mut scene, true);
    scene.render(&mut surface).unwrap();

    scene.clear();
    scene.render(&mut surface).unwrap();
    assert!(surface.resource().draws.is_empty());
    assert!(surface.resource().effects.is_empty());
    assert_eq!(surface.resource().shape_masks, 0);
    let plan: Vec<_> = scene
        .planner
        .plan(
            &scene.state,
            4096,
            Some(UnsignedPhysicalRect::from_size(
                scene.state.viewport().physical_size.into(),
            )),
        )
        .collect();
    assert!(matches!(
        plan.as_slice(),
        [
            RenderCommand {
                operation: RenderOperation::BeginTarget(Target::Surface),
                ..
            },
            RenderCommand {
                operation: RenderOperation::EndTarget,
                ..
            }
        ]
    ));
}

#[test]
fn rendering_to_one_surface_does_not_change_another() {
    let mut first = scene();
    let mut first_surface = surface();
    let first_shape = queue_shape(&mut first, false);
    let mut second = scene();
    let mut second_surface = surface();
    let second_shapes = [
        queue_shape(&mut second, false),
        queue_shape(&mut second, false),
    ];
    first.render(&mut first_surface).unwrap();
    second.render(&mut second_surface).unwrap();
    assert_eq!(first_surface.resource().draws, [first_shape]);
    assert_eq!(second_surface.resource().draws, second_shapes);

    second.clear();
    second.render(&mut second_surface).unwrap();
    assert!(second_surface.resource().draws.is_empty());
    assert_eq!(first_surface.resource().draws, [first_shape]);
}

#[test]
fn failed_registration_leaves_scene_unchanged() {
    let mut scene = scene();
    let shape = queue_shape(&mut scene, false);

    let next = scene.state.next_node_id();
    scene.backend.should_fail = true;
    assert!(matches!(
        scene.add_shape(GeometryKey(1), None, ShapeDrawOptions::new()),
        Err(DrawCommandError::Backend(TestBackendError))
    ));
    assert!(scene.state.shape(next).is_err());
    assert_eq!(scene.backend.registered_shapes, [shape]);

    scene.backend.should_fail = false;
    assert_eq!(
        scene
            .add_shape(GeometryKey(1), None, ShapeDrawOptions::new())
            .unwrap(),
        NodeId(next)
    );
}

#[test]
fn failed_render_preserves_surface_contents() {
    let mut scene = scene();
    let mut surface = surface();
    let shape = queue_shape(&mut scene, false);
    scene.render(&mut surface).unwrap();

    scene.backend.should_fail = true;
    assert_eq!(scene.render(&mut surface), Err(TestBackendError));
    assert_eq!(surface.resource().draws, [shape]);

    scene.backend.should_fail = false;
    scene.clear();
    scene.render(&mut surface).unwrap();
    assert!(surface.resource().draws.is_empty());
}

#[test]
fn shared_render_target_contract_accepts_owned_and_borrowed_memory_without_wgpu() {
    let mut scene = scene();
    queue_shape(&mut scene, false);
    let mut owned = Pixmap::new((12, 7), PixmapFormat::Bgra8).unwrap();
    scene.render(&mut owned).unwrap();
    assert!(owned.pixels().iter().all(|byte| *byte == 71));
    assert_eq!(scene.size(), (12, 7));
    let mut borrowed = [99; 32];
    let layout = PixmapLayout::new((2, 2), PixmapFormat::Argb32, 12);
    scene
        .render(PixmapMut::new(&mut borrowed, layout).unwrap())
        .unwrap();
    assert_eq!(&borrowed[..8], &[71; 8]);
    assert_eq!(&borrowed[8..12], &[99; 4]);
    assert_eq!(&borrowed[12..20], &[71; 8]);
    assert_eq!(&borrowed[20..], &[99; 12]);
    let before_failure = borrowed;
    scene.backend.should_fail = true;
    assert_eq!(
        scene.render(PixmapMut::new(&mut borrowed, layout).unwrap()),
        Err(TestBackendError)
    );
    assert_eq!(borrowed, before_failure);
    #[cfg(feature = "render_metrics")]
    assert_eq!(scene.successful_render_count(), 2);
}

#[test]
fn invalid_surface_size_is_rejected_before_submission() {
    let mut scene = scene();
    let mut surface = surface();
    scene.render(&mut surface).unwrap();
    let previous_size = scene.size();
    for size in [(0, 32), (4097, 32)] {
        surface.resize(size);
        assert_eq!(scene.render(&mut surface), Err(TestBackendError));
        assert_eq!(scene.size(), previous_size);
    }
}
