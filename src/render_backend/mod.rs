//! Contracts shared by the scene coordinator and backend implementations.

use crate::commands::{RenderCommand, ShapeDrawId};
use crate::core::{EffectArguments, EffectId, EffectPass, ShapeInstance, TextureId, Viewport};
use crate::UnsignedPhysicalRect;
pub use msaa::{Msaa, UnsupportedMsaa};
pub use pixel_buffer::PixelBufferError;
use render_target::{RenderTarget, RenderTargetError};
use texture_manager::TextureManager;

mod msaa;
mod pixel_buffer;
pub mod render_target;
pub mod texture_manager;

/// Shared backend resources used by multiple scenes.
pub trait RenderContext {
    /// Removes the texture identified by `texture_id` and its cached bindings.
    /// The default does nothing. Contexts that own textures must override this method.
    fn remove_texture(&self, _texture_id: TextureId) {}

    /// Releases disposable caches and spare capacity while preserving loaded assets.
    fn clear_caches(&self);
}

/// Identifies mask results that share an effect and its ordered texture inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MaskEffectOutputCacheKey {
    pub effect_id: EffectId,
    pub texture_ids_hash: u64,
}

/// Owns execution resources and interprets incoming commands.
/// Shapes are registered while queuing; rendering consumes commands in order.
pub trait RenderBackend {
    /// Destinations the backend accepts for one render call.
    type Target<'target>: RenderTarget;
    /// Error type shared by all fallible backend operations.
    type Error: From<RenderTargetError>;
    type TextureManager: TextureManager<Error = Self::Error>;

    /// Registers or replaces resources for a borrowed CPU instance.
    /// An error must preserve the previous registration, if any.
    fn register_shape(&mut self, id: ShapeDrawId, shape: &ShapeInstance)
        -> Result<(), Self::Error>;

    /// Updates the transform and coverage without changing the selected tessellation or effects.
    /// An error must preserve the previous registration.
    fn refresh_transform(
        &mut self,
        id: ShapeDrawId,
        shape: &ShapeInstance,
    ) -> Result<(), Self::Error>;

    /// Updates both texture layers' coordinates and sampling, preserving geometry and effects.
    fn refresh_textures(&mut self, id: ShapeDrawId, shape: &ShapeInstance);

    /// Updates texture coordinates using current texture dimensions and viewport scale.
    /// `shape` must describe the registered instance. Preserves geometry and attached effects.
    fn refresh_uv(&mut self, id: ShapeDrawId, shape: &ShapeInstance);

    /// Updates the resolved fill and its coordinates, preserving geometry and attached effects.
    fn refresh_paint(&mut self, id: ShapeDrawId, shape: &ShapeInstance);

    /// Releases the given instances and their effect bindings.
    /// Preserve other instances and resource caches.
    fn unregister_shapes(&mut self, ids: &[ShapeDrawId]);

    /// Releases queued references, retaining reusable storage and resource caches.
    fn clear(&mut self);

    /// Releases disposable caches and spare capacity, preserving registered draws and assets.
    /// Recreate discarded resources on the next render and request a full redraw if needed.
    fn clear_caches(&mut self);

    fn texture_manager(&self) -> &Self::TextureManager;

    fn maximum_texture_dimension(&self) -> u32;

    fn viewport(&self) -> Viewport;

    /// Returns true when sources changed and existing attachments must be removed.
    fn load_effect(
        &mut self,
        effect_id: EffectId,
        passes: &[EffectPass<'_>],
    ) -> Result<bool, Self::Error>;

    /// Checks the parameters and number of texture IDs before changing an attachment.
    /// Texture IDs may refer to textures that are not currently loaded.
    fn validate_effect_arguments(&self, arguments: EffectArguments<'_>) -> Result<(), Self::Error>;

    fn unload_effect(&mut self, effect_id: EffectId);

    fn invalidate_effect(&mut self, effect_id: EffectId);

    /// Discards results for all parameter and geometry variants of the supplied keys.
    /// The scene supplies sorted, unique keys. Preserve the underlying coverage masks.
    fn invalidate_mask_results(&mut self, keys: &[MaskEffectOutputCacheKey]);

    fn set_shape_mask_effect_geometry(&mut self, id: ShapeDrawId, shape: &ShapeInstance);

    fn remove_shape_mask_effect(&mut self, id: ShapeDrawId);

    fn remove_backdrop_effect(&mut self, id: ShapeDrawId);

    fn resize(&mut self, viewport: Viewport);

    fn set_msaa(&mut self, requested: Msaa) -> Result<(), UnsupportedMsaa>;

    fn requested_msaa(&self) -> Msaa;

    fn effective_msaa(&self) -> Msaa;

    /// Controls the transient red redraw overlay on surfaces. Disabled by default.
    /// This setting must not invalidate the retained scene or affect pixmap pixels.
    /// The default implementation ignores this setting.
    fn set_dirty_region_overlay_enabled(&mut self, _enabled: bool) {}

    /// Returns whether surface redraw bounds are highlighted. Defaults to false.
    fn is_dirty_region_overlay_enabled(&self) -> bool {
        false
    }

    /// Checks and configures the target after size validation. The scene calls
    /// [`resize`](Self::resize) if needed only after this succeeds.
    /// Return `true` if the new configuration requires a full redraw.
    fn prepare_target(&mut self, target: &mut Self::Target<'_>) -> Result<bool, Self::Error>;

    /// Renders `commands` at the target's dimensions.
    /// Preserve the previous image outside `root_scissor`. Clear and redraw
    /// inside it; None leaves the image unchanged. A newly allocated output needs a
    /// full redraw, for which the iterator still yields the entire scene.
    ///
    /// Pixmap pixels must be ready on success and remain unchanged on error.
    /// Surface rendering must submit and present the frame.
    ///
    /// Note for implementers: do not modify the contract of that function. Commands must
    /// remain an iterator. This is a barrier between Scene and the actual rendering backend,
    /// and as long as the contract stays that way it's easy to treat `Scene` as an independent
    /// frontend that can feed its commands into any number of independent backends.
    fn render<'scene>(
        &mut self,
        root_scissor: Option<UnsignedPhysicalRect>,
        commands: impl Iterator<Item = RenderCommand<'scene>>,
        target: Self::Target<'_>,
    ) -> Result<(), Self::Error>;
}
