//! WGPU constructors and surface format selection.

use crate::render_backend::texture_manager::TextureUpdatePublisher;
use crate::render_backend::Msaa;
use crate::scene::{Scene, SceneContext};
use crate::scene_state::SceneStateContext;
use crate::wgpu_backend::{BackendCreationError, SurfaceError, WgpuBackend, WgpuContext};
use crate::{HdrHeadroomConfig, Surface, SurfaceFormat, SurfaceFormatConfig, SurfaceOptions};
use std::sync::Arc;
use wgpu::wgt::WgpuHasDisplayHandle;
use wgpu::{
    Adapter, Device, Instance, InstanceDescriptor, Queue, Surface as WgpuSurface, SurfaceTarget,
};

fn validate_hdr_headroom(config: HdrHeadroomConfig) -> Result<(), BackendCreationError> {
    match config {
        HdrHeadroomConfig::Explicit {
            targeted_hdr_headroom,
        } if !targeted_hdr_headroom.is_finite() || targeted_hdr_headroom <= 0.0 => Err(
            BackendCreationError::InvalidHdrHeadroom(targeted_hdr_headroom),
        ),
        _ => Ok(()),
    }
}

impl SceneContext<Arc<WgpuContext>> {
    fn from_backend(backend: WgpuContext, texture_updates: TextureUpdatePublisher) -> Self {
        Self {
            backend: Arc::new(backend),
            state: SceneStateContext::new(texture_updates),
        }
    }

    async fn from_instance(
        instance: Instance,
        surface: Option<&WgpuSurface<'_>>,
        format_config: SurfaceFormatConfig,
    ) -> Result<Self, BackendCreationError> {
        let texture_updates = TextureUpdatePublisher::default();
        let backend =
            WgpuContext::try_new(texture_updates.clone(), instance, surface, format_config).await?;
        Ok(Self::from_backend(backend, texture_updates))
    }

    /// Creates a context from an existing WGPU device and its queue.
    /// Pass the instance and adapter used to create the device.
    /// Forward device loss from your callback using [`Self::device_loss_notifier`].
    pub fn try_from_device(
        instance: &Instance,
        adapter: &Adapter,
        device: &Device,
        queue: &Queue,
    ) -> Result<Self, BackendCreationError> {
        let texture_updates = TextureUpdatePublisher::default();
        let backend = WgpuContext::try_from_device(
            texture_updates.clone(),
            instance,
            adapter,
            device,
            queue,
        )?;
        Ok(Self::from_backend(backend, texture_updates))
    }

    /// Modes available on at least one render format, in ascending order.
    /// The first entry is always [`Msaa::Disabled`].
    pub fn supported_msaa_modes(&self) -> &[Msaa] {
        self.backend.supported_msaa_modes()
    }

    /// Returns the device shared by this context's scenes and textures.
    pub fn device(&self) -> &Device {
        &self.backend.device
    }

    /// Returns the queue used for rendering and texture uploads.
    pub fn queue(&self) -> &Queue {
        &self.backend.queue
    }

    /// Returns a function that marks the context as lost and wakes pending texture uploads.
    pub fn device_loss_notifier(&self) -> impl Fn() + Send + Sync + 'static {
        self.backend.device_loss_notifier()
    }

    /// Creates a WGPU context without a surface.
    /// Use [`Self::try_new_with_surface`] to select an adapter for a window or canvas.
    pub async fn try_new() -> Result<Self, BackendCreationError> {
        Self::from_instance(Instance::default(), None, SurfaceFormatConfig::AutoSdr).await
    }

    /// Creates a context and its first surface on an adapter that can present to the target.
    /// Pass the display that owns the target, such as `event_loop.owned_display_handle()` with winit.
    /// Set `options.transparent` when the native window is configured for compositor transparency.
    /// **IMPORTANT!** On macOS(Metal), call from the main thread to resolve automatic display settings.
    pub async fn try_new_with_surface(
        display: impl WgpuHasDisplayHandle,
        target: impl Into<SurfaceTarget<'static>>,
        physical_size: (u32, u32),
        options: SurfaceOptions,
    ) -> Result<(Self, Surface), BackendCreationError> {
        validate_hdr_headroom(options.hdr_headroom_config)?;
        display.display_handle()?;
        let descriptor = InstanceDescriptor::new_with_display_handle(Box::new(display));
        let instance = Instance::new(descriptor);
        let surface = instance.create_surface(target)?;
        let context = Self::from_instance(instance, Some(&surface), options.format_config).await?;
        let surface = context
            .backend
            .wrap_surface(surface, physical_size, options)?;
        Ok((context, surface))
    }
}

impl Surface {
    /// Creates a surface for a window, canvas, or other supported target.
    /// Render to it with a scene that uses the same context.
    /// Set `options.transparent` when the native window is configured for compositor transparency.
    /// **IMPORTANT!** On macOS(Metal), call from the main thread to resolve automatic display settings.
    pub fn new(
        context: &SceneContext<Arc<WgpuContext>>,
        target: impl Into<SurfaceTarget<'static>>,
        physical_size: (u32, u32),
        options: SurfaceOptions,
    ) -> Result<Self, BackendCreationError> {
        validate_hdr_headroom(options.hdr_headroom_config)?;
        context
            .backend
            .create_surface(target, physical_size, options)
    }

    /// Returns the requested surface format selection policy.
    pub fn format_config(&self) -> SurfaceFormatConfig {
        self.resource().format_config()
    }

    /// Returns the resolved surface texture format and color space.
    pub fn format(&self) -> SurfaceFormat {
        self.resource().format()
    }

    /// Returns the requested HDR headroom configuration.
    pub fn hdr_headroom_config(&self) -> HdrHeadroomConfig {
        self.resource().hdr_headroom_config()
    }

    /// Returns the stored target headroom as a linear multiplier of reference white.
    /// `1.0` means reference white and `2.0` means twice reference white.
    /// Returns `None` when no target is selected or finite, positive headroom is unavailable.
    /// Automatic values come from initialization or the last display refresh.
    /// PQ and HLG use the resolved output reference white. Other color spaces use SDR white.
    /// Displays reporting only relative headroom use ITU-R BT.2408's nominal HDR
    /// graphics white of 203 nits for PQ and HLG conversion.
    pub fn hdr_headroom(&self) -> Option<f32> {
        self.resource().hdr_headroom()
    }

    /// Refreshes automatic reference white, scRGB brightness, and HDR headroom from the current display.
    /// Call after the window changes displays or display luminance settings change.
    /// Explicit settings are preserved. Unavailable automatic white uses ITU-R BT.2408's
    /// nominal HDR graphics white of 203 nits.
    /// Unavailable automatic headroom disables automatic surface compression -
    /// the colors will be passed to the surface fully uncompressed.
    /// **IMPORTANT!** On macOS(Metal), call from the main thread. The next render uses the refreshed values.
    pub fn refresh_display_info(&mut self) -> Result<(), SurfaceError> {
        self.resource_mut().refresh_display_info()
    }

    /// Changes the surface format selection policy.
    /// Validates against current capabilities and applies changes on the next render.
    /// An error preserves the previous policy and format.
    /// **IMPORTANT!** On macOS(Metal) Metal, call from the main thread to resolve automatic display settings.
    pub fn set_format_config(
        &mut self,
        format_config: SurfaceFormatConfig,
    ) -> Result<(), BackendCreationError> {
        if self.resource_mut().set_format_config(format_config)? {
            self.invalidate();
        }
        Ok(())
    }
}

impl Scene<WgpuBackend> {
    /// Creates a scene that shares GPU resources and loaded geometry through `context`.
    /// Choose a maximum from [`SceneContext::supported_msaa_modes`]. Each target
    /// uses the highest supported mode up to that maximum.
    pub fn try_new(
        context: SceneContext<Arc<WgpuContext>>,
        physical_size: (u32, u32),
        scale_factor: f64,
        msaa: Msaa,
    ) -> Result<Self, BackendCreationError> {
        let SceneContext { backend, state } = context;
        let backend = WgpuBackend::new(backend, physical_size, scale_factor, msaa)?;
        Ok(Self::from_parts(backend, state))
    }
}
