use super::retained_output::{OutputColorFormat, RetainedOutputResources, SurfacePresentation};
use super::surface_format::{
    resolve_surface_display_settings, surface_format_settings, SurfaceOutputLuminance,
};
use super::texture_manager::WgpuTextureManager;
use super::{SurfaceError, WgpuBackend, WgpuBackendError, WgpuContext, WgpuSurfaceState};
use crate::render_backend::render_target::{Surface, SurfaceFormatConfig, SurfaceOptions};
use crate::render_backend::texture_manager::TextureUpdatePublisher;
use crate::render_backend::RenderContext;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use tracing::{error, info, warn};
use wgpu::rwh::HandleError;
use wgpu::{
    Adapter, Backends, CompositeAlphaMode, Device, DeviceDescriptor, DeviceType, DisplayHdrInfo,
    DownlevelFlags, Features, Instance, Limits, PowerPreference, Queue, RequestAdapterOptions,
    Surface as WgpuSurface, SurfaceTarget, TextureFormat, TextureUsages,
};

fn pick_alpha_mode(alpha_modes: &[CompositeAlphaMode], transparent: bool) -> CompositeAlphaMode {
    if transparent && alpha_modes.contains(&CompositeAlphaMode::PreMultiplied) {
        info!("Using PreMultiplied alpha mode for transparency");
        CompositeAlphaMode::PreMultiplied
    } else if transparent && alpha_modes.contains(&CompositeAlphaMode::PostMultiplied) {
        info!("Using PostMultiplied alpha mode for transparency");
        CompositeAlphaMode::PostMultiplied
    } else {
        if transparent {
            warn!(
                "Transparency requested but no suitable alpha mode available, falling back to the surface default"
            );
        }

        alpha_modes
            .iter()
            .copied()
            .find(|alpha_mode| matches!(alpha_mode, CompositeAlphaMode::Opaque))
            .unwrap_or_else(|| {
                alpha_modes
                    .first()
                    .copied()
                    .unwrap_or(CompositeAlphaMode::Opaque)
            })
    }
}

/// Errors from creating WGPU resources or selecting a surface format.
#[derive(Debug, thiserror::Error)]
pub enum BackendCreationError {
    /// The `scale_factor` is not finite and positive.
    #[error("Invalid scale factor: {0} (must be finite and > 0.0)")]
    InvalidScaleFactor(f64),
    /// HDR reference-white luminance is not finite and positive.
    #[error("Invalid reference-white luminance: {0} nits (must be finite and > 0.0)")]
    InvalidReferenceWhiteNits(f32),
    /// No suitable GPU adapter was found.
    #[error("No suitable GPU adapter available: {0}")]
    AdapterNotAvailable(#[from] wgpu::RequestAdapterError),
    /// The GPU device could not be created.
    #[error("GPU device creation failed: {0}")]
    DeviceCreationFailed(#[from] wgpu::RequestDeviceError),
    /// The supplied device was created without features required by Grafo.
    #[error("Missing required device features: {0:?}")]
    MissingDeviceFeatures(Features),
    /// The supplied device does not meet a required WGPU limit.
    #[error("Insufficient device limit {name}: required {required}, available {available}")]
    InsufficientDeviceLimit {
        name: &'static str,
        required: u64,
        available: u64,
    },
    /// The display provider could not supply a native handle.
    #[error("Could not obtain the display handle: {0}")]
    DisplayHandle(#[from] HandleError),
    /// WGPU could not create a surface from the supplied target.
    #[error("Surface creation failed: {0}")]
    SurfaceCreationFailed(#[from] wgpu::CreateSurfaceError),
    /// The surface could not be accessed to select its format.
    #[error(transparent)]
    Surface(#[from] SurfaceError),
    /// The requested texture format and color space are unavailable for this surface.
    #[error("Surface format is unavailable: {0:?}")]
    SurfaceFormatUnavailable(SurfaceFormatConfig),
    /// The context's adapter cannot render to the provided surface.
    #[error("The scene context adapter does not support the provided surface")]
    UnsupportedSurface,
}

impl RenderContext for Arc<WgpuContext> {
    fn clear_caches(&self) {
        self.texture_manager.clear_caches();
    }
}

fn render_device_descriptor() -> DeviceDescriptor<'static> {
    DeviceDescriptor {
        required_limits: Limits {
            // The highest vertex-to-fragment location in Grafo's shaders is 9.
            max_inter_stage_shader_variables: 10,
            ..Limits::default()
        },
        #[cfg(feature = "performance_measurement")]
        required_features: Features::TIMESTAMP_QUERY | Features::DEPTH32FLOAT_STENCIL8,
        ..Default::default()
    }
}

fn validate_render_device(adapter: &Adapter, device: &Device) -> Result<(), BackendCreationError> {
    let mut descriptor = render_device_descriptor();
    let missing = descriptor.required_features - device.features();
    if !missing.is_empty() {
        return Err(BackendCreationError::MissingDeviceFeatures(missing));
    }

    // Strict WebGPU hides native limits on the adapter as well as the device.
    if adapter
        .limits()
        .max_buffers_and_acceleration_structures_per_shader_stage
        == 0
    {
        descriptor.required_limits.zero_native_only();
    }
    let mut result = Ok(());
    descriptor.required_limits.check_limits_with_fail_fn(
        &device.limits(),
        true,
        |name, required, available| {
            result = Err(BackendCreationError::InsufficientDeviceLimit {
                name,
                required,
                available,
            });
        },
    );
    result
}

async fn open_render_device(
    adapter: &Adapter,
    surface: Option<&WgpuSurface<'_>>,
    format_config: SurfaceFormatConfig,
) -> Result<(Device, Queue), BackendCreationError> {
    if let Some(surface) = surface {
        surface_format_settings(&surface.get_capabilities(adapter), format_config)?;
    }
    Ok(adapter.request_device(&render_device_descriptor()).await?)
}

async fn request_render_device(
    instance: &Instance,
    surface: Option<&WgpuSurface<'_>>,
    format_config: SurfaceFormatConfig,
) -> Result<(Adapter, Device, Queue), BackendCreationError> {
    let preferred = instance
        .request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: surface,
            ..Default::default()
        })
        .await?;
    let preferred_error = match open_render_device(&preferred, surface, format_config).await {
        Ok((device, queue)) => return Ok((preferred, device, queue)),
        Err(error) => error,
    };

    let preferred_info = preferred.get_info();
    warn!(adapter = %preferred_info.name, backend = ?preferred_info.backend, %preferred_error, "Could not open preferred WGPU adapter");
    let mut alternatives = instance.enumerate_adapters(Backends::all()).await;
    // A new enumeration gives the same physical adapter a fresh WGPU handle.
    if let Some(index) = alternatives
        .iter()
        .position(|adapter| adapter.get_info() == preferred_info)
    {
        alternatives.remove(index);
    }
    alternatives.sort_by_cached_key(|adapter| adapter.get_info().device_type == DeviceType::Cpu);
    for adapter in alternatives {
        let info = adapter.get_info();
        match open_render_device(&adapter, surface, format_config).await {
            Ok((device, queue)) => {
                info!(adapter = %info.name, backend = ?info.backend, "Using fallback WGPU adapter");
                return Ok((adapter, device, queue));
            }
            Err(error) => {
                warn!(adapter = %info.name, backend = ?info.backend, %error, "Could not open WGPU adapter")
            }
        }
    }
    Err(preferred_error)
}

enum DeviceCallbackPolicy {
    Install,
    Preserve,
}

impl WgpuContext {
    pub(super) fn ensure_available(&self) -> Result<(), WgpuBackendError> {
        if self.is_device_lost.load(Ordering::Relaxed) {
            return Err(WgpuBackendError::DeviceLost);
        }
        Ok(())
    }

    fn from_device(
        texture_updates: TextureUpdatePublisher,
        instance: Instance,
        adapter: Adapter,
        device: Device,
        queue: Queue,
        callback_policy: DeviceCallbackPolicy,
    ) -> Self {
        let is_device_lost = Arc::new(AtomicBool::new(false));
        let device = Arc::new(device);
        let queue = Arc::new(queue);
        let texture_manager = WgpuTextureManager::new(
            Arc::clone(&device),
            Arc::clone(&queue),
            texture_updates,
            Arc::clone(&is_device_lost),
        );
        if let DeviceCallbackPolicy::Install = callback_policy {
            device.on_uncaptured_error(Arc::new(|error| {
                error!(%error, "WGPU error");
            }));
            let notify_device_loss = texture_manager.device_loss_notifier();
            device.set_device_lost_callback(move |reason, message| {
                notify_device_loss();
                error!(?reason, %message, "WGPU device lost");
            });
        }

        Self {
            instance: Arc::new(instance),
            supports_base_vertex: adapter
                .get_downlevel_capabilities()
                .flags
                .contains(DownlevelFlags::BASE_VERTEX),
            adapter: Arc::new(adapter),
            retained_output_resources: RetainedOutputResources::new(&device),
            texture_manager,
            device,
            queue,
            is_device_lost,
        }
    }

    /// Creates a device, command queue, and texture manager that scenes can share.
    pub(crate) async fn try_new(
        texture_updates: TextureUpdatePublisher,
        instance: Instance,
        compatible_surface: Option<&WgpuSurface<'_>>,
        format_config: SurfaceFormatConfig,
    ) -> Result<Self, BackendCreationError> {
        let (adapter, device, queue) =
            request_render_device(&instance, compatible_surface, format_config).await?;
        Ok(Self::from_device(
            texture_updates,
            instance,
            adapter,
            device,
            queue,
            DeviceCallbackPolicy::Install,
        ))
    }

    pub(crate) fn try_from_device(
        texture_updates: TextureUpdatePublisher,
        instance: &Instance,
        adapter: &Adapter,
        device: &Device,
        queue: &Queue,
    ) -> Result<Self, BackendCreationError> {
        validate_render_device(adapter, device)?;
        Ok(Self::from_device(
            texture_updates,
            instance.clone(),
            adapter.clone(),
            device.clone(),
            queue.clone(),
            DeviceCallbackPolicy::Preserve,
        ))
    }

    pub(crate) fn device_loss_notifier(&self) -> impl Fn() + Send + Sync + 'static {
        self.texture_manager.device_loss_notifier()
    }
}

impl WgpuContext {
    /// Creates a surface compatible with this context's adapter.
    /// The backend configures it on the first render.
    pub(crate) fn create_surface(
        self: &Arc<Self>,
        target: impl Into<SurfaceTarget<'static>>,
        physical_size: (u32, u32),
        options: SurfaceOptions,
    ) -> Result<Surface<WgpuSurfaceState>, BackendCreationError> {
        let surface = self.instance.create_surface(target)?;
        self.wrap_surface(surface, physical_size, options)
    }

    pub(crate) fn wrap_surface(
        self: &Arc<Self>,
        surface: WgpuSurface<'static>,
        physical_size: (u32, u32),
        options: SurfaceOptions,
    ) -> Result<Surface<WgpuSurfaceState>, BackendCreationError> {
        let capabilities = surface.get_capabilities(&self.adapter);
        let backend = self.adapter.get_info().backend;
        let output_luminance = SurfaceOutputLuminance::for_backend(backend);
        let format_settings = surface_format_settings(&capabilities, options.format_config)?;
        let display_hdr_info = if format_settings.needs_display_info(options.hdr_headroom_config) {
            surface.display_hdr_info(&self.adapter)
        } else {
            DisplayHdrInfo::default()
        };
        let display_settings = resolve_surface_display_settings(
            format_settings,
            options.hdr_headroom_config,
            &display_hdr_info,
            output_luminance,
        );
        let format = display_settings.format;
        let configuration = wgpu::SurfaceConfiguration {
            usage: TextureUsages::RENDER_ATTACHMENT,
            color_space: format.color_space.into(),
            format: format.texture_format.into(),
            width: physical_size.0,
            height: physical_size.1,
            present_mode: if options.vsync {
                wgpu::PresentMode::AutoVsync
            } else {
                wgpu::PresentMode::AutoNoVsync
            },
            desired_maximum_frame_latency: 2,
            alpha_mode: pick_alpha_mode(&capabilities.alpha_modes, options.transparent),
            view_formats: vec![],
        };
        let presentation = SurfacePresentation::new(
            &self.device,
            &self.retained_output_resources,
            OutputColorFormat::for_surface(
                format,
                configuration.alpha_mode,
                backend,
                options.surface_auto_compression,
                display_settings.needs_linear_output_scale(),
            ),
            display_settings.hdr_headroom,
            display_settings.linear_output_scale,
        );
        Ok(Surface::from_resource(
            WgpuSurfaceState {
                surface: Some(surface),
                presentation,
                configuration,
                context: Arc::clone(self),
                transparent: options.transparent,
                format_config: options.format_config,
                hdr_headroom_config: options.hdr_headroom_config,
                surface_auto_compression: options.surface_auto_compression,
                format_settings,
                display_settings,
            },
            physical_size,
            options.vsync,
        ))
    }
}

impl WgpuBackend {
    /// Creates rendering resources on the context's device.
    pub(crate) fn new(
        context: Arc<WgpuContext>,
        physical_size: (u32, u32),
        scale_factor: f64,
        msaa_samples: u32,
    ) -> Result<Self, BackendCreationError> {
        validate_scale_factor(scale_factor)?;
        Ok(Self::initialize(
            context,
            TextureFormat::Bgra8UnormSrgb,
            physical_size,
            scale_factor,
            Self::normalize_msaa_sample_count(msaa_samples),
        ))
    }
}

fn validate_scale_factor(scale_factor: f64) -> Result<(), BackendCreationError> {
    if !scale_factor.is_finite() || scale_factor <= 0.0 {
        return Err(BackendCreationError::InvalidScaleFactor(scale_factor));
    }
    Ok(())
}
