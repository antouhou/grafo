use super::msaa::MsaaCapabilities;
use super::retained_output::{OutputColorFormat, RetainedOutputResources, SurfacePresentation};
use super::surface_format::{
    resolve_surface_display_settings, surface_format_settings, SurfaceOutputLuminance,
};
use super::texture_manager::WgpuTextureManager;
use super::vertex::InstanceMetadata;
use super::{SurfaceError, WgpuBackend, WgpuBackendError, WgpuContext, WgpuSurfaceState};
use crate::core::geometry;
use crate::core::gradient::types::RAMP_RESOLUTION;
use crate::core::TextureId;
use crate::render_backend::render_target::{Surface, SurfaceFormatConfig, SurfaceOptions};
use crate::render_backend::texture_manager::{TextureManager, TextureUpdatePublisher};
use crate::render_backend::{Msaa, RenderContext, UnsupportedMsaa};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use tracing::{error, info, warn};
use wgpu::rwh::HandleError;
use wgpu::{
    Adapter, Backend, Backends, CompositeAlphaMode, Device, DeviceDescriptor, DeviceType,
    DisplayHdrInfo, DownlevelFlags, Instance, Limits, PowerPreference, Queue,
    RequestAdapterOptions, Surface as WgpuSurface, SurfaceTarget, TextureFormat, TextureUsages,
};
use wgpu::{Features, TextureFormatFeatureFlags};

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
    /// No render format on this context supports the requested MSAA mode.
    #[error(transparent)]
    UnsupportedMsaa(#[from] UnsupportedMsaa),
    /// The `scale_factor` is not finite and positive.
    #[error("Invalid scale factor: {0} (must be finite and > 0.0)")]
    InvalidScaleFactor(f64),
    /// HDR reference-white luminance is not finite and positive.
    #[error("Invalid reference-white luminance: {0} nits (must be finite and > 0.0)")]
    InvalidReferenceWhiteNits(f32),
    /// The explicit HDR headroom must be finite and positive.
    #[error("Invalid HDR headroom: {0} (must be finite and > 0.0)")]
    InvalidHdrHeadroom(f32),
    /// No suitable GPU adapter was found.
    #[error("No suitable GPU adapter available: {0}")]
    AdapterNotAvailable(#[from] wgpu::RequestAdapterError),
    /// The GPU device could not be created.
    #[error("GPU device creation failed: {0}")]
    DeviceCreationFailed(#[from] wgpu::RequestDeviceError),
    /// The adapter cannot run the coverage or blend shaders.
    #[error("Missing required shader capabilities: {0:?}")]
    MissingDownlevelFlags(DownlevelFlags),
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
    fn remove_texture(&self, texture_id: TextureId) {
        self.texture_manager.remove_texture(texture_id);
    }

    fn clear_caches(&self) {
        self.texture_manager.clear_caches();
    }
}

// Inherit unrelated limits so they never disqualify a caller's device.
fn minimum_render_limits(base: Limits) -> Limits {
    let defaults = Limits::default();
    Limits {
        // Each sampled gradient occupies one full 1D ramp.
        max_texture_dimension_1d: RAMP_RESOLUTION as u32,
        // Missing texture inputs use a single transparent pixel.
        max_texture_dimension_2d: 1,
        // Each 2D texture occupies a single array layer.
        max_texture_array_layers: 1,
        // Shapes bind coverage, background, foreground and material separately.
        max_bind_groups: 4,
        // A textured shape uses all four groups and all four vertex streams together.
        max_bind_groups_plus_vertex_buffers: 8,
        // The coverage group holds a target uniform and four storage buffers.
        max_bindings_per_bind_group: 5,
        // A gradient with under-fill can also sample both image layers.
        max_sampled_textures_per_shader_stage: 4,
        // Each of those four textures has its own sampler.
        max_samplers_per_shader_stage: 4,
        // Vertices read tiles and projections. Fragments read path and clip coverage.
        max_storage_buffers_per_shader_stage: 2,
        // Shapes use both target and material uniforms.
        max_uniform_buffers_per_shader_stage: 2,
        // Native backends count four vertex streams, two uniforms and two storage buffers.
        max_buffers_and_acceleration_structures_per_shader_stage: 8,
        // Effect parameters bind as a single uniform without a per-effect size check.
        max_uniform_buffer_binding_size: defaults.max_uniform_buffer_binding_size,
        // Coverage binds whole growing buffers without checking each binding size.
        max_storage_buffer_binding_size: defaults.max_storage_buffer_binding_size,
        // Shared geometry buffers grow with the scene without a per-upload size check.
        max_buffer_size: defaults.max_buffer_size,
        // Tessellated shapes stream geometry, transforms, colors and metadata.
        max_vertex_buffers: 4,
        // Coverage translation occupies vertex input location 13.
        max_vertex_attributes: 14,
        // Instance metadata is the widest vertex stream.
        max_vertex_buffer_array_stride: InstanceMetadata::STRIDE as u32,
        // The highest vertex-to-fragment location in the shape shaders is 9.
        max_inter_stage_shader_variables: 10,
        // Each render pass writes to a single color target.
        max_color_attachments: 1,
        // An RGBA16Float output needs four two-byte channels per sample.
        max_color_attachment_bytes_per_sample: 8,
        // The ARGB packing shader processes one pixel per invocation in a 16x16 tile.
        max_compute_invocations_per_workgroup: 16 * 16,
        // Each workgroup spans 16 pixels horizontally.
        max_compute_workgroup_size_x: 16,
        // Each workgroup spans 16 rows.
        max_compute_workgroup_size_y: 16,
        // The shader processes one image plane.
        max_compute_workgroup_size_z: 1,
        // Cover the longest texture edge in 16-pixel groups, up to WGPU's usual grid size.
        max_compute_workgroups_per_dimension: base
            .max_texture_dimension_2d
            .div_ceil(16)
            .min(defaults.max_compute_workgroups_per_dimension),
        ..base
    }
}

fn validate_render_device(adapter: &Adapter, limits: &Limits) -> Result<(), BackendCreationError> {
    // Both shader stages read coverage buffers.
    let required = DownlevelFlags::VERTEX_STORAGE
        | DownlevelFlags::FRAGMENT_STORAGE
        // Blending uses sample_index even at one sample.
        | DownlevelFlags::MULTISAMPLED_SHADING
        // ARGB readback packs rows on the GPU.
        | DownlevelFlags::COMPUTE_SHADERS;
    let missing = required - adapter.get_downlevel_capabilities().flags;
    if !missing.is_empty() {
        return Err(BackendCreationError::MissingDownlevelFlags(missing));
    }

    let mut minimum = minimum_render_limits(limits.clone());
    if adapter.get_info().backend == Backend::Dx12 {
        // D3D12 shares one descriptor heap across all live scenes and bindings.
        minimum.max_non_sampler_bindings = Limits::default().max_non_sampler_bindings;
    }
    // Strict WebGPU hides native limits on the adapter as well as the device.
    if adapter
        .limits()
        .max_buffers_and_acceleration_structures_per_shader_stage
        == 0
    {
        minimum.zero_native_only();
    }
    let mut result = Ok(());
    minimum.check_limits_with_fail_fn(limits, true, |name, required, available| {
        result = Err(BackendCreationError::InsufficientDeviceLimit {
            name,
            required,
            available,
        });
    });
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
    // Keep WGPU's usual capacity wherever the adapter supports it.
    let required_limits = Limits::default().or_worse_values_from(&adapter.limits());
    validate_render_device(adapter, &required_limits)?;
    let mut required_features = Features::empty();
    let format_features = Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
    if adapter.features().contains(format_features)
        && adapter
            .get_texture_format_features(TextureFormat::Depth24PlusStencil8)
            .flags
            .intersects(
                TextureFormatFeatureFlags::MULTISAMPLE_X2
                    | TextureFormatFeatureFlags::MULTISAMPLE_X8
                    | TextureFormatFeatureFlags::MULTISAMPLE_X16,
            )
    {
        required_features |= format_features;
    }
    #[cfg(feature = "performance_measurement")]
    {
        required_features |=
            adapter.features() & (Features::TIMESTAMP_QUERY | Features::DEPTH32FLOAT_STENCIL8);
    }
    let descriptor = DeviceDescriptor {
        required_limits,
        required_features,
        ..Default::default()
    };
    Ok(adapter.request_device(&descriptor).await?)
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
    pub(crate) fn supported_msaa_modes(&self) -> &[Msaa] {
        self.msaa.supported_modes()
    }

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
            msaa: MsaaCapabilities::new(&adapter, &device),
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
        validate_render_device(adapter, &device.limits())?;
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
        msaa: Msaa,
    ) -> Result<Self, BackendCreationError> {
        if !geometry::is_valid_scale_factor(scale_factor) {
            return Err(BackendCreationError::InvalidScaleFactor(scale_factor));
        }
        context.msaa.validate(msaa)?;
        Ok(Self::initialize(
            context,
            TextureFormat::Bgra8UnormSrgb,
            physical_size,
            scale_factor,
            msaa,
        ))
    }
}
