//! WGPU uploads, resource caches and command execution.
use crate::core::Viewport;
use crate::render_backend::Msaa;
pub use context::BackendCreationError;
pub use errors::{EffectResourceError, EffectShaderError, SurfaceError, WgpuBackendError};
use execution::effects::EffectRegistry;
#[cfg(feature = "render_metrics")]
use metrics::PhaseTimings;
use msaa::MsaaCapabilities;
pub use readback::ReadbackError;
use readback::{ArgbReadbackResources, ByteReadbackResources};
pub use render_target::WgpuRenderTarget;
use resources::{BackendResources, RendererPipelineResources};
use retained_output::{RetainedOutput, RetainedOutputResources};
use std::sync::{atomic::AtomicBool, Arc};
#[cfg(feature = "render_metrics")]
use std::time::Duration;
pub use surface::WgpuSurfaceState;
use texture_manager::WgpuTextureManager;
pub use types::GeometryBufferError;

mod construction;
mod context;
#[cfg(feature = "render_metrics")]
mod diagnostics;
mod errors;
pub(in crate::wgpu_backend) mod execution;
mod gradient;
mod interface;
#[cfg(feature = "render_metrics")]
#[doc(hidden)]
pub mod metrics;
mod msaa;
mod pipeline;
mod pipelines;
pub(in crate::wgpu_backend) mod readback;
mod render_target;
mod rendering;
pub(in crate::wgpu_backend) mod resources;
mod retained_output;
mod surface;
mod surface_format;
#[cfg(test)]
mod tests;
pub mod texture_manager;
mod texture_sampling;
mod types;
mod vertex;

pub struct WgpuContext {
    instance: Arc<wgpu::Instance>,
    adapter: Arc<wgpu::Adapter>,
    supports_base_vertex: bool,
    msaa: MsaaCapabilities,
    pub(crate) device: Arc<wgpu::Device>,
    pub(crate) queue: Arc<wgpu::Queue>,
    is_device_lost: Arc<AtomicBool>,
    texture_manager: WgpuTextureManager,
    retained_output_resources: RetainedOutputResources,
}

/// WGPU resources, uploads, execution caches and submission state.
/// No scene tree or planner is reachable through this type.
pub struct WgpuBackend {
    pub(in crate::wgpu_backend) context: Arc<WgpuContext>,
    pub(in crate::wgpu_backend) device: Arc<wgpu::Device>,
    pub(in crate::wgpu_backend) queue: Arc<wgpu::Queue>,
    render_format: wgpu::TextureFormat,

    pub(in crate::wgpu_backend) readback_bytes: Vec<u8>,
    pub(in crate::wgpu_backend) viewport: Viewport,

    pub(in crate::wgpu_backend) pipeline_resources: RendererPipelineResources,

    pub(in crate::wgpu_backend) argb_readback: Option<ArgbReadbackResources>,
    pub(in crate::wgpu_backend) byte_readback: Option<ByteReadbackResources>,
    retained_output: Option<RetainedOutput>,
    is_dirty_region_overlay_enabled: bool,

    requested_msaa: Msaa,
    effective_msaa: Msaa,

    /// `None` when MSAA is disabled. Lazily allocated on the first draw
    pub(in crate::wgpu_backend) msaa_color_texture: Option<wgpu::Texture>,
    pub(in crate::wgpu_backend) msaa_color_texture_view: Option<wgpu::TextureView>,

    /// Cached depth/stencil texture, reused across frames.
    /// Recreated on resize or MSAA sample count change.
    pub(in crate::wgpu_backend) depth_stencil_texture: Option<wgpu::Texture>,
    pub(in crate::wgpu_backend) depth_stencil_view: Option<wgpu::TextureView>,

    pub(in crate::wgpu_backend) effect_registry: EffectRegistry,

    #[cfg(feature = "render_metrics")]
    /// Per-phase timing breakdown for the most recently rendered frame.
    pub(in crate::wgpu_backend) last_phase_timings: PhaseTimings,

    #[cfg(feature = "render_metrics")]
    /// Last CPU duration reported by [`Self::last_retained_output_update_cpu_time`].
    pub(in crate::wgpu_backend) last_retained_output_update_cpu_time: Duration,

    pub(in crate::wgpu_backend) resources: BackendResources,
}

impl WgpuBackend {
    pub(crate) fn clear_caches(&mut self) {
        self.resources.clear_caches();
        self.effect_registry.clear_caches();
        self.readback_bytes = Vec::new();
        self.argb_readback = None;
        self.byte_readback = None;
        self.retained_output = None;
        self.msaa_color_texture = None;
        self.msaa_color_texture_view = None;
        self.depth_stencil_texture = None;
        self.depth_stencil_view = None;
    }

    /// Shared source textures used by this backend.
    pub fn texture_manager(&self) -> &WgpuTextureManager {
        &self.pipeline_resources.shapes.texture_manager
    }
}
