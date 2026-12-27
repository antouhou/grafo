use super::{WgpuBackendError, WgpuSurfaceState};
use crate::render_backend::render_target::{Pixmap, PixmapMut, RenderTarget, Surface};
use wgpu::{TextureDimension, TextureFormat, TextureUsages, TextureView};

pub(super) const RENDER_FORMATS: [TextureFormat; 5] = [
    TextureFormat::Bgra8Unorm,
    TextureFormat::Bgra8UnormSrgb,
    TextureFormat::Rgba8Unorm,
    TextureFormat::Rgba8UnormSrgb,
    TextureFormat::Rgba16Float,
];

/// Destinations accepted by a WGPU scene's [`render`](crate::Scene::render) method.
pub enum WgpuRenderTarget<'target> {
    /// Acquire, draw and present a frame on a Grafo surface.
    Surface(&'target mut Surface<WgpuSurfaceState>),
    /// Wait for the rendered pixels and write them into CPU memory.
    Pixmap(PixmapMut<'target>),
    /// Render into a view on the scene's device. A new view receives the full scene.
    /// Preserve the contents when reusing a view or its clones. Grafo writes only
    /// the damaged region and skips submission when nothing changed. After external
    /// writes, create a new view to request a full write.
    ///
    /// Grafo keeps a handle to the last view until the target changes or the scene's
    /// caches are cleared. GPU work may still be pending when the call returns.
    ///
    /// Supply a single-sampled 2D view with `RENDER_ATTACHMENT` usage and
    /// without `TRANSIENT_ATTACHMENT`. The view must cover only mip level zero
    /// of one layer and use the parent texture's format.
    /// Grafo reads size and format from the texture. The caller must ensure the
    /// view matches because WGPU does not expose the view descriptor.
    ///
    /// Supported formats are RGBA8 and BGRA8 UNORM (linear or sRGB) and RGBA16Float.
    /// RGB is premultiplied in linear space. Only sRGB attachments encode RGB.
    TextureView(&'target TextureView),
}

impl RenderTarget for WgpuRenderTarget<'_> {
    fn size(&self) -> (u32, u32) {
        match self {
            Self::Surface(surface) => surface.size(),
            Self::Pixmap(pixels) => pixels.size(),
            Self::TextureView(view) => (view.texture().width(), view.texture().height()),
        }
    }
}

impl<'target> From<&'target mut Surface<WgpuSurfaceState>> for WgpuRenderTarget<'target> {
    fn from(surface: &'target mut Surface<WgpuSurfaceState>) -> Self {
        Self::Surface(surface)
    }
}

impl<'target> From<PixmapMut<'target>> for WgpuRenderTarget<'target> {
    fn from(pixels: PixmapMut<'target>) -> Self {
        Self::Pixmap(pixels)
    }
}

impl<'target> From<&'target mut Pixmap> for WgpuRenderTarget<'target> {
    fn from(pixels: &'target mut Pixmap) -> Self {
        Self::Pixmap(pixels.into())
    }
}

impl<'target> From<&'target mut PixmapMut<'_>> for WgpuRenderTarget<'target> {
    fn from(pixels: &'target mut PixmapMut<'_>) -> Self {
        Self::Pixmap(pixels.into())
    }
}

impl<'target> From<&'target TextureView> for WgpuRenderTarget<'target> {
    fn from(view: &'target TextureView) -> Self {
        Self::TextureView(view)
    }
}

pub(super) fn validate_texture_target(
    view: &TextureView,
) -> Result<TextureFormat, WgpuBackendError> {
    let texture = view.texture();
    if texture.dimension() != TextureDimension::D2
        || texture.sample_count() != 1
        || !texture.usage().contains(TextureUsages::RENDER_ATTACHMENT)
        || texture
            .usage()
            .contains(TextureUsages::TRANSIENT_ATTACHMENT)
    {
        return Err(WgpuBackendError::InvalidTextureTarget);
    }
    let format = texture.format();
    if !RENDER_FORMATS.contains(&format) {
        return Err(WgpuBackendError::UnsupportedTextureTargetFormat(format));
    }
    Ok(format)
}
