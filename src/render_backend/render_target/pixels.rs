use super::{RenderTarget, RenderTargetError};
use crate::render_backend::pixel_buffer;

/// Channel order for pixmap output.
/// RGB is premultiplied in linear space, then encoded as sRGB. Alpha is linear.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixmapFormat {
    /// Four bytes per pixel in blue, green, red, alpha order.
    Bgra8,
    /// Four bytes per pixel in red, green, blue, alpha order.
    Rgba8,
    /// Native-endian `u32` words whose numeric value is `0xAARRGGBB`.
    Argb32,
}

/// Pixmap dimensions in pixels, output format, and row stride in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PixmapLayout {
    size: (u32, u32),
    format: PixmapFormat,
    stride: usize,
    byte_len: usize,
}

impl PixmapLayout {
    pub fn new(
        size: (u32, u32),
        format: PixmapFormat,
        stride: usize,
    ) -> Result<Self, RenderTargetError> {
        let byte_len = pixel_buffer::required_byte_len(size, 4, stride)?;
        Ok(Self {
            size,
            format,
            stride,
            byte_len,
        })
    }

    pub fn tightly_packed(
        size: (u32, u32),
        format: PixmapFormat,
    ) -> Result<Self, RenderTargetError> {
        let stride = (size.0 as usize)
            .checked_mul(4)
            .ok_or(RenderTargetError::InvalidSize)?;
        Self::new(size, format, stride)
    }

    pub fn size(&self) -> (u32, u32) {
        self.size
    }
    pub fn format(&self) -> PixmapFormat {
        self.format
    }
    pub fn stride(&self) -> usize {
        self.stride
    }
    /// Minimum storage size; padding after the final row is optional.
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    fn validate_storage(&self, length: usize) -> Result<(), RenderTargetError> {
        Ok(pixel_buffer::validate_storage(self.byte_len, length)?)
    }
}

/// A mutable view of a pixel buffer. Rendering preserves row padding and trailing bytes.
pub struct PixmapMut<'pixels> {
    pixels: &'pixels mut [u8],
    layout: PixmapLayout,
}

impl<'pixels> PixmapMut<'pixels> {
    pub fn new(pixels: &'pixels mut [u8], layout: PixmapLayout) -> Result<Self, RenderTargetError> {
        layout.validate_storage(pixels.len())?;
        Ok(Self { pixels, layout })
    }

    pub fn bgra8(pixels: &'pixels mut [u8], size: (u32, u32)) -> Result<Self, RenderTargetError> {
        Self::new(
            pixels,
            PixmapLayout::tightly_packed(size, PixmapFormat::Bgra8)?,
        )
    }

    pub fn argb32(pixels: &'pixels mut [u32], size: (u32, u32)) -> Result<Self, RenderTargetError> {
        Self::new(
            bytemuck::cast_slice_mut(pixels),
            PixmapLayout::tightly_packed(size, PixmapFormat::Argb32)?,
        )
    }

    pub fn layout(&self) -> PixmapLayout {
        self.layout
    }
    pub fn pixels(&self) -> &[u8] {
        self.pixels
    }
    pub fn pixels_mut(&mut self) -> &mut [u8] {
        self.pixels
    }
    pub fn as_mut(&mut self) -> PixmapMut<'_> {
        PixmapMut {
            pixels: self.pixels,
            layout: self.layout,
        }
    }
}

impl RenderTarget for PixmapMut<'_> {
    fn size(&self) -> (u32, u32) {
        self.layout.size()
    }
}

impl<'target> From<&'target mut PixmapMut<'_>> for PixmapMut<'target> {
    fn from(pixels: &'target mut PixmapMut<'_>) -> Self {
        pixels.as_mut()
    }
}

/// A pixel buffer with owned, resizable storage.
pub struct Pixmap {
    pixels: Vec<u8>,
    layout: PixmapLayout,
}

impl Pixmap {
    pub fn new(size: (u32, u32), format: PixmapFormat) -> Result<Self, RenderTargetError> {
        let layout = PixmapLayout::tightly_packed(size, format)?;
        Ok(Self {
            pixels: vec![0; layout.byte_len()],
            layout,
        })
    }

    /// Takes ownership of the buffer, including any row padding or trailing bytes.
    pub fn from_vec(pixels: Vec<u8>, layout: PixmapLayout) -> Result<Self, RenderTargetError> {
        layout.validate_storage(pixels.len())?;
        Ok(Self { pixels, layout })
    }

    /// Resizes the buffer to tightly packed rows, reusing capacity when possible.
    /// Truncates excess bytes or fills new bytes with zero. Does not resample the image.
    pub fn resize(&mut self, size: (u32, u32)) -> Result<(), RenderTargetError> {
        let layout = PixmapLayout::tightly_packed(size, self.layout.format())?;
        self.pixels.resize(layout.byte_len(), 0);
        self.layout = layout;
        Ok(())
    }

    pub fn layout(&self) -> PixmapLayout {
        self.layout
    }
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }
    pub fn pixels_mut(&mut self) -> &mut [u8] {
        &mut self.pixels
    }
    pub fn into_pixels(self) -> Vec<u8> {
        self.pixels
    }
    pub fn as_mut(&mut self) -> PixmapMut<'_> {
        PixmapMut {
            pixels: &mut self.pixels,
            layout: self.layout,
        }
    }
}

impl<'target> From<&'target mut Pixmap> for PixmapMut<'target> {
    fn from(pixels: &'target mut Pixmap) -> Self {
        pixels.as_mut()
    }
}
