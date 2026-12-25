use super::{Pixmap, PixmapFormat, PixmapLayout, PixmapMut, RenderTargetError};

#[test]
fn borrowed_storage_validates_bytes_per_row_size_and_overflow() {
    let empty = PixmapLayout::tightly_packed((0, 4), PixmapFormat::Bgra8);
    assert!(matches!(
        Pixmap::from_vec(Vec::new(), empty),
        Err(RenderTargetError::InvalidSize)
    ));
    let narrow = PixmapLayout::new((3, 2), PixmapFormat::Bgra8, 11);
    assert!(matches!(
        PixmapMut::new(&mut [0; 24], narrow),
        Err(RenderTargetError::InvalidStride {
            required: 12,
            provided: 11
        })
    ));
    let overflow = PixmapLayout::new((1, 3), PixmapFormat::Bgra8, usize::MAX);
    assert_eq!(overflow.byte_len(), Err(RenderTargetError::InvalidSize));
    assert!(matches!(
        PixmapMut::new(&mut [], overflow),
        Err(RenderTargetError::InvalidSize)
    ));
    let layout = PixmapLayout::new((3, 2), PixmapFormat::Bgra8, 16);
    assert_eq!(layout.byte_len(), Ok(28));
    let mut storage = [71; 27];
    assert!(matches!(
        PixmapMut::new(&mut storage, layout),
        Err(RenderTargetError::StorageTooSmall {
            required: 28,
            provided: 27
        })
    ));
    assert_eq!(storage, [71; 27]);
    let mut storage = [71; 28];
    assert!(PixmapMut::new(&mut storage, layout).is_ok());
}

#[test]
fn owned_surface_reuses_storage_and_borrows_without_copying() {
    let mut pixels = Vec::with_capacity(1024);
    pixels.resize(28, 31);
    let address = pixels.as_ptr();
    let layout = PixmapLayout::new((3, 2), PixmapFormat::Bgra8, 16);
    let mut surface = Pixmap::from_vec(pixels, layout).unwrap();
    surface.resize((8, 8)).unwrap();
    assert_eq!(surface.pixels().as_ptr(), address);
    let mut borrowed = surface.as_mut();
    borrowed.pixels_mut()[0] = 99;
    assert_eq!(surface.pixels()[0], 99);
    let previous_layout = surface.layout();
    assert_eq!(surface.resize((0, 8)), Err(RenderTargetError::InvalidSize));
    assert_eq!(surface.layout(), previous_layout);
    assert_eq!(surface.pixels()[0], 99);
}
