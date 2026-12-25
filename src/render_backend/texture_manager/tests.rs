use super::{
    AlphaMode, RgbEncoding, TexturePixels, TextureUpdatePublisher, TextureUploadFormat,
    TextureUploadLayout,
};
use crate::core::TextureId;
use crate::render_backend::PixelBufferError;
use std::sync::{Arc, Barrier};
use std::thread;

#[test]
fn strided_float_pixels_validate_crop_boundaries_and_reject_invalid_layouts() {
    let bytes = [0; 96];
    let layout = TextureUploadLayout {
        size: (2, 2),
        bytes_per_row: 48,
        format: TextureUploadFormat::Rgb32Float,
        encoding: RgbEncoding::LinearSrgb,
        alpha: AlphaMode::Opaque,
    };
    assert_eq!(layout.byte_len(), Ok(72));
    let crop = layout.pixels(&bytes[12..84]);
    assert_eq!(crop.validated_bytes(), Ok(&bytes[12..84]));
    for size in [(0, 2), (2, 0)] {
        assert_eq!(
            TextureUploadLayout { size, ..layout }
                .pixels(crop.bytes)
                .validated_bytes(),
            Err(PixelBufferError::InvalidSize),
        );
    }
    assert_eq!(
        TexturePixels {
            bytes: &crop.bytes[..71],
            ..crop
        }
        .validated_bytes(),
        Err(PixelBufferError::StorageTooSmall {
            required: 72,
            provided: 71
        }),
    );
    assert_eq!(
        TextureUploadLayout {
            bytes_per_row: 23,
            ..layout
        }
        .pixels(crop.bytes)
        .validated_bytes(),
        Err(PixelBufferError::InvalidStride {
            required: 24,
            provided: 23
        }),
    );
    assert_eq!(
        TextureUploadLayout {
            bytes_per_row: usize::MAX,
            ..layout
        }
        .pixels(crop.bytes)
        .validated_bytes(),
        Err(PixelBufferError::InvalidSize),
    );
}

#[test]
fn cloned_publishers_coalesce_changes_for_independent_subscriptions() {
    let publisher = TextureUpdatePublisher::default();
    publisher.publish(TextureId(99));
    let mut first = publisher.subscribe();
    let mut second = publisher.subscribe();
    let cloned_publisher = publisher.clone();
    publisher.publish(TextureId(1));
    cloned_publisher.publish(TextureId(1));
    cloned_publisher.publish(TextureId(2));

    let mut updates = Vec::new();
    first.drain_into(&mut updates);
    updates.sort_unstable();
    assert_eq!(updates, [TextureId(1), TextureId(2)]);
    first.drain_into(&mut updates);
    assert!(updates.is_empty());

    let mut later = publisher.subscribe();
    publisher.publish(TextureId(3));
    second.drain_into(&mut updates);
    updates.sort_unstable();
    assert_eq!(updates, [TextureId(1), TextureId(2), TextureId(3)]);
    first.drain_into(&mut updates);
    assert_eq!(updates, [TextureId(3)]);
    later.drain_into(&mut updates);
    assert_eq!(updates, [TextureId(3)]);
}

#[test]
fn concurrent_publication_and_consumption_preserve_every_change() {
    let publisher = TextureUpdatePublisher::default();
    let mut subscription = publisher.subscribe();
    let barrier = Arc::new(Barrier::new(2));
    let mut updates = Vec::new();
    thread::scope(|scope| {
        let producer_barrier = barrier.clone();
        let producer = publisher.clone();
        scope.spawn(move || {
            producer_barrier.wait();
            for texture_id in 0..256 {
                producer.publish(TextureId(texture_id));
            }
        });
        barrier.wait();
        subscription.drain_into(&mut updates);
    });
    let mut remaining = Vec::new();
    subscription.drain_into(&mut remaining);
    updates.extend(remaining);
    updates.sort_unstable();
    assert_eq!(updates, (0..256).map(TextureId).collect::<Vec<_>>());
}

#[test]
fn dropped_subscriptions_release_pending_changes_and_are_removed() {
    let publisher = TextureUpdatePublisher::default();
    let subscription = publisher.subscribe();
    let pending = Arc::downgrade(&subscription.pending);
    publisher.publish(TextureId(1));
    drop(subscription);
    assert!(pending.upgrade().is_none());
    publisher.publish(TextureId(2));
    assert!(publisher.subscriptions.lock().unwrap().is_empty());
}
