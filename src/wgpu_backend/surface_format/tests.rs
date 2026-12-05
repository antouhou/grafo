use super::{render_format_for_surface, select_surface_format};
use crate::render_backend::render_target::{
    ReferenceWhite, SurfaceColorSpace, SurfaceFormat, SurfaceFormatConfig, TextureFormat,
};
use crate::wgpu_backend::BackendCreationError;
use wgpu::{
    SurfaceCapabilities, SurfaceColorSpaces, SurfaceFormatCapabilities,
    TextureFormat as WgpuTextureFormat,
};

const TEXTURE_FORMATS: [(TextureFormat, WgpuTextureFormat); 6] = [
    (TextureFormat::Bgra8Unorm, WgpuTextureFormat::Bgra8Unorm),
    (
        TextureFormat::Bgra8UnormSrgb,
        WgpuTextureFormat::Bgra8UnormSrgb,
    ),
    (TextureFormat::Rgba8Unorm, WgpuTextureFormat::Rgba8Unorm),
    (
        TextureFormat::Rgba8UnormSrgb,
        WgpuTextureFormat::Rgba8UnormSrgb,
    ),
    (TextureFormat::Rgb10a2Unorm, WgpuTextureFormat::Rgb10a2Unorm),
    (TextureFormat::Rgba16Float, WgpuTextureFormat::Rgba16Float),
];
const COLOR_SPACES: [(SurfaceColorSpace, SurfaceColorSpaces); 9] = [
    (SurfaceColorSpace::Srgb, SurfaceColorSpaces::SRGB),
    (SurfaceColorSpace::DisplayP3, SurfaceColorSpaces::DISPLAY_P3),
    (
        SurfaceColorSpace::ExtendedSrgbLinear,
        SurfaceColorSpaces::EXTENDED_SRGB_LINEAR,
    ),
    (
        SurfaceColorSpace::ExtendedSrgb,
        SurfaceColorSpaces::EXTENDED_SRGB,
    ),
    (
        SurfaceColorSpace::ExtendedDisplayP3,
        SurfaceColorSpaces::EXTENDED_DISPLAY_P3,
    ),
    (
        SurfaceColorSpace::Bt2100Pq(ReferenceWhite::Auto),
        SurfaceColorSpaces::BT2100_PQ,
    ),
    (
        SurfaceColorSpace::Bt2100Pq(ReferenceWhite::ExactReferenceNits(203.0)),
        SurfaceColorSpaces::BT2100_PQ,
    ),
    (
        SurfaceColorSpace::Bt2100Hlg(ReferenceWhite::Auto),
        SurfaceColorSpaces::BT2100_HLG,
    ),
    (
        SurfaceColorSpace::Bt2100Hlg(ReferenceWhite::ExactReferenceNits(203.0)),
        SurfaceColorSpaces::BT2100_HLG,
    ),
];

fn capabilities(formats: &[(WgpuTextureFormat, SurfaceColorSpaces)]) -> SurfaceCapabilities {
    SurfaceCapabilities {
        formats: formats
            .iter()
            .filter(|(_, color_spaces)| color_spaces.contains(SurfaceColorSpaces::SRGB))
            .map(|&(format, _)| format)
            .collect(),
        format_capabilities: formats
            .iter()
            .map(|&(format, color_spaces)| SurfaceFormatCapabilities {
                format,
                color_spaces,
            })
            .collect(),
        ..Default::default()
    }
}

#[test]
fn exact_selection_validates_every_public_format_and_color_space_pair() {
    for (texture_format, wgpu_texture_format) in TEXTURE_FORMATS {
        for (color_space, wgpu_color_spaces) in COLOR_SPACES {
            let format = SurfaceFormat {
                texture_format,
                color_space,
            };
            let capabilities = capabilities(&[(wgpu_texture_format, wgpu_color_spaces)]);
            assert_eq!(
                select_surface_format(&capabilities, SurfaceFormatConfig::Exact(format)).unwrap(),
                format,
            );
            for (unavailable_color_space, unavailable_wgpu_color_spaces) in COLOR_SPACES {
                if unavailable_wgpu_color_spaces == wgpu_color_spaces {
                    continue;
                }
                let unavailable = SurfaceFormat {
                    texture_format,
                    color_space: unavailable_color_space,
                };
                assert!(matches!(
                    select_surface_format(&capabilities, SurfaceFormatConfig::Exact(unavailable)),
                    Err(BackendCreationError::SurfaceFormatUnavailable(requested))
                        if requested == unavailable
                ));
            }
        }
    }
}

#[test]
fn exact_selection_requires_the_pair_to_be_advertised_together() {
    let capabilities = capabilities(&[
        (WgpuTextureFormat::Bgra8UnormSrgb, SurfaceColorSpaces::SRGB),
        (
            WgpuTextureFormat::Rgba16Float,
            SurfaceColorSpaces::EXTENDED_SRGB_LINEAR,
        ),
    ]);
    let format = SurfaceFormat {
        texture_format: TextureFormat::Rgba16Float,
        color_space: SurfaceColorSpace::Srgb,
    };
    assert!(matches!(
        select_surface_format(&capabilities, SurfaceFormatConfig::Exact(format)),
        Err(BackendCreationError::SurfaceFormatUnavailable(requested)) if requested == format
    ));
    assert!(matches!(
        select_surface_format(&SurfaceCapabilities::default(), SurfaceFormatConfig::Exact(format)),
        Err(BackendCreationError::SurfaceFormatUnavailable(requested)) if requested == format
    ));
}

#[test]
fn exact_hdr_selection_preserves_reference_white_and_rejects_invalid_luminance() {
    let capabilities = capabilities(&[(
        WgpuTextureFormat::Rgb10a2Unorm,
        SurfaceColorSpaces::BT2100_PQ | SurfaceColorSpaces::BT2100_HLG,
    )]);
    for reference_white_nits in [
        80.0,
        100.0,
        203.0,
        400.0,
        0.0,
        -1.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        for color_space in [
            SurfaceColorSpace::Bt2100Pq(ReferenceWhite::ExactReferenceNits(reference_white_nits)),
            SurfaceColorSpace::Bt2100Hlg(ReferenceWhite::ExactReferenceNits(reference_white_nits)),
        ] {
            let format = SurfaceFormat {
                texture_format: TextureFormat::Rgb10a2Unorm,
                color_space,
            };
            let result = select_surface_format(&capabilities, SurfaceFormatConfig::Exact(format));
            if reference_white_nits.is_finite() && reference_white_nits > 0.0 {
                let selected = result.unwrap();
                assert_eq!(selected, format);
                assert_eq!(
                    render_format_for_surface(selected),
                    WgpuTextureFormat::Rgba16Float
                );
            } else {
                assert!(matches!(
                    result,
                    Err(BackendCreationError::InvalidReferenceWhiteNits(_))
                ));
            }
        }
    }
}

#[test]
fn automatic_selection_prefers_srgb_for_sdr_and_linear_float_for_hdr() {
    let capabilities = capabilities(&[
        (
            WgpuTextureFormat::Rgb10a2Unorm,
            SurfaceColorSpaces::BT2100_PQ,
        ),
        (
            WgpuTextureFormat::Bgra8Unorm,
            SurfaceColorSpaces::DISPLAY_P3,
        ),
        (WgpuTextureFormat::Rgba8UnormSrgb, SurfaceColorSpaces::SRGB),
        (
            WgpuTextureFormat::Rgba16Float,
            SurfaceColorSpaces::EXTENDED_SRGB_LINEAR
                | SurfaceColorSpaces::EXTENDED_SRGB
                | SurfaceColorSpaces::SRGB,
        ),
        (WgpuTextureFormat::Bgra8UnormSrgb, SurfaceColorSpaces::SRGB),
    ]);
    assert_eq!(
        select_surface_format(&capabilities, SurfaceFormatConfig::AutoSdr).unwrap(),
        SurfaceFormat {
            texture_format: TextureFormat::Bgra8UnormSrgb,
            color_space: SurfaceColorSpace::Srgb,
        }
    );
    assert_eq!(
        select_surface_format(&capabilities, SurfaceFormatConfig::AutoHdr).unwrap(),
        SurfaceFormat {
            texture_format: TextureFormat::Rgba16Float,
            color_space: SurfaceColorSpace::ExtendedSrgbLinear,
        }
    );
}

#[test]
fn automatic_hdr_selection_finds_each_hdr_space_outside_the_default_format_list() {
    for (color_space, wgpu_color_spaces) in COLOR_SPACES {
        if matches!(
            color_space,
            SurfaceColorSpace::Srgb | SurfaceColorSpace::DisplayP3
        ) {
            continue;
        }
        let texture_format = match color_space {
            SurfaceColorSpace::Bt2100Pq(_) | SurfaceColorSpace::Bt2100Hlg(_) => {
                TextureFormat::Rgb10a2Unorm
            }
            _ => TextureFormat::Rgba16Float,
        };
        let capabilities = capabilities(&[(texture_format.into(), wgpu_color_spaces)]);
        assert!(capabilities.formats.is_empty());
        let expected_color_space = match color_space {
            SurfaceColorSpace::Bt2100Pq(_) => SurfaceColorSpace::Bt2100Pq(ReferenceWhite::Auto),
            SurfaceColorSpace::Bt2100Hlg(_) => SurfaceColorSpace::Bt2100Hlg(ReferenceWhite::Auto),
            _ => color_space,
        };
        assert_eq!(
            select_surface_format(&capabilities, SurfaceFormatConfig::AutoHdr).unwrap(),
            SurfaceFormat {
                texture_format,
                color_space: expected_color_space,
            }
        );
        assert!(matches!(
            select_surface_format(&capabilities, SurfaceFormatConfig::AutoSdr),
            Err(BackendCreationError::UnsupportedSurface)
        ));
    }
}

#[test]
fn hdr_surfaces_render_in_float_regardless_of_surface_channel_storage() {
    for (texture_format, wgpu_texture_format) in TEXTURE_FORMATS {
        for (color_space, wgpu_color_spaces) in COLOR_SPACES {
            if matches!(
                color_space,
                SurfaceColorSpace::Srgb | SurfaceColorSpace::DisplayP3
            ) {
                continue;
            }
            let requested = SurfaceFormat {
                texture_format,
                color_space,
            };
            let capabilities = capabilities(&[(wgpu_texture_format, wgpu_color_spaces)]);
            let selected =
                select_surface_format(&capabilities, SurfaceFormatConfig::Exact(requested))
                    .unwrap();
            assert_eq!(
                render_format_for_surface(selected),
                WgpuTextureFormat::Rgba16Float,
                "{selected:?}",
            );
        }
    }
}

#[test]
fn surface_render_formats_preserve_sdr_precision_and_display_p3_gamut() {
    for color_space in [SurfaceColorSpace::Srgb, SurfaceColorSpace::DisplayP3] {
        for (texture_format, expected) in [
            (TextureFormat::Bgra8Unorm, WgpuTextureFormat::Bgra8UnormSrgb),
            (
                TextureFormat::Bgra8UnormSrgb,
                WgpuTextureFormat::Bgra8UnormSrgb,
            ),
            (TextureFormat::Rgba8Unorm, WgpuTextureFormat::Rgba8UnormSrgb),
            (
                TextureFormat::Rgba8UnormSrgb,
                WgpuTextureFormat::Rgba8UnormSrgb,
            ),
            (TextureFormat::Rgb10a2Unorm, WgpuTextureFormat::Rgba16Float),
            (TextureFormat::Rgba16Float, WgpuTextureFormat::Rgba16Float),
        ] {
            let expected = if color_space == SurfaceColorSpace::DisplayP3 {
                WgpuTextureFormat::Rgba16Float
            } else {
                expected
            };
            assert_eq!(
                render_format_for_surface(SurfaceFormat {
                    texture_format,
                    color_space,
                }),
                expected,
            );
        }
    }
}

#[test]
fn automatic_hdr_fallback_matches_sdr_selection_including_display_p3() {
    let mut capabilities = capabilities(&[
        (WgpuTextureFormat::Rgba8UnormSrgb, SurfaceColorSpaces::SRGB),
        (
            WgpuTextureFormat::Bgra8Unorm,
            SurfaceColorSpaces::DISPLAY_P3,
        ),
    ]);
    for color_space in [SurfaceColorSpace::Srgb, SurfaceColorSpace::DisplayP3] {
        let selected = select_surface_format(&capabilities, SurfaceFormatConfig::AutoSdr).unwrap();
        assert_eq!(selected.color_space, color_space);
        assert_eq!(
            select_surface_format(&capabilities, SurfaceFormatConfig::AutoHdr).unwrap(),
            selected,
        );
        assert_eq!(
            render_format_for_surface(selected),
            if color_space == SurfaceColorSpace::Srgb {
                WgpuTextureFormat::Rgba8UnormSrgb
            } else {
                WgpuTextureFormat::Rgba16Float
            },
        );
        capabilities.format_capabilities.remove(0);
    }
}

#[test]
fn automatic_selection_rejects_capabilities_without_a_public_format_pair() {
    for capabilities in [
        SurfaceCapabilities::default(),
        capabilities(&[(WgpuTextureFormat::Rgba32Float, SurfaceColorSpaces::SRGB)]),
    ] {
        for format_config in [SurfaceFormatConfig::AutoSdr, SurfaceFormatConfig::AutoHdr] {
            assert!(matches!(
                select_surface_format(&capabilities, format_config),
                Err(BackendCreationError::UnsupportedSurface)
            ));
        }
    }
}
