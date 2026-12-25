use super::{
    automatic_hdr_headroom, render_format_for_surface, resolve_surface_color_space,
    resolve_surface_display_settings, surface_format_settings, SurfaceFormatSettings,
    SurfaceOutputLuminance,
};
use crate::render_backend::render_target::{
    HdrHeadroomConfig, ReferenceWhiteConfig, SurfaceColorSpace, SurfaceColorSpaceConfig,
    SurfaceFormat, SurfaceFormatConfig, SurfaceTextureFormat,
};
use crate::wgpu_backend::BackendCreationError;
use wgpu::{
    DisplayCoarseRange, DisplayHdrInfo, DisplayHeadroom, DisplayLuminance, SurfaceCapabilities,
    SurfaceColorSpaces, SurfaceFormatCapabilities, TextureFormat,
};

const TEXTURE_FORMATS: [(SurfaceTextureFormat, TextureFormat); 6] = [
    (SurfaceTextureFormat::Bgra8Unorm, TextureFormat::Bgra8Unorm),
    (
        SurfaceTextureFormat::Bgra8UnormSrgb,
        TextureFormat::Bgra8UnormSrgb,
    ),
    (SurfaceTextureFormat::Rgba8Unorm, TextureFormat::Rgba8Unorm),
    (
        SurfaceTextureFormat::Rgba8UnormSrgb,
        TextureFormat::Rgba8UnormSrgb,
    ),
    (
        SurfaceTextureFormat::Rgb10a2Unorm,
        TextureFormat::Rgb10a2Unorm,
    ),
    (
        SurfaceTextureFormat::Rgba16Float,
        TextureFormat::Rgba16Float,
    ),
];
const COLOR_SPACES: [(SurfaceColorSpaceConfig, SurfaceColorSpaces); 9] = [
    (SurfaceColorSpaceConfig::Srgb, SurfaceColorSpaces::SRGB),
    (
        SurfaceColorSpaceConfig::DisplayP3,
        SurfaceColorSpaces::DISPLAY_P3,
    ),
    (
        SurfaceColorSpaceConfig::ExtendedSrgbLinear,
        SurfaceColorSpaces::EXTENDED_SRGB_LINEAR,
    ),
    (
        SurfaceColorSpaceConfig::ExtendedSrgb,
        SurfaceColorSpaces::EXTENDED_SRGB,
    ),
    (
        SurfaceColorSpaceConfig::ExtendedDisplayP3,
        SurfaceColorSpaces::EXTENDED_DISPLAY_P3,
    ),
    (
        SurfaceColorSpaceConfig::Bt2100Pq(ReferenceWhiteConfig::Auto),
        SurfaceColorSpaces::BT2100_PQ,
    ),
    (
        SurfaceColorSpaceConfig::Bt2100Pq(ReferenceWhiteConfig::ExactNits(203.0)),
        SurfaceColorSpaces::BT2100_PQ,
    ),
    (
        SurfaceColorSpaceConfig::Bt2100Hlg(ReferenceWhiteConfig::Auto),
        SurfaceColorSpaces::BT2100_HLG,
    ),
    (
        SurfaceColorSpaceConfig::Bt2100Hlg(ReferenceWhiteConfig::ExactNits(203.0)),
        SurfaceColorSpaces::BT2100_HLG,
    ),
];

fn capabilities(formats: &[(TextureFormat, SurfaceColorSpaces)]) -> SurfaceCapabilities {
    SurfaceCapabilities {
        formats: formats
            .iter()
            .filter(|(_, color_spaces)| color_spaces.contains(SurfaceColorSpaces::SRGB))
            .map(|&(texture_format, _)| texture_format)
            .collect(),
        format_capabilities: formats
            .iter()
            .map(
                |&(texture_format, color_spaces)| SurfaceFormatCapabilities {
                    format: texture_format,
                    color_spaces,
                },
            )
            .collect(),
        ..Default::default()
    }
}

fn exact_format(format_settings: SurfaceFormatSettings) -> SurfaceFormatConfig {
    SurfaceFormatConfig::Exact {
        texture_format: format_settings.texture_format,
        color_space: format_settings.color_space,
    }
}

#[test]
fn linear_hdr_output_queries_display_white_without_automatic_headroom() {
    let settings = SurfaceFormatSettings {
        texture_format: SurfaceTextureFormat::Rgba16Float,
        color_space: SurfaceColorSpaceConfig::ExtendedSrgbLinear,
    };
    for headroom in [
        HdrHeadroomConfig::None,
        HdrHeadroomConfig::Explicit {
            targeted_hdr_headroom: 4.0,
        },
    ] {
        assert!(settings.needs_display_info(headroom));
    }
}

fn render_format_for_settings(format_settings: SurfaceFormatSettings) -> TextureFormat {
    render_format_for_surface(SurfaceFormat {
        texture_format: format_settings.texture_format,
        color_space: resolve_surface_color_space(
            format_settings.color_space,
            &DisplayHdrInfo::default(),
        ),
    })
}

#[test]
fn exact_selection_validates_every_public_format_and_color_space_pair() {
    for (texture_format, wgpu_texture_format) in TEXTURE_FORMATS {
        for (color_space, wgpu_color_spaces) in COLOR_SPACES {
            let format_settings = SurfaceFormatSettings {
                texture_format,
                color_space,
            };
            let capabilities = capabilities(&[(wgpu_texture_format, wgpu_color_spaces)]);
            assert_eq!(
                surface_format_settings(&capabilities, exact_format(format_settings)).unwrap(),
                format_settings,
            );
            for (unavailable_color_space, unavailable_wgpu_color_spaces) in COLOR_SPACES {
                if unavailable_wgpu_color_spaces == wgpu_color_spaces {
                    continue;
                }
                let unavailable = SurfaceFormatSettings {
                    texture_format,
                    color_space: unavailable_color_space,
                };
                assert!(matches!(
                    surface_format_settings(&capabilities, exact_format(unavailable)),
                    Err(BackendCreationError::SurfaceFormatUnavailable(requested))
                        if requested == exact_format(unavailable)
                ));
            }
        }
    }
}

#[test]
fn exact_selection_requires_the_pair_to_be_advertised_together() {
    let capabilities = capabilities(&[
        (TextureFormat::Bgra8UnormSrgb, SurfaceColorSpaces::SRGB),
        (
            TextureFormat::Rgba16Float,
            SurfaceColorSpaces::EXTENDED_SRGB_LINEAR,
        ),
    ]);
    let format_settings = SurfaceFormatSettings {
        texture_format: SurfaceTextureFormat::Rgba16Float,
        color_space: SurfaceColorSpaceConfig::Srgb,
    };
    assert!(matches!(
        surface_format_settings(&capabilities, exact_format(format_settings)),
        Err(BackendCreationError::SurfaceFormatUnavailable(requested)) if requested == exact_format(format_settings)
    ));
    assert!(matches!(
        surface_format_settings(&SurfaceCapabilities::default(), exact_format(format_settings)),
        Err(BackendCreationError::SurfaceFormatUnavailable(requested)) if requested == exact_format(format_settings)
    ));
}

#[test]
fn exact_hdr_selection_preserves_reference_white_and_rejects_invalid_luminance() {
    let capabilities = capabilities(&[(
        TextureFormat::Rgb10a2Unorm,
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
            SurfaceColorSpaceConfig::Bt2100Pq(ReferenceWhiteConfig::ExactNits(
                reference_white_nits,
            )),
            SurfaceColorSpaceConfig::Bt2100Hlg(ReferenceWhiteConfig::ExactNits(
                reference_white_nits,
            )),
        ] {
            let format_settings = SurfaceFormatSettings {
                texture_format: SurfaceTextureFormat::Rgb10a2Unorm,
                color_space,
            };
            let result = surface_format_settings(&capabilities, exact_format(format_settings));
            if reference_white_nits.is_finite() && reference_white_nits > 0.0 {
                let selected = result.unwrap();
                assert_eq!(selected, format_settings);
                assert_eq!(
                    render_format_for_settings(selected),
                    TextureFormat::Rgba16Float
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
        (TextureFormat::Rgb10a2Unorm, SurfaceColorSpaces::BT2100_PQ),
        (TextureFormat::Bgra8Unorm, SurfaceColorSpaces::DISPLAY_P3),
        (TextureFormat::Rgba8UnormSrgb, SurfaceColorSpaces::SRGB),
        (
            TextureFormat::Rgba16Float,
            SurfaceColorSpaces::EXTENDED_SRGB_LINEAR
                | SurfaceColorSpaces::EXTENDED_SRGB
                | SurfaceColorSpaces::SRGB,
        ),
        (TextureFormat::Bgra8UnormSrgb, SurfaceColorSpaces::SRGB),
    ]);
    assert_eq!(
        surface_format_settings(&capabilities, SurfaceFormatConfig::AutoSdr).unwrap(),
        SurfaceFormatSettings {
            texture_format: SurfaceTextureFormat::Bgra8UnormSrgb,
            color_space: SurfaceColorSpaceConfig::Srgb,
        }
    );
    assert_eq!(
        surface_format_settings(&capabilities, SurfaceFormatConfig::AutoHdr).unwrap(),
        SurfaceFormatSettings {
            texture_format: SurfaceTextureFormat::Rgba16Float,
            color_space: SurfaceColorSpaceConfig::ExtendedSrgbLinear,
        }
    );
}

#[test]
fn automatic_hdr_selection_finds_each_hdr_space_outside_the_default_format_list() {
    for (color_space, wgpu_color_spaces) in COLOR_SPACES {
        if matches!(
            color_space,
            SurfaceColorSpaceConfig::Srgb | SurfaceColorSpaceConfig::DisplayP3
        ) {
            continue;
        }
        let texture_format = match color_space {
            SurfaceColorSpaceConfig::Bt2100Pq(_) | SurfaceColorSpaceConfig::Bt2100Hlg(_) => {
                SurfaceTextureFormat::Rgb10a2Unorm
            }
            _ => SurfaceTextureFormat::Rgba16Float,
        };
        let capabilities = capabilities(&[(texture_format.into(), wgpu_color_spaces)]);
        assert!(capabilities.formats.is_empty());
        let expected_color_space = match color_space {
            SurfaceColorSpaceConfig::Bt2100Pq(_) => {
                SurfaceColorSpaceConfig::Bt2100Pq(ReferenceWhiteConfig::Auto)
            }
            SurfaceColorSpaceConfig::Bt2100Hlg(_) => {
                SurfaceColorSpaceConfig::Bt2100Hlg(ReferenceWhiteConfig::Auto)
            }
            _ => color_space,
        };
        assert_eq!(
            surface_format_settings(&capabilities, SurfaceFormatConfig::AutoHdr).unwrap(),
            SurfaceFormatSettings {
                texture_format,
                color_space: expected_color_space,
            }
        );
        assert!(matches!(
            surface_format_settings(&capabilities, SurfaceFormatConfig::AutoSdr),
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
                SurfaceColorSpaceConfig::Srgb | SurfaceColorSpaceConfig::DisplayP3
            ) {
                continue;
            }
            let requested = SurfaceFormatSettings {
                texture_format,
                color_space,
            };
            let capabilities = capabilities(&[(wgpu_texture_format, wgpu_color_spaces)]);
            let selected = surface_format_settings(&capabilities, exact_format(requested)).unwrap();
            assert_eq!(
                render_format_for_settings(selected),
                TextureFormat::Rgba16Float,
                "{selected:?}",
            );
        }
    }
}

#[test]
fn surface_render_formats_preserve_sdr_precision_and_display_p3_gamut() {
    for color_space in [
        SurfaceColorSpaceConfig::Srgb,
        SurfaceColorSpaceConfig::DisplayP3,
    ] {
        for (texture_format, expected) in [
            (
                SurfaceTextureFormat::Bgra8Unorm,
                TextureFormat::Bgra8UnormSrgb,
            ),
            (
                SurfaceTextureFormat::Bgra8UnormSrgb,
                TextureFormat::Bgra8UnormSrgb,
            ),
            (
                SurfaceTextureFormat::Rgba8Unorm,
                TextureFormat::Rgba8UnormSrgb,
            ),
            (
                SurfaceTextureFormat::Rgba8UnormSrgb,
                TextureFormat::Rgba8UnormSrgb,
            ),
            (
                SurfaceTextureFormat::Rgb10a2Unorm,
                TextureFormat::Rgba16Float,
            ),
            (
                SurfaceTextureFormat::Rgba16Float,
                TextureFormat::Rgba16Float,
            ),
        ] {
            let expected = if color_space == SurfaceColorSpaceConfig::DisplayP3 {
                TextureFormat::Rgba16Float
            } else {
                expected
            };
            assert_eq!(
                render_format_for_settings(SurfaceFormatSettings {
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
        (TextureFormat::Rgba8UnormSrgb, SurfaceColorSpaces::SRGB),
        (TextureFormat::Bgra8Unorm, SurfaceColorSpaces::DISPLAY_P3),
    ]);
    for color_space in [
        SurfaceColorSpaceConfig::Srgb,
        SurfaceColorSpaceConfig::DisplayP3,
    ] {
        let selected =
            surface_format_settings(&capabilities, SurfaceFormatConfig::AutoSdr).unwrap();
        assert_eq!(selected.color_space, color_space);
        assert_eq!(
            surface_format_settings(&capabilities, SurfaceFormatConfig::AutoHdr).unwrap(),
            selected,
        );
        assert_eq!(
            render_format_for_settings(selected),
            if color_space == SurfaceColorSpaceConfig::Srgb {
                TextureFormat::Rgba8UnormSrgb
            } else {
                TextureFormat::Rgba16Float
            },
        );
        capabilities.format_capabilities.remove(0);
    }
}

#[test]
fn automatic_selection_rejects_capabilities_without_a_public_format_pair() {
    for capabilities in [
        SurfaceCapabilities::default(),
        capabilities(&[(TextureFormat::Rgba32Float, SurfaceColorSpaces::SRGB)]),
    ] {
        for format_config in [SurfaceFormatConfig::AutoSdr, SurfaceFormatConfig::AutoHdr] {
            assert!(matches!(
                surface_format_settings(&capabilities, format_config),
                Err(BackendCreationError::UnsupportedSurface)
            ));
        }
    }
}

#[test]
fn automatic_headroom_uses_the_resolved_pq_and_hlg_reference_white() {
    let mut display_hdr_info = DisplayHdrInfo {
        luminance: Some(DisplayLuminance {
            max_nits: Some(1000.0),
            sdr_white_nits: Some(200.0),
            ..Default::default()
        }),
        ..Default::default()
    };
    for color_space in [
        SurfaceColorSpace::Bt2100Pq {
            reference_white_nits: 400.0,
        },
        SurfaceColorSpace::Bt2100Hlg {
            reference_white_nits: 400.0,
        },
    ] {
        assert_eq!(
            automatic_hdr_headroom(color_space, &display_hdr_info),
            Some(2.5)
        );
    }
    for color_space in [
        SurfaceColorSpaceConfig::Bt2100Pq(ReferenceWhiteConfig::Auto),
        SurfaceColorSpaceConfig::Bt2100Hlg(ReferenceWhiteConfig::Auto),
    ] {
        let resolved_color_space = resolve_surface_color_space(color_space, &display_hdr_info);
        assert_eq!(
            automatic_hdr_headroom(resolved_color_space, &display_hdr_info),
            Some(5.0)
        );
        display_hdr_info.luminance.as_mut().unwrap().sdr_white_nits = Some(100.0);
        assert_eq!(
            automatic_hdr_headroom(resolved_color_space, &display_hdr_info),
            Some(5.0)
        );
        let refreshed_color_space = resolve_surface_color_space(color_space, &display_hdr_info);
        assert_eq!(
            automatic_hdr_headroom(refreshed_color_space, &display_hdr_info),
            Some(10.0)
        );
        display_hdr_info.luminance.as_mut().unwrap().sdr_white_nits = Some(200.0);
    }
}

#[test]
fn automatic_headroom_preserves_relative_display_hints_and_sdr_limits() {
    let mut display_hdr_info = DisplayHdrInfo {
        headroom: Some(DisplayHeadroom {
            current: Some(5.0),
            ..Default::default()
        }),
        ..Default::default()
    };
    for color_space in [
        SurfaceColorSpace::Bt2100Pq {
            reference_white_nits: 406.0,
        },
        SurfaceColorSpace::Bt2100Hlg {
            reference_white_nits: 406.0,
        },
    ] {
        assert_eq!(
            automatic_hdr_headroom(color_space, &display_hdr_info),
            Some(2.5)
        );
    }
    for color_space in [
        SurfaceColorSpaceConfig::Bt2100Pq(ReferenceWhiteConfig::Auto),
        SurfaceColorSpaceConfig::Bt2100Hlg(ReferenceWhiteConfig::Auto),
        SurfaceColorSpaceConfig::ExtendedSrgbLinear,
        SurfaceColorSpaceConfig::ExtendedSrgb,
        SurfaceColorSpaceConfig::ExtendedDisplayP3,
    ] {
        let resolved_color_space = resolve_surface_color_space(color_space, &display_hdr_info);
        assert_eq!(
            automatic_hdr_headroom(resolved_color_space, &display_hdr_info),
            Some(5.0)
        );
    }
    display_hdr_info.headroom = None;
    display_hdr_info.luminance = Some(DisplayLuminance {
        max_nits: Some(1000.0),
        sdr_white_nits: Some(200.0),
        ..Default::default()
    });
    display_hdr_info.coarse = Some(DisplayCoarseRange {
        high_dynamic_range: Some(false),
        ..Default::default()
    });
    for color_space in [
        SurfaceColorSpace::Bt2100Pq {
            reference_white_nits: 400.0,
        },
        SurfaceColorSpace::Bt2100Hlg {
            reference_white_nits: 400.0,
        },
    ] {
        assert_eq!(
            automatic_hdr_headroom(color_space, &display_hdr_info),
            Some(0.5)
        );
    }
}

#[test]
fn automatic_headroom_rejects_unavailable_and_invalid_display_hints() {
    for color_space in [
        SurfaceColorSpace::Bt2100Pq {
            reference_white_nits: 400.0,
        },
        SurfaceColorSpace::Bt2100Hlg {
            reference_white_nits: 400.0,
        },
        SurfaceColorSpace::ExtendedSrgbLinear,
    ] {
        assert_eq!(
            automatic_hdr_headroom(color_space, &DisplayHdrInfo::default()),
            None
        );
        for current in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -1.0] {
            let display_hdr_info = DisplayHdrInfo {
                headroom: Some(DisplayHeadroom {
                    current: Some(current),
                    ..Default::default()
                }),
                ..Default::default()
            };
            assert_eq!(automatic_hdr_headroom(color_space, &display_hdr_info), None);
        }
    }
}

#[test]
fn scrgb_display_refresh_updates_white_across_headroom_configurations() {
    let settings = SurfaceFormatSettings {
        texture_format: SurfaceTextureFormat::Rgba16Float,
        color_space: SurfaceColorSpaceConfig::ExtendedSrgbLinear,
    };
    for config in [
        HdrHeadroomConfig::None,
        HdrHeadroomConfig::Auto,
        HdrHeadroomConfig::Explicit {
            targeted_hdr_headroom: 4.0,
        },
    ] {
        for (white, expected_headroom) in [(200.0, 5.0), (100.0, 10.0)] {
            let display = DisplayHdrInfo {
                luminance: Some(DisplayLuminance {
                    max_nits: Some(1000.0),
                    sdr_white_nits: Some(white),
                    ..Default::default()
                }),
                ..Default::default()
            };
            let resolved = resolve_surface_display_settings(
                settings,
                config,
                &display,
                SurfaceOutputLuminance::Scrgb,
            );
            assert_eq!(resolved.linear_output_scale * 80.0, white);
            assert!(resolved.needs_linear_output_scale());
            assert_eq!(
                resolved.hdr_headroom,
                match config {
                    HdrHeadroomConfig::None => None,
                    HdrHeadroomConfig::Auto => Some(expected_headroom),
                    HdrHeadroomConfig::Explicit {
                        targeted_hdr_headroom,
                    } => Some(targeted_hdr_headroom),
                }
            );
            if config == HdrHeadroomConfig::Auto {
                assert_eq!(
                    resolved.hdr_headroom.unwrap() * resolved.linear_output_scale * 80.0,
                    1000.0
                );
            }
            let relative = resolve_surface_display_settings(
                settings,
                config,
                &display,
                SurfaceOutputLuminance::SdrRelative,
            );
            assert_eq!(relative.linear_output_scale, 1.0);
            assert!(!relative.needs_linear_output_scale());
            assert_eq!(relative.hdr_headroom, resolved.hdr_headroom);
        }
    }
}

#[test]
fn scrgb_output_uses_fallback_white_and_preserves_sdr_mode() {
    let settings = SurfaceFormatSettings {
        texture_format: SurfaceTextureFormat::Rgba16Float,
        color_space: SurfaceColorSpaceConfig::ExtendedSrgbLinear,
    };
    for white in [
        None,
        Some(0.0),
        Some(-1.0),
        Some(f32::NAN),
        Some(f32::INFINITY),
    ] {
        let mut display = DisplayHdrInfo {
            luminance: Some(DisplayLuminance {
                max_nits: Some(1000.0),
                sdr_white_nits: white,
                ..Default::default()
            }),
            ..Default::default()
        };
        let hdr = resolve_surface_display_settings(
            settings,
            HdrHeadroomConfig::Auto,
            &display,
            SurfaceOutputLuminance::Scrgb,
        );
        assert_eq!(hdr.linear_output_scale, 203.0 / 80.0);
        assert_eq!(hdr.hdr_headroom, None);
        display.coarse = Some(DisplayCoarseRange {
            high_dynamic_range: Some(false),
            ..Default::default()
        });
        let sdr = resolve_surface_display_settings(
            settings,
            HdrHeadroomConfig::Auto,
            &display,
            SurfaceOutputLuminance::Scrgb,
        );
        assert_eq!(sdr.linear_output_scale, 1.0);
        assert!(!sdr.needs_linear_output_scale());
        assert_eq!(sdr.hdr_headroom, Some(1.0));
    }
}

#[test]
fn pq_and_hlg_display_settings_do_not_apply_scrgb_scaling() {
    let display = DisplayHdrInfo {
        luminance: Some(DisplayLuminance {
            max_nits: Some(1000.0),
            sdr_white_nits: Some(200.0),
            ..Default::default()
        }),
        ..Default::default()
    };
    for (color_space, expected_headroom) in [
        (
            SurfaceColorSpaceConfig::Bt2100Pq(ReferenceWhiteConfig::Auto),
            5.0,
        ),
        (
            SurfaceColorSpaceConfig::Bt2100Hlg(ReferenceWhiteConfig::Auto),
            5.0,
        ),
        (
            SurfaceColorSpaceConfig::Bt2100Pq(ReferenceWhiteConfig::ExactNits(400.0)),
            2.5,
        ),
        (
            SurfaceColorSpaceConfig::Bt2100Hlg(ReferenceWhiteConfig::ExactNits(400.0)),
            2.5,
        ),
    ] {
        for output_luminance in [
            SurfaceOutputLuminance::Scrgb,
            SurfaceOutputLuminance::SdrRelative,
            SurfaceOutputLuminance::Unknown,
        ] {
            let resolved = resolve_surface_display_settings(
                SurfaceFormatSettings {
                    texture_format: SurfaceTextureFormat::Rgb10a2Unorm,
                    color_space,
                },
                HdrHeadroomConfig::Auto,
                &display,
                output_luminance,
            );
            assert_eq!(resolved.linear_output_scale, 1.0);
            assert_eq!(resolved.hdr_headroom, Some(expected_headroom));
        }
    }
}

#[test]
fn scrgb_selection_preserves_advertised_encoded_extended_outputs() {
    let capabilities = capabilities(&[
        (
            TextureFormat::Rgba16Float,
            SurfaceColorSpaces::EXTENDED_SRGB | SurfaceColorSpaces::EXTENDED_DISPLAY_P3,
        ),
        (TextureFormat::Rgb10a2Unorm, SurfaceColorSpaces::BT2100_PQ),
        (TextureFormat::Bgra8UnormSrgb, SurfaceColorSpaces::SRGB),
    ]);
    let selected = surface_format_settings(&capabilities, SurfaceFormatConfig::AutoHdr).unwrap();
    assert_eq!(selected.color_space, SurfaceColorSpaceConfig::ExtendedSrgb);
    for color_space in [
        SurfaceColorSpaceConfig::ExtendedSrgb,
        SurfaceColorSpaceConfig::ExtendedDisplayP3,
    ] {
        let requested = SurfaceFormatConfig::Exact {
            texture_format: SurfaceTextureFormat::Rgba16Float,
            color_space,
        };
        let selected = surface_format_settings(&capabilities, requested).unwrap();
        assert_eq!(selected.color_space, color_space);
    }
}

#[test]
fn encoded_scrgb_resolves_white_without_automatic_headroom() {
    let settings = SurfaceFormatSettings {
        texture_format: SurfaceTextureFormat::Rgba16Float,
        color_space: SurfaceColorSpaceConfig::ExtendedSrgb,
    };
    assert!(settings.needs_display_info(HdrHeadroomConfig::None));
    let display = DisplayHdrInfo {
        luminance: Some(DisplayLuminance {
            max_nits: Some(1000.0),
            sdr_white_nits: Some(200.0),
            ..Default::default()
        }),
        ..Default::default()
    };
    for (display, expected_scale) in [(display, 2.5), (DisplayHdrInfo::default(), 203.0 / 80.0)] {
        let resolved = resolve_surface_display_settings(
            settings,
            HdrHeadroomConfig::None,
            &display,
            SurfaceOutputLuminance::Scrgb,
        );
        assert_eq!(resolved.linear_output_scale, expected_scale);
        assert!(resolved.needs_linear_output_scale());
        assert_eq!(resolved.hdr_headroom, None);
        let relative = resolve_surface_display_settings(
            settings,
            HdrHeadroomConfig::None,
            &display,
            SurfaceOutputLuminance::SdrRelative,
        );
        assert_eq!(relative.linear_output_scale, 1.0);
        assert!(!relative.needs_linear_output_scale());
    }
}
