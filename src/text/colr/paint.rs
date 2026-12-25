use crate::core::colr::Paint;
use crate::core::gradient::types::GradientStops;
use crate::core::{
    Color, ConicGradientDesc, Gradient, GradientStop, GradientStopOffset, LinearGradientDesc,
    LinearGradientLine, RadialGradientDesc, RadialGradientSize, SpreadMode,
};
use skrifa::color::{Brush, Color as PaletteColor, ColorStop, Extend};
use std::{f32::consts::TAU, iter};

fn color(palette: &[PaletteColor], index: u16, alpha: f32) -> Option<Color> {
    if index == 0xffff {
        // TODO: Bind foreground gradient stops to the text fill.
        return Some(Color::from_srgba_f32(0.0, 0.0, 0.0, alpha));
    }
    let color = palette.get(usize::from(index))?;
    Some(Color::from_srgba_f32(
        f32::from(color.red) / 255.0,
        f32::from(color.green) / 255.0,
        f32::from(color.blue) / 255.0,
        f32::from(color.alpha) / 255.0 * alpha,
    ))
}

fn foreground_paint(color_stops: &[ColorStop]) -> Option<Paint> {
    let first = color_stops.first()?;
    color_stops
        .iter()
        .all(|stop| stop.palette_index == 0xffff && stop.alpha == first.alpha)
        .then_some(Paint::TextFill {
            opacity: first.alpha,
        })
}

fn stops(
    palette: &[PaletteColor],
    color_stops: &[ColorStop],
    extend: Extend,
    should_reverse: bool,
    position: impl Fn(f32) -> GradientStopOffset,
) -> Option<(GradientStops, SpreadMode)> {
    let spread = match extend {
        Extend::Pad | Extend::Unknown => SpreadMode::Pad,
        Extend::Repeat | Extend::Reflect => SpreadMode::Repeat,
    };
    let reflected_count = if extend == Extend::Reflect {
        color_stops.len()
    } else {
        0
    };
    let color_stops = (0..color_stops.len()).map(|index| {
        let index = if should_reverse {
            color_stops.len() - 1 - index
        } else {
            index
        };
        let stop = &color_stops[index];
        (
            stop,
            if should_reverse {
                1.0 - stop.offset
            } else {
                stop.offset
            },
        )
    });
    let stops = color_stops
        .clone()
        .chain(
            color_stops
                .rev()
                .take(reflected_count)
                .map(|(stop, offset)| (stop, 2.0 - offset)),
        )
        .map(|(stop, offset)| {
            Some(GradientStop::at_position(
                position(offset),
                color(palette, stop.palette_index, stop.alpha)?,
            ))
        })
        .collect::<Option<GradientStops>>()?;
    Some((stops, spread))
}

pub(super) fn convert(brush: Brush<'_>, palette: &[PaletteColor]) -> Option<Paint> {
    let gradient = match brush {
        Brush::Solid {
            palette_index: 0xffff,
            alpha,
        } => return Some(Paint::TextFill { opacity: alpha }),
        Brush::Solid {
            palette_index,
            alpha,
        } => {
            return Some(Paint::Intrinsic(
                color(palette, palette_index, alpha)?.into(),
            ))
        }
        Brush::LinearGradient {
            p0,
            p1,
            color_stops,
            extend,
        } => {
            if let Some(paint) = foreground_paint(color_stops) {
                return Some(paint);
            }
            let (stops, spread) = stops(
                palette,
                color_stops,
                extend,
                false,
                GradientStopOffset::linear_radial_normalized,
            )?;
            Gradient::linear(
                LinearGradientDesc::new(
                    LinearGradientLine {
                        start: [p0.x, -p0.y],
                        end: [p1.x, -p1.y],
                    },
                    stops,
                )
                .with_spread(spread),
            )
        }
        Brush::RadialGradient {
            c0,
            r0,
            c1,
            r1,
            color_stops,
            extend,
        } => {
            if let Some(paint) = foreground_paint(color_stops) {
                return Some(paint);
            }
            let should_reverse = r1 < r0;
            // TODO: Preserve both COLR radial centers.
            let center = if should_reverse { c0 } else { c1 };
            let inner_radius = r0.min(r1);
            let outer_radius = r0.max(r1);
            let radius_scale = r0.abs().max(r1.abs());
            let (stops, spread) = stops(palette, color_stops, extend, should_reverse, |offset| {
                let position = if r0 == r1 {
                    offset
                } else {
                    (inner_radius + offset * (outer_radius - inner_radius)) / radius_scale
                };
                GradientStopOffset::linear_radial_normalized(position)
            })?;
            Gradient::radial(
                RadialGradientDesc::new(
                    [center.x, -center.y],
                    RadialGradientSize::ExplicitCircleRadius(radius_scale),
                    stops,
                )
                .with_spread(spread),
            )
        }
        Brush::SweepGradient {
            c0,
            start_angle,
            end_angle,
            color_stops,
            extend,
        } => {
            if let Some(paint) = foreground_paint(color_stops) {
                return Some(paint);
            }
            let (mut stops, spread) = stops(palette, color_stops, extend, false, |offset| {
                GradientStopOffset::conic_radians(
                    (start_angle + offset * (end_angle - start_angle)).to_radians(),
                )
            })?;
            if start_angle == end_angle && spread == SpreadMode::Pad {
                let angle = start_angle.to_radians();
                let first = GradientStop::at_position(
                    GradientStopOffset::conic_radians(angle.min(0.0)),
                    stops.first()?.color,
                );
                let last = GradientStop::at_position(
                    GradientStopOffset::conic_radians(angle.max(TAU)),
                    stops.last()?.color,
                );
                stops = iter::once(first)
                    .chain(stops)
                    .chain(iter::once(last))
                    .collect();
            }
            Gradient::conic(ConicGradientDesc::new([c0.x, -c0.y], 0.0, stops).with_spread(spread))
        }
    };
    gradient
        .ok()
        .map(|gradient| Paint::Intrinsic(gradient.into()))
}

pub(super) fn paints_nothing(brush: &Brush<'_>) -> bool {
    matches!(brush, Brush::RadialGradient { c0, r0, c1, r1, .. }
        if r0 == r1 && (c0 == c1 || *r0 <= 0.0))
}
