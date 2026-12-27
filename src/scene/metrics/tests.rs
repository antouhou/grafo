use super::RenderLoopMetricsTracker;
use std::time::{Duration, Instant};

fn assert_approximately_equal(left: f64, right: f64, tolerance: f64) {
    assert!(
        (left - right).abs() <= tolerance,
        "expected {left} to be within {tolerance} of {right}"
    );
}

#[test]
fn metrics_tracker_returns_zero_values_before_first_successful_render() {
    let mut metrics_tracker = RenderLoopMetricsTracker::default();

    assert_eq!(metrics_tracker.successful_render_count(), 0);
    assert_eq!(metrics_tracker.average_frames_per_second(), 0.0);
    assert_eq!(
        metrics_tracker.average_render_loop_duration(),
        Duration::ZERO
    );
    assert_eq!(metrics_tracker.rolling_frames_per_second(), 0.0);
    assert_eq!(
        metrics_tracker.rolling_average_render_loop_duration(),
        Duration::ZERO
    );
}

#[test]
fn metrics_tracker_accumulates_averages() {
    let mut metrics_tracker = RenderLoopMetricsTracker::default();
    let first_render_started_at = Instant::now();
    let first_render_completed_at = first_render_started_at + Duration::from_millis(10);
    let second_render_started_at = first_render_started_at + Duration::from_millis(20);
    let second_render_completed_at = first_render_started_at + Duration::from_millis(35);

    metrics_tracker.record_successful_render(first_render_started_at, first_render_completed_at);
    metrics_tracker.record_successful_render(second_render_started_at, second_render_completed_at);

    assert_eq!(metrics_tracker.successful_render_count(), 2);
    assert_eq!(
        metrics_tracker.average_render_loop_duration(),
        Duration::from_secs_f64(0.0125)
    );
    assert_approximately_equal(
        metrics_tracker.average_frames_per_second(),
        2.0 / 0.035,
        1e-9,
    );
}

#[test]
fn metrics_tracker_keeps_only_last_second_for_rolling_metrics() {
    let mut metrics_tracker = RenderLoopMetricsTracker::default();
    let first_render_started_at = Instant::now();
    let first_render_completed_at = first_render_started_at + Duration::from_millis(10);
    let second_render_started_at = first_render_started_at + Duration::from_millis(500);
    let second_render_completed_at = second_render_started_at + Duration::from_millis(20);
    let third_render_started_at = first_render_started_at + Duration::from_millis(1_300);
    let third_render_completed_at = third_render_started_at + Duration::from_millis(30);

    metrics_tracker.record_successful_render(first_render_started_at, first_render_completed_at);
    metrics_tracker.record_successful_render(second_render_started_at, second_render_completed_at);
    metrics_tracker.record_successful_render(third_render_started_at, third_render_completed_at);

    assert_eq!(metrics_tracker.rolling_frames_per_second(), 2.0);
    assert_eq!(
        metrics_tracker.rolling_average_render_loop_duration(),
        Duration::from_millis(25)
    );
}

#[test]
fn metrics_tracker_reset_clears_all_accumulated_values() {
    let mut metrics_tracker = RenderLoopMetricsTracker::default();
    let render_started_at = Instant::now();
    let render_completed_at = render_started_at + Duration::from_millis(16);
    metrics_tracker.record_successful_render(render_started_at, render_completed_at);

    metrics_tracker.reset();

    assert_eq!(metrics_tracker.successful_render_count(), 0);
    assert_eq!(metrics_tracker.average_frames_per_second(), 0.0);
    assert_eq!(
        metrics_tracker.average_render_loop_duration(),
        Duration::ZERO
    );
    assert_eq!(metrics_tracker.rolling_frames_per_second(), 0.0);
    assert_eq!(
        metrics_tracker.rolling_average_render_loop_duration(),
        Duration::ZERO
    );
}
