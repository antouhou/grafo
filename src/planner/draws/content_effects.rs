use super::{DrawPlanner, DrawPlanningInput, DrawTargetState};
use crate::commands::{CaptureConfig, CaptureSource, RenderOperation};
use crate::core::geometry;
use crate::planner::commands::TraversalCommands;
use crate::planner::content_effects::ContentCapture;
use crate::planner::TextureIdAllocator;

impl DrawPlanner {
    pub(super) fn begin_content_capture<'scene>(
        &mut self,
        node_id: usize,
        input: &DrawPlanningInput<'scene, '_>,
        output: &mut TraversalCommands<'scene>,
        texture_ids: &mut TextureIdAllocator,
    ) -> Option<ContentCapture> {
        let group = input
            .content_groups
            .get(&node_id)
            .filter(|group| group.output_bounds.is_some())?;
        let source = self.current.backdrop_source;
        let backdrop_region = self.subtree_backdrop_regions.get(&node_id).copied();
        let backdrop_source = match backdrop_region {
            Some(region) => {
                let base = texture_ids.allocate();
                output.push(RenderOperation::Capture(CaptureConfig {
                    source,
                    source_rect: Some(region),
                    destination_bounds: region.to_i32(),
                    output: base,
                    sampling_size: region.size(),
                }));
                CaptureSource::Layered {
                    base,
                    origin: region.min.to_i32().to_array(),
                }
            }
            None => CaptureSource::Target,
        };
        let capture = ContentCapture::new(
            *group,
            input.scale_factor,
            backdrop_region,
            self.current.clip,
            texture_ids,
        )?;
        capture.append_begin(output);
        self.current = DrawTargetState::for_viewport(input.physical_size, backdrop_source);
        self.current.damaged_region = capture.draw_region().map(|region| {
            geometry::physical_bounds_to_logical_screen_rect(region, input.scale_factor)
        });
        self.current.is_content_capture = true;
        Some(capture)
    }
}
