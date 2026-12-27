use super::render_target::RENDER_FORMATS;
use crate::render_backend::{Msaa, UnsupportedMsaa};
use smallvec::SmallVec;
use wgpu::{Adapter, Device, DownlevelFlags, Features, TextureFormat, TextureFormatFeatureFlags};

const MODES: [Msaa; 5] = [Msaa::Disabled, Msaa::X2, Msaa::X4, Msaa::X8, Msaa::X16];

pub(super) struct MsaaCapabilities {
    formats: [(TextureFormat, TextureFormatFeatureFlags); RENDER_FORMATS.len()],
    supported: SmallVec<[Msaa; MODES.len()]>,
}

impl MsaaCapabilities {
    pub(super) fn new(adapter: &Adapter, device: &Device) -> Self {
        let features = device.features();
        let has_webgpu_formats = adapter
            .get_downlevel_capabilities()
            .flags
            .contains(DownlevelFlags::WEBGPU_TEXTURE_FORMAT_SUPPORT);
        Self::from_format_flags(|format| {
            if features.contains(Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
                || !has_webgpu_formats
            {
                adapter.get_texture_format_features(format).flags
            } else {
                format.guaranteed_format_features(features).flags
            }
        })
    }

    pub(super) fn from_format_flags(
        flags: impl Fn(TextureFormat) -> TextureFormatFeatureFlags,
    ) -> Self {
        let depth = flags(TextureFormat::Depth24PlusStencil8);
        let formats = RENDER_FORMATS.map(|format| {
            let color = flags(format);
            let supported = if color.contains(TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE) {
                color & depth
            } else {
                TextureFormatFeatureFlags::empty()
            };
            (format, supported)
        });
        let supported = MODES
            .into_iter()
            .filter(|mode| {
                formats
                    .iter()
                    .any(|(_, flags)| flags.sample_count_supported(mode.sample_count()))
            })
            .collect();
        Self { formats, supported }
    }

    pub(super) fn supported_modes(&self) -> &[Msaa] {
        &self.supported
    }

    pub(super) fn validate(&self, requested: Msaa) -> Result<(), UnsupportedMsaa> {
        if self.supported.contains(&requested) {
            Ok(())
        } else {
            Err(UnsupportedMsaa(requested))
        }
    }

    pub(super) fn effective_mode(&self, format: TextureFormat, requested: Msaa) -> Msaa {
        let Some((_, flags)) = self
            .formats
            .iter()
            .find(|(candidate, _)| *candidate == format)
        else {
            return Msaa::Disabled;
        };
        self.supported
            .iter()
            .copied()
            .rev()
            .find(|mode| *mode <= requested && flags.sample_count_supported(mode.sample_count()))
            .unwrap_or(Msaa::Disabled)
    }
}
