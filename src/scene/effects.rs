use crate::core::{EffectInputSource, EffectPass};
use crate::scene_state::effects::EffectAttachmentKind;

pub(super) struct AllowedEffectKinds {
    mask: bool,
    backdrop: bool,
    content: bool,
}

impl AllowedEffectKinds {
    pub(super) fn is_valid(&self) -> bool {
        self.mask || self.backdrop || self.content
    }

    pub(super) fn is_allowed(&self, attachment: EffectAttachmentKind) -> bool {
        match attachment {
            EffectAttachmentKind::ShapeMask => self.mask,
            EffectAttachmentKind::Backdrop => self.backdrop,
            EffectAttachmentKind::Content => self.content,
        }
    }
}

pub(super) fn analyze_effect_passes(passes: &[EffectPass<'_>]) -> LoadedEffect {
    let mut allowed = AllowedEffectKinds {
        mask: true,
        backdrop: true,
        content: true,
    };
    let mut needs_backdrop = false;
    for pass in passes {
        for input in pass.inputs {
            match input.source {
                EffectInputSource::Mask => {
                    allowed.backdrop = false;
                    allowed.content = false;
                }
                EffectInputSource::Backdrop => {
                    allowed.mask = false;
                    needs_backdrop = true;
                }
                EffectInputSource::Content => {
                    allowed.mask = false;
                    allowed.backdrop = false;
                }
                EffectInputSource::PassOutput(_) | EffectInputSource::Texture(_) => {}
            }
        }
    }
    LoadedEffect {
        allowed_effect_kinds: allowed,
        needs_backdrop,
    }
}

pub(super) struct LoadedEffect {
    pub(super) allowed_effect_kinds: AllowedEffectKinds,
    pub(super) needs_backdrop: bool,
}

impl LoadedEffect {
    pub(super) fn is_allowed(&self, attachment: EffectAttachmentKind) -> bool {
        self.allowed_effect_kinds.is_allowed(attachment)
    }
}
