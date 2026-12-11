use crate::core::{EffectInputSource, EffectPass};
use crate::wgpu_backend::errors::EffectResourceError;
use ahash::{HashSet, HashSetExt};
use naga::front::wgsl;

fn is_wgsl_identifier(name: &str) -> bool {
    let declaration = format!("const {name}: u32 = 0u;");
    let Ok(module) = wgsl::parse_str(&declaration) else {
        return false;
    };
    module.constants.len() == 1
        && module
            .constants
            .iter()
            .next()
            .is_some_and(|(_, constant)| constant.name.as_deref() == Some(name))
}

pub(super) fn validate_and_plan_releases(
    passes: &[EffectPass<'_>],
) -> Result<Vec<Vec<usize>>, EffectResourceError> {
    if passes.is_empty() {
        return Err(EffectResourceError::InvalidParams(
            "At least one effect pass is required".into(),
        ));
    }
    let mut last_consumers = vec![None; passes.len()];
    for (pass_index, pass) in passes.iter().enumerate() {
        let mut names = HashSet::with_capacity(pass.inputs.len());
        for (input_index, input) in pass.inputs.iter().enumerate() {
            if ["s_input", "vs_triangle", "TriangleOutput", "effect_main"].contains(&input.name) {
                return Err(EffectResourceError::ReservedInputName {
                    pass_index,
                    input_index,
                    name: input.name.into(),
                });
            }
            if !is_wgsl_identifier(input.name) {
                return Err(EffectResourceError::InvalidInputName {
                    pass_index,
                    input_index,
                    name: input.name.into(),
                });
            }
            if !names.insert(input.name) {
                return Err(EffectResourceError::DuplicateInputName {
                    pass_index,
                    input_index,
                    name: input.name.into(),
                });
            }
            if let EffectInputSource::PassOutput(referenced_pass) = input.source {
                if referenced_pass >= pass_index {
                    return Err(EffectResourceError::InvalidPassReference {
                        pass_index,
                        input_index,
                        referenced_pass,
                    });
                }
                last_consumers[referenced_pass] = Some(pass_index);
            }
        }
    }
    let mut releases = vec![Vec::new(); passes.len()];
    for (producer, last_consumer) in last_consumers
        .into_iter()
        .enumerate()
        .take(passes.len() - 1)
    {
        releases[last_consumer.unwrap_or(producer)].push(producer);
    }
    Ok(releases)
}
