/// Identifies an offscreen texture in the backend's pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PooledTextureId(pub u64);

/// Identifies an execution-owned texture, separately from managed source textures.
/// Planned IDs index outputs in one command stream; registered IDs address existing resources.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IntermediateTextureId {
    Registered(PooledTextureId),
    Planned(usize),
}
