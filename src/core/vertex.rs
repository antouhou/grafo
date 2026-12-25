use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct CustomVertex {
    pub position: [f32; 2],
    pub tex_coords: [f32; 2],
}

impl CustomVertex {
    pub(crate) fn unit_quad() -> [Self; 4] {
        let [(minimum_x, minimum_y), (maximum_x, maximum_y)] = [(0.0, 0.0), (1.0, 1.0)];
        [
            Self {
                position: [minimum_x, minimum_y],
                tex_coords: [0.0, 0.0],
            },
            Self {
                position: [maximum_x, minimum_y],
                tex_coords: [1.0, 0.0],
            },
            Self {
                position: [maximum_x, maximum_y],
                tex_coords: [1.0, 1.0],
            },
            Self {
                position: [minimum_x, maximum_y],
                tex_coords: [0.0, 1.0],
            },
        ]
    }
}

/// A transform stored as the four columns of a GPU `mat4x4`.
/// Translation occupies the first three entries of `col3`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct InstanceTransform {
    pub col0: [f32; 4],
    pub col1: [f32; 4],
    pub col2: [f32; 4],
    pub col3: [f32; 4],
}

impl InstanceTransform {
    pub fn identity() -> Self {
        Self {
            col0: [1.0, 0.0, 0.0, 0.0],
            col1: [0.0, 1.0, 0.0, 0.0],
            col2: [0.0, 0.0, 1.0, 0.0],
            col3: [0.0, 0.0, 0.0, 1.0],
        }
    }

    /// Translates by `tx` and `ty` pixels.
    pub fn translation(tx: f32, ty: f32) -> Self {
        Self {
            col0: [1.0, 0.0, 0.0, 0.0],
            col1: [0.0, 1.0, 0.0, 0.0],
            col2: [0.0, 0.0, 1.0, 0.0],
            col3: [tx, ty, 0.0, 1.0],
        }
    }

    /// Creates a 3D translation by `tx`, `ty`, and `tz`.
    pub fn translation3d(tx: f32, ty: f32, tz: f32) -> Self {
        Self {
            col0: [1.0, 0.0, 0.0, 0.0],
            col1: [0.0, 1.0, 0.0, 0.0],
            col2: [0.0, 0.0, 1.0, 0.0],
            col3: [tx, ty, tz, 1.0],
        }
    }

    /// Create a 2D scale transform with factors (sx, sy).
    pub fn scale(sx: f32, sy: f32) -> Self {
        Self {
            col0: [sx, 0.0, 0.0, 0.0],
            col1: [0.0, sy, 0.0, 0.0],
            col2: [0.0, 0.0, 1.0, 0.0],
            col3: [0.0, 0.0, 0.0, 1.0],
        }
    }

    /// Create a 3D scale transform with factors (sx, sy, sz).
    pub fn scale3d(sx: f32, sy: f32, sz: f32) -> Self {
        Self {
            col0: [sx, 0.0, 0.0, 0.0],
            col1: [0.0, sy, 0.0, 0.0],
            col2: [0.0, 0.0, sz, 0.0],
            col3: [0.0, 0.0, 0.0, 1.0],
        }
    }

    /// Create a rotation around the Z axis by `radians`.
    /// Positive angles rotate counter-clockwise in screen space.
    pub fn rotation_z(radians: f32) -> Self {
        let (s, c) = radians.sin_cos();
        Self {
            col0: [c, -s, 0.0, 0.0],
            col1: [s, c, 0.0, 0.0],
            col2: [0.0, 0.0, 1.0, 0.0],
            col3: [0.0, 0.0, 0.0, 1.0],
        }
    }

    /// Create a rotation around the Z axis by `degrees`.
    pub fn rotation_z_deg(degrees: f32) -> Self {
        Self::rotation_z(degrees.to_radians())
    }

    /// Create a 2D affine transform from matrix components:
    /// ```text
    ///   [ a c tx ]
    ///   [ b d ty ]
    ///   [ 0 0  1 ]
    /// ```
    pub fn affine_2d(a: f32, b: f32, c: f32, d: f32, tx: f32, ty: f32) -> Self {
        Self {
            col0: [a, b, 0.0, 0.0],
            col1: [c, d, 0.0, 0.0],
            col2: [0.0, 0.0, 1.0, 0.0],
            col3: [tx, ty, 0.0, 1.0],
        }
    }

    /// Applies `self` first, then `next`. The resulting matrix is `next * self`.
    ///
    /// ```rust
    /// use grafo::TransformInstance;
    ///
    /// let scale = TransformInstance::scale(2.0, 3.0);
    /// let translation = TransformInstance::translation(10.0, 20.0);
    /// let composed = scale.then(&translation);
    /// assert_eq!(composed.col3, [10.0, 20.0, 0.0, 1.0]);
    /// ```
    pub fn then(&self, next: &Self) -> Self {
        fn dot(column: [f32; 4], matrix: &InstanceTransform, row_index: usize) -> f32 {
            let row = [
                matrix.col0[row_index],
                matrix.col1[row_index],
                matrix.col2[row_index],
                matrix.col3[row_index],
            ];
            column[0] * row[0] + column[1] * row[1] + column[2] * row[2] + column[3] * row[3]
        }

        Self {
            col0: [
                dot(self.col0, next, 0),
                dot(self.col0, next, 1),
                dot(self.col0, next, 2),
                dot(self.col0, next, 3),
            ],
            col1: [
                dot(self.col1, next, 0),
                dot(self.col1, next, 1),
                dot(self.col1, next, 2),
                dot(self.col1, next, 3),
            ],
            col2: [
                dot(self.col2, next, 0),
                dot(self.col2, next, 1),
                dot(self.col2, next, 2),
                dot(self.col2, next, 3),
            ],
            col3: [
                dot(self.col3, next, 0),
                dot(self.col3, next, 1),
                dot(self.col3, next, 2),
                dot(self.col3, next, 3),
            ],
        }
    }

    /// Return the 4 columns as an array.
    pub fn as_cols(&self) -> [[f32; 4]; 4] {
        [self.col0, self.col1, self.col2, self.col3]
    }

    /// Build from 4 columns.
    pub fn from_cols(cols: [[f32; 4]; 4]) -> Self {
        Self {
            col0: cols[0],
            col1: cols[1],
            col2: cols[2],
            col3: cols[3],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct TextureUvTransform {
    pub scale: [f32; 2],
    pub offset: [f32; 2],
}

impl TextureUvTransform {
    pub const IDENTITY: Self = Self {
        scale: [1.0, 1.0],
        offset: [0.0, 0.0],
    };
}

impl Default for TextureUvTransform {
    fn default() -> Self {
        Self::IDENTITY
    }
}
