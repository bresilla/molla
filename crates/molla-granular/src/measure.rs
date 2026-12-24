//! Surface measurements on particle sets: height fields and heap slopes.

/// Top surface of a particle set sampled on a regular XZ grid.
#[derive(Clone, Debug, PartialEq)]
pub struct HeightField {
    pub origin: [f32; 2],
    pub cell: f32,
    pub nx: usize,
    pub nz: usize,
    /// Row-major `[z][x]` heights; `floor` where no particle lies above the cell.
    pub heights: Vec<f32>,
}

impl HeightField {
    /// Highest particle above each cell of the `nx` x `nz` grid starting at `origin`.
    pub fn from_points(
        points: &[[f32; 3]],
        origin: [f32; 2],
        cell: f32,
        nx: usize,
        nz: usize,
        floor: f32,
    ) -> Self {
        let mut heights = vec![floor; nx * nz];
        for p in points {
            let i = ((p[0] - origin[0]) / cell).floor();
            let k = ((p[2] - origin[1]) / cell).floor();
            if i < 0.0 || k < 0.0 || i as usize >= nx || k as usize >= nz {
                continue;
            }
            let h = &mut heights[k as usize * nx + i as usize];
            *h = h.max(p[1]);
        }
        Self {
            origin,
            cell,
            nx,
            nz,
            heights,
        }
    }

    pub fn at(&self, i: usize, k: usize) -> f32 {
        self.heights[k * self.nx + i]
    }
}

/// Highest particle in each radial ring around `center` (XZ plane), relative to `floor`.
pub fn radial_profile(
    points: &[[f32; 3]],
    center: [f32; 2],
    floor: f32,
    ring: f32,
    rings: usize,
) -> Vec<f32> {
    let mut top = vec![0.0f32; rings];
    for p in points {
        let dx = p[0] - center[0];
        let dz = p[2] - center[1];
        let r = (dx * dx + dz * dz).sqrt();
        let b = (r / ring) as usize;
        if b < rings {
            top[b] = top[b].max(p[1] - floor);
        }
    }
    top
}

/// Extent of a deposit spreading along +x from `start`: the far edge of the first
/// unbroken run of columns `bin` wide that each hold at least `min_count` points.
pub fn deposit_front(points: &[[f32; 3]], start: f32, bin: f32, min_count: usize) -> f32 {
    let mut counts: Vec<usize> = Vec::new();
    for p in points {
        let i = ((p[0] - start) / bin).floor();
        if i < 0.0 {
            continue;
        }
        let i = i as usize;
        if i >= counts.len() {
            counts.resize(i + 1, 0);
        }
        counts[i] += 1;
    }
    let run = counts.iter().take_while(|&&c| c >= min_count).count();
    start + run as f32 * bin
}

/// Straight-line fit of a heap flank.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeapSlope {
    /// Flank angle from the horizontal, degrees.
    pub angle_deg: f32,
    /// Radius where the heap thins below the threshold height, m.
    pub toe_radius: f32,
    /// Height of the highest ring, m.
    pub peak: f32,
    /// Coefficient of determination of the line fit.
    pub r2: f32,
    pub samples: usize,
}

/// Fit the flank of an axisymmetric heap between `from` and `to` (fractions of the toe
/// radius). The toe is the first ring past the peak lower than `threshold`.
pub fn heap_slope(
    profile: &[f32],
    ring: f32,
    threshold: f32,
    from: f32,
    to: f32,
) -> Option<HeapSlope> {
    let peak = profile.iter().copied().fold(0.0f32, f32::max);
    let toe = profile.iter().position(|&h| h < threshold)?;
    let toe_radius = toe as f32 * ring;
    let samples: Vec<(f32, f32)> = profile[..toe]
        .iter()
        .enumerate()
        .map(|(i, &h)| ((i as f32 + 0.5) * ring, h))
        .filter(|(r, _)| *r >= from * toe_radius && *r <= to * toe_radius)
        .collect();
    if samples.len() < 3 {
        return None;
    }
    let n = samples.len() as f32;
    let mr = samples.iter().map(|s| s.0).sum::<f32>() / n;
    let mh = samples.iter().map(|s| s.1).sum::<f32>() / n;
    let srr: f32 = samples.iter().map(|s| (s.0 - mr) * (s.0 - mr)).sum();
    let srh: f32 = samples.iter().map(|s| (s.0 - mr) * (s.1 - mh)).sum();
    let shh: f32 = samples.iter().map(|s| (s.1 - mh) * (s.1 - mh)).sum();
    let slope = srh / srr;
    let r2 = if shh > 0.0 {
        srh * srh / (srr * shh)
    } else {
        0.0
    };
    Some(HeapSlope {
        angle_deg: (-slope).atan().to_degrees(),
        toe_radius,
        peak,
        r2,
        samples: samples.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cone(angle_deg: f32, radius: f32, spacing: f32) -> Vec<[f32; 3]> {
        let t = angle_deg.to_radians().tan();
        let n = (radius / spacing) as i32;
        let mut pts = Vec::new();
        for i in -n..=n {
            for k in -n..=n {
                let x = i as f32 * spacing;
                let z = k as f32 * spacing;
                let r = (x * x + z * z).sqrt();
                let h = (radius - r) * t;
                let mut y = 0.0;
                while y < h {
                    pts.push([x, y, z]);
                    y += spacing;
                }
            }
        }
        pts
    }

    #[test]
    fn front_stops_at_the_first_gap() {
        let mut pts = Vec::new();
        for i in 0..100 {
            for k in 0..4 {
                pts.push([i as f32 * 0.001, 0.0, k as f32 * 0.001]);
            }
        }
        pts.push([0.2, 0.0, 0.0]);
        pts.extend((0..8).map(|k| [0.15, 0.0, k as f32 * 0.001]));
        let front = deposit_front(&pts, 0.0, 0.002, 4);
        assert!((front - 0.1).abs() < 1e-6, "{front}");
    }

    #[test]
    fn slope_of_synthetic_cone() {
        let pts = cone(32.0, 0.3, 0.004);
        let prof = radial_profile(&pts, [0.0, 0.0], 0.0, 0.01, 60);
        let s = heap_slope(&prof, 0.01, 0.01, 0.25, 0.75).unwrap();
        assert!((s.angle_deg - 32.0).abs() < 1.0, "{s:?}");
        assert!((s.toe_radius - 0.29).abs() < 0.03, "{s:?}");
        assert!(s.r2 > 0.98);
    }

    #[test]
    fn height_field_takes_top_particle() {
        let pts = [[0.05, 0.2, 0.05], [0.05, 0.4, 0.06], [0.15, 0.1, 0.05]];
        let hf = HeightField::from_points(&pts, [0.0, 0.0], 0.1, 2, 1, 0.0);
        assert_eq!(hf.at(0, 0), 0.4);
        assert_eq!(hf.at(1, 0), 0.1);
    }
}
