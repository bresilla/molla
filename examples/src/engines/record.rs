//! Every grain of a stretch of the strip with what it went through, written to the file that
//! `STRETCH` names.
use super::strip::Strip;
use crate::harness::prelude::*;
use std::io::Write;

/// Appends the grains of the stretch `x` at `time`, with the last edge of the tool at `edge`. The
/// file begins with one line of text; each picture has time, edge and the ends of the stretch as
/// f32 and the number of grains as u32, then for each grain eleven words of 4 bytes. The grains reach
/// 0.1 m beyond both ends, so that a density can be counted up to them.
/// `end` is put behind the name of the file.
pub fn record(soil: &Strip, time: f64, edge: f64, x: [f64; 2], end: &str) -> Result<()> {
    let Some(mut path) = std::env::var_os("STRETCH").filter(|p| p.len() > 1) else {
        return Ok(());
    };
    path.push(end);
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    let m = soil.world().materials()[0];
    if file.metadata()?.len() == 0 {
        let cell = soil.world().config().cell_size;
        writeln!(
            file,
            "id u32, start x y z f32 (NaN: not followed), now x y z f32, ln of the volume opened and not closed f32, plastic f32, share of the cohesion left f32, variation u32; cell {cell} m, spacing {} m, cohesion {} Pa, tension {} Pa, tear_strain {:?}, tear_pressure {:?} Pa",
            soil.world().config().particle_spacing(),
            m.cohesion,
            m.tensile_strength,
            m.tear_strain,
            m.tear_pressure
        )?;
    }
    let grains = soil.stretch([x[0] - 0.1, x[1] + 0.1])?;
    let mut out = Vec::with_capacity(44 * grains.len() + 20);
    for v in [time, edge, x[0], x[1]] {
        out.extend((v as f32).to_le_bytes());
    }
    out.extend((grains.len() as u32).to_le_bytes());
    for g in &grains {
        let start = soil.home(g.id);
        let start = start.map_or([f32::NAN; 3], |p| p.as_vec3().to_array());
        let state = [g.volume_gain, g.plastic, m.cohesion_left(g.plastic)];
        out.extend(g.id.to_le_bytes());
        for v in start.into_iter().chain(g.position.to_array()).chain(state) {
            out.extend(v.to_le_bytes());
        }
        out.extend(u32::from(g.variation).to_le_bytes());
    }
    Ok(file.write_all(&out)?)
}
