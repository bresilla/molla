//! molla example gallery (`molla_gallery`): headless demo scenes with verification and video.
//!
//! ```text
//! molla_gallery --list
//! molla_gallery --verify [--scene NAME] [--seconds S] [--budget WALL_S]
//! molla_gallery --scene NAME --video PATH [--seconds S] [--budget WALL_S]
//! ```

#[allow(dead_code)]
mod draw;
#[allow(dead_code)]
mod foliage_layout;
#[allow(dead_code)]
#[path = "gallery/mod.rs"]
mod gallery;
#[allow(dead_code)]
mod scene;
#[allow(dead_code, unused_imports)]
mod studio;
#[allow(dead_code)]
mod video_capture;

use gallery::{Result, SCENES, Spec};
use std::path::Path;

fn usage() -> String {
    "usage: molla_gallery --list | --verify [--scene NAME] [--seconds S] [--budget WALL_S] | \
     --scene NAME --video PATH [--seconds S] [--budget WALL_S]"
        .into()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().any(|a| a == name);
    let value = |name: &str| args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone());
    let seconds = value("--seconds").map(|s| s.parse::<f64>()).transpose()?;
    let scene = value("--scene")
        .map(|name| gallery::find(&name).ok_or(format!("unknown scene '{name}'")))
        .transpose()?;
    let length = |spec: &Spec| seconds.unwrap_or(spec.seconds);
    let budget = value("--budget")
        .map(|s| s.parse::<f64>())
        .transpose()?
        .unwrap_or(gallery::run::BUDGET);

    if flag("--list") {
        for spec in SCENES {
            println!("{}\t{}", spec.name, spec.about);
        }
        return Ok(());
    }
    if flag("--verify") {
        let specs: Vec<&Spec> = scene.map_or_else(|| SCENES.to_vec(), |s| vec![s]);
        let mut failed = Vec::new();
        for spec in specs {
            match gallery::run::verify(spec, length(spec), budget) {
                Ok(outcome) => {
                    outcome.print(spec.name);
                    if !outcome.pass() {
                        failed.push(spec.name);
                    }
                }
                Err(error) => {
                    println!("{:<18} ERROR  {error}", spec.name);
                    failed.push(spec.name);
                }
            }
        }
        if failed.is_empty() {
            println!("gallery verify: all scenes pass");
            return Ok(());
        }
        return Err(format!("gallery verify failed: {}", failed.join(", ")).into());
    }
    if let (Some(spec), Some(path)) = (scene, value("--video")) {
        let outcome = gallery::run::record(spec, Path::new(&path), length(spec), budget)?;
        outcome.print(spec.name);
        return Ok(());
    }
    Err(usage().into())
}
