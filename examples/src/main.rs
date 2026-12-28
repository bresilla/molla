//! molla examples: one runner for every scene and app under `src/<topic>/`.
//!
//! ```text
//! molla-examples list [--topic T] [--names]
//! molla-examples verify [NAME...] [--topic T] [--seconds S] [--budget S]
//! molla-examples record NAME --video PATH [--at S] [--seconds S] [--budget S] [--zoom-out K]
//! molla-examples still NAME --image PATH [--at S] [--budget S] [--zoom-out K]
//! molla-examples run NAME [ARGS...]
//! ```
//!
//! `verify` and `record` exit with an error when a run halts or fails a check.

mod actuators;
mod catalog;
mod cloth;
mod contact;
mod control;
mod drones;
mod engines;
mod fluids;
mod gradients;
mod harness;
mod joints;
mod render;
mod robots;
mod rods;
mod sand;
mod sensors;
mod soft;
mod space;
mod trees;
mod vehicles;

use catalog::Entry;
use harness::{Result, Spec};
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "usage: molla-examples list [--topic T] [--names]\n       \
     molla-examples verify [NAME...] [--topic T] [--seconds S] [--budget S]\n       \
     molla-examples record NAME --video PATH [--at S] [--seconds S] [--budget S] [--zoom-out K]\n       \
     molla-examples still NAME --image PATH [--at S] [--budget S] [--zoom-out K]\n       \
     molla-examples run NAME [ARGS...]\n\n\
     VIEWS=low,13,under takes the pictures of tractor_tiller_sand in turn from these places: moments of its\n\
     camera path in s, low beside the tilled soil, under below the tractor, whole for the strip from end to end.";

/// Command-line options after the command word.
struct Options {
    names: Vec<String>,
    topic: Option<String>,
    seconds: Option<f64>,
    budget: Option<f64>,
    video: Option<String>,
    /// WAV path for the sound of a verified scene.
    sound: Option<String>,
    /// PNG path of a still.
    image: Option<String>,
    /// Scene time of a still (s).
    at: Option<f64>,
    /// Camera distance factor of a recording or still.
    zoom_out: Option<f64>,
    names_only: bool,
}

impl Options {
    fn parse(args: &[String]) -> Result<Self> {
        let mut options = Self {
            names: Vec::new(),
            topic: None,
            seconds: None,
            budget: None,
            video: None,
            sound: None,
            image: None,
            at: None,
            zoom_out: None,
            names_only: false,
        };
        let mut args = args.iter();
        while let Some(arg) = args.next() {
            let mut value = || {
                args.next()
                    .cloned()
                    .ok_or_else(|| format!("{arg} needs a value"))
            };
            match arg.as_str() {
                "--topic" => options.topic = Some(value()?),
                "--seconds" => options.seconds = Some(value()?.parse()?),
                "--budget" => options.budget = Some(value()?.parse()?),
                "--video" => options.video = Some(value()?),
                "--sound" => options.sound = Some(value()?),
                "--image" => options.image = Some(value()?),
                "--at" => options.at = Some(value()?.parse()?),
                "--zoom-out" => options.zoom_out = Some(value()?.parse()?),
                "--names" => options.names_only = true,
                flag if flag.starts_with("--") => {
                    return Err(format!("unknown option {flag}").into());
                }
                name => options.names.push(name.to_string()),
            }
        }
        if let Some(topic) = &options.topic
            && !catalog::TOPICS.iter().any(|(t, _)| t == topic)
        {
            return Err(format!("unknown topic '{topic}'").into());
        }
        Ok(options)
    }

    /// The named examples, or every example of the topic (all topics when none is given).
    fn selected(&self) -> Result<Vec<&'static Entry>> {
        if !self.names.is_empty() {
            return self
                .names
                .iter()
                .map(|name| lookup(name).map(|(_, entry)| entry))
                .collect();
        }
        Ok(catalog::all()
            .filter(|(topic, _)| self.topic.as_deref().is_none_or(|t| t == *topic))
            .map(|(_, entry)| entry)
            .collect())
    }

    fn length(&self, spec: &Spec) -> f64 {
        self.seconds.unwrap_or(spec.seconds)
    }

    /// Budget of one run: `--budget`, else the scene's own.
    fn budget(&self, spec: &Spec) -> f64 {
        self.budget.unwrap_or(spec.limits.budget)
    }
}

fn lookup(name: &str) -> Result<(&'static str, &'static Entry)> {
    catalog::find(name).ok_or_else(|| format!("unknown example '{name}' (see `list`)").into())
}

fn list(options: &Options) -> Result<()> {
    for entry in options.selected()? {
        let (topic, _) = lookup(entry.name())?;
        if options.names_only {
            println!("{}", entry.name());
        } else {
            let mut notes = String::new();
            if let Some(spec) = entry.scene() {
                notes.push_str(&format!(" [{} s]", spec.seconds));
                if spec.gpu {
                    notes.push_str(" [gpu]");
                }
                if spec.limits.budget > harness::run::BUDGET {
                    notes.push_str(&format!(
                        " [long scene: budget {:.0} s]",
                        spec.limits.budget
                    ));
                }
                if spec.limits.build_budget > harness::run::BUILD_BUDGET {
                    let budget = spec.limits.build_budget;
                    notes.push_str(&format!(" [slow build: budget {budget:.0} s]"));
                }
            }
            println!(
                "{topic:<10} {:<5} {:<20} {}{notes}",
                entry.kind(),
                entry.name(),
                entry.about()
            );
        }
    }
    Ok(())
}

fn verify(options: &Options) -> Result<()> {
    let mut failed = Vec::new();
    for entry in options.selected()? {
        let passed = match (entry.scene(), entry) {
            (Some(spec), _) => {
                match harness::run::verify(spec, options.length(spec), options.budget(spec)) {
                    Ok(outcome) => {
                        outcome.print(entry.name());
                        if let Some(path) = &options.sound {
                            outcome.write_sound(Path::new(path))?;
                        }
                        outcome.pass()
                    }
                    Err(error) => {
                        println!("{:<18} ERROR  {error}", entry.name());
                        false
                    }
                }
            }
            (None, Entry::App(app)) => match app.verify {
                Some(verify) => match verify() {
                    Ok(()) => {
                        println!("{:<18} PASS", app.name);
                        true
                    }
                    Err(error) => {
                        println!("{:<18} FAIL  {error}", app.name);
                        false
                    }
                },
                None => {
                    println!("{:<18} FAIL  has no headless verification", app.name);
                    false
                }
            },
            (None, Entry::Scene(_)) => unreachable!("a scene entry is its own scene"),
        };
        if !passed {
            failed.push(entry.name());
        }
    }
    if failed.is_empty() {
        println!("examples verify: all pass");
        return Ok(());
    }
    Err(format!("examples verify failed: {}", failed.join(", ")).into())
}

fn record(options: &Options) -> Result<()> {
    let [name] = options.names.as_slice() else {
        return Err("record takes exactly one example name".into());
    };
    let video = options
        .video
        .as_deref()
        .ok_or("record needs --video PATH")?;
    let entry = lookup(name)?.1;
    if let Some(spec) = entry.scene() {
        let outcome = harness::run::record(
            spec,
            Path::new(video),
            options.length(spec),
            options.budget(spec),
            options.at.unwrap_or(0.0),
            options.zoom_out.unwrap_or(1.0),
        )?;
        outcome.print(entry.name());
        return outcome.verdict(entry.name());
    }
    let Entry::App(app) = entry else {
        unreachable!("a scene entry is its own scene")
    };
    let record = app
        .record
        .ok_or_else(|| format!("{} has no headless recording", app.name))?;
    record(Path::new(video))?;
    let log = Path::new(video).with_extension("ffmpeg.log");
    if log.exists() {
        std::fs::remove_file(log)?;
    }
    std::fs::write(
        Path::new(video).with_extension("txt"),
        format!(
            "{}\nHeadless recording of the app; `molla-examples verify {}` runs its checks.\n",
            app.about, app.name
        ),
    )?;
    Ok(())
}

/// Render one frame of a scene to a PNG, stepping it without recording.
fn still(options: &Options) -> Result<()> {
    let [name] = options.names.as_slice() else {
        return Err("still takes exactly one example name".into());
    };
    let image = options.image.as_deref().ok_or("still needs --image PATH")?;
    let spec = lookup(name)?
        .1
        .scene()
        .ok_or_else(|| format!("{name} is an app without a scene"))?;
    let framing = harness::run::still(
        spec,
        Path::new(image),
        options.at.unwrap_or(0.5 * spec.seconds),
        options.budget(spec),
        options.zoom_out.unwrap_or(1.0),
    )?;
    println!("{name}: {}", framing.line());
    Ok(())
}

fn run(args: &[String]) -> Result<()> {
    let (name, rest) = args.split_first().ok_or("run needs an example name")?;
    match lookup(name)?.1 {
        Entry::Scene(spec) => harness::play::window(spec),
        Entry::App(app) => {
            let mut argv = vec![app.name.to_string()];
            argv.extend(rest.iter().cloned());
            (app.main)(argv)
        }
    }
}

fn dispatch(args: &[String]) -> Result<()> {
    let Some((command, rest)) = args.split_first() else {
        return Err(USAGE.into());
    };
    match command.as_str() {
        "list" => list(&Options::parse(rest)?),
        "verify" => verify(&Options::parse(rest)?),
        "record" => record(&Options::parse(rest)?),
        "still" => still(&Options::parse(rest)?),
        "run" => run(rest),
        _ => Err(USAGE.into()),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = dispatch(&args);
    harness::gpu::save();
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(args: &[&str]) -> Options {
        let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
        Options::parse(&args).unwrap()
    }

    #[test]
    fn recordings_zoom_out_only_when_asked() {
        assert_eq!(options(&[]).zoom_out, None);
        assert_eq!(options(&["--zoom-out", "4"]).zoom_out, Some(4.0));
        let args = ["--zoom-out".to_string(), "far".to_string()];
        assert!(Options::parse(&args).is_err());
    }

    #[test]
    fn runs_take_the_scene_budget_unless_overridden() {
        let pour = catalog::find("sand_pour").unwrap().1.scene().unwrap();
        let long = Spec {
            limits: harness::Limits {
                budget: 4.0 * harness::run::BUDGET,
                ..harness::Limits::DEFAULT
            },
            ..*pour
        };
        assert_eq!(options(&[]).budget(pour), harness::run::BUDGET);
        assert_eq!(options(&[]).budget(&long), long.limits.budget);
        assert_eq!(options(&["--budget", "12"]).budget(&long), 12.0);
    }
}
