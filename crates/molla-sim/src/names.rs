//! Body and joint names (MuJoCo `name`) and glob patterns over them.
//!
//! Names are optional and unique within their kind. Patterns use `*` for any
//! run of characters and `?` for one character; unnamed items never match.

use molla_core::{BodyId, Error, JointId, Result};

use crate::{Model, ModelBuilder};

/// True when `name` matches the glob `pattern` (`*` any run, `?` one character).
#[must_use]
pub fn glob_match(pattern: &str, name: &str) -> bool {
    let (p, n): (Vec<char>, Vec<char>) = (pattern.chars().collect(), name.chars().collect());
    let (mut i, mut j) = (0, 0);
    let mut star: Option<(usize, usize)> = None;
    while j < n.len() {
        if i < p.len() && (p[i] == '?' || p[i] == n[j]) {
            i += 1;
            j += 1;
        } else if i < p.len() && p[i] == '*' {
            star = Some((i, j));
            i += 1;
        } else if let Some((si, sj)) = star {
            i = si + 1;
            j = sj + 1;
            star = Some((si, sj + 1));
        } else {
            return false;
        }
    }
    p[i..].iter().all(|c| *c == '*')
}

fn check_name(kind: &str, name: &str, taken: &[(usize, String)], index: usize) -> Result<()> {
    if name.is_empty() {
        return Err(Error::Build(format!("{kind} name must not be empty")));
    }
    if taken.iter().any(|(i, n)| n == name && *i != index) {
        return Err(Error::Build(format!("duplicate {kind} name '{name}'")));
    }
    Ok(())
}

fn compile(kind: &str, count: usize, names: Vec<(usize, String)>) -> Result<Vec<String>> {
    let mut out = vec![String::new(); count];
    for (i, n) in names {
        let Some(slot) = out.get_mut(i) else {
            return Err(Error::Build(format!(
                "{kind} name '{n}': unknown {kind} {i}"
            )));
        };
        *slot = n;
    }
    Ok(out)
}

pub(crate) fn compile_names(
    model: &Model,
    bodies: Vec<(usize, String)>,
    joints: Vec<(usize, String)>,
) -> Result<(Vec<String>, Vec<String>)> {
    Ok((
        compile("body", model.body_count, bodies)?,
        compile("joint", model.joint_count, joints)?,
    ))
}

impl ModelBuilder {
    /// Name `body`; body names are unique.
    pub fn set_body_name(&mut self, body: BodyId, name: &str) -> Result<()> {
        if body == BodyId::NONE || body.index() >= self.body_count() {
            return Err(Error::Build(format!(
                "set_body_name: unknown body {}",
                body.0
            )));
        }
        check_name("body", name, &self.layer.body_names, body.index())?;
        self.layer.body_names.retain(|(i, _)| *i != body.index());
        self.layer.body_names.push((body.index(), name.to_owned()));
        Ok(())
    }

    /// Name `joint`; joint names are unique.
    pub fn set_joint_name(&mut self, joint: JointId, name: &str) -> Result<()> {
        check_name("joint", name, &self.layer.joint_names, joint.index())?;
        self.layer.joint_names.retain(|(i, _)| *i != joint.index());
        self.layer
            .joint_names
            .push((joint.index(), name.to_owned()));
        Ok(())
    }
}

impl Model {
    /// Name of `body`; empty when unnamed or unknown.
    #[must_use]
    pub fn body_name(&self, body: BodyId) -> &str {
        self.layer
            .body_names
            .get(body.index())
            .map_or("", String::as_str)
    }

    /// Name of `joint`; empty when unnamed or unknown.
    #[must_use]
    pub fn joint_name(&self, joint: JointId) -> &str {
        self.layer
            .joint_names
            .get(joint.index())
            .map_or("", String::as_str)
    }

    /// Body called `name`.
    #[must_use]
    pub fn body_id(&self, name: &str) -> Option<BodyId> {
        (!name.is_empty())
            .then(|| self.layer.body_names.iter().position(|n| n == name))
            .flatten()
            .map(BodyId::from_index)
    }

    /// Joint called `name`.
    #[must_use]
    pub fn joint_id(&self, name: &str) -> Option<JointId> {
        (!name.is_empty())
            .then(|| self.layer.joint_names.iter().position(|n| n == name))
            .flatten()
            .map(JointId::from_index)
    }

    /// Named bodies matching `pattern`, in id order.
    #[must_use]
    pub fn bodies_matching(&self, pattern: &str) -> Vec<BodyId> {
        matching(&self.layer.body_names, pattern)
            .map(BodyId::from_index)
            .collect()
    }

    /// Named joints matching `pattern`, in id order.
    #[must_use]
    pub fn joints_matching(&self, pattern: &str) -> Vec<JointId> {
        matching(&self.layer.joint_names, pattern)
            .map(JointId::from_index)
            .collect()
    }
}

fn matching<'a>(names: &'a [String], pattern: &'a str) -> impl Iterator<Item = usize> + 'a {
    names
        .iter()
        .enumerate()
        .filter(move |(_, n)| !n.is_empty() && glob_match(pattern, n))
        .map(|(i, _)| i)
}
