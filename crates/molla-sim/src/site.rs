//! Sites: named frames rigidly attached to a body (MuJoCo `site`).
//!
//! Sites carry no mass and never collide. Tendons route through them,
//! actuators use them as transmission frames and sensors read them.

use molla_core::{BodyId, Error, Result, SiteId};
use molla_math::Transform;

use crate::{Model, ModelBuilder, State};

/// A named frame on a body; [`BodyId::NONE`] attaches it to the world.
#[derive(Clone, Debug, PartialEq)]
pub struct Site {
    /// Unique site name.
    pub name: String,
    /// Body the site moves with.
    pub body: BodyId,
    /// Site frame in the body frame.
    pub local: Transform,
}

impl ModelBuilder {
    /// Attach a named site to `body` at `local` (body frame).
    pub fn add_site(&mut self, name: &str, body: BodyId, local: Transform) -> Result<SiteId> {
        if body != BodyId::NONE && body.index() >= self.body_count() {
            return Err(Error::Build(format!("add_site: unknown body {}", body.0)));
        }
        if !local.position.is_finite() || !local.rotation.is_finite() {
            return Err(Error::Build(format!(
                "add_site: pose of '{name}' is not finite"
            )));
        }
        if self.layer.sites.iter().any(|s| s.name == name) {
            return Err(Error::Build(format!("add_site: duplicate site '{name}'")));
        }
        self.layer.sites.push(Site {
            name: name.to_owned(),
            body,
            local: Transform::new(local.position, local.rotation.normalize()),
        });
        Ok(SiteId::from_index(self.layer.sites.len() - 1))
    }
}

impl Model {
    /// Sites in id order.
    #[must_use]
    pub fn sites(&self) -> &[Site] {
        &self.layer.sites
    }

    /// Site by id.
    pub fn site(&self, site: SiteId) -> Result<&Site> {
        self.layer
            .sites
            .get(site.index())
            .ok_or_else(|| Error::Solver(format!("unknown site {}", site.0)))
    }

    /// Id of the site called `name`.
    #[must_use]
    pub fn site_id(&self, name: &str) -> Option<SiteId> {
        self.layer
            .sites
            .iter()
            .position(|s| s.name == name)
            .map(SiteId::from_index)
    }

    /// World pose of `site` in `state`.
    pub fn site_world_pose(&self, site: SiteId, state: &State) -> Result<Transform> {
        let s = self.site(site)?;
        if s.body == BodyId::NONE {
            return Ok(s.local);
        }
        let poses = state.body_q.host()?;
        let body = poses
            .get(s.body.index())
            .ok_or_else(|| Error::Solver("site_world_pose: state has too few bodies".into()))?;
        Ok(body.compose(&s.local))
    }
}
