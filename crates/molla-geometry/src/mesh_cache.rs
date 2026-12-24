use molla_math::Vec3;
use molla_sim::TriMesh;
use molla_sim::runtime::SceneStamp;

use crate::manifold::{Polytope, mesh_active_edges};
use crate::mesh_bvh::MeshBvh;

struct CachedMesh {
    source: TriMesh,
    bvh: MeshBvh,
    active_edges: Vec<u8>,
    checked: bool,
}

struct CachedHull {
    source: Vec<Vec3>,
    polytope: Polytope,
    checked: bool,
}

/// Mesh BVHs, mesh active edges and merged hull faces kept across queries.
#[derive(Default)]
pub(crate) struct ShapeCache {
    entries: Vec<Option<CachedMesh>>,
    hulls: Vec<Option<CachedHull>>,
    builds: usize,
    /// The compiled model the entries were last checked against.
    stamp: Option<SceneStamp>,
}

impl ShapeCache {
    /// Start a query. Under the model the entries were checked against,
    /// they stand without comparing their geometry again.
    pub(crate) fn begin_query(
        &mut self,
        mesh_count: usize,
        hull_count: usize,
        stamp: Option<&SceneStamp>,
    ) {
        self.entries.resize_with(mesh_count, || None);
        self.hulls.resize_with(hull_count, || None);
        if stamp.is_some() && stamp == self.stamp.as_ref() {
            return;
        }
        self.stamp = stamp.cloned();
        for entry in self.entries.iter_mut().flatten() {
            entry.checked = false;
        }
        for entry in self.hulls.iter_mut().flatten() {
            entry.checked = false;
        }
    }

    pub(crate) fn builds(&self) -> usize {
        self.builds
    }

    /// The BVH and active edges `prepare` made current for this query.
    pub(crate) fn prepared(&self, id: usize) -> Option<(&MeshBvh, &[u8])> {
        self.entries
            .get(id)?
            .as_ref()
            .filter(|cached| cached.checked)
            .map(|cached| (&cached.bvh, cached.active_edges.as_slice()))
    }

    /// The merged faces `prepare_hull` made current for this query.
    pub(crate) fn hull(&self, id: usize) -> Option<&Polytope> {
        self.hulls
            .get(id)?
            .as_ref()
            .filter(|cached| cached.checked)
            .map(|cached| &cached.polytope)
    }

    pub(crate) fn prepare(&mut self, id: usize, mesh: &TriMesh) -> &MeshBvh {
        let entry = &mut self.entries[id];
        let unchanged = entry.as_ref().is_some_and(|cached| {
            cached.checked
                || (cached.source.vertices == mesh.vertices
                    && cached.source.indices == mesh.indices)
        });
        if !unchanged {
            *entry = Some(CachedMesh {
                source: mesh.clone(),
                bvh: MeshBvh::build(&mesh.vertices, &mesh.indices, 4),
                active_edges: mesh_active_edges(&mesh.vertices, &mesh.indices),
                checked: true,
            });
            self.builds += 1;
        }
        let cached = entry.as_mut().unwrap();
        cached.checked = true;
        &cached.bvh
    }

    pub(crate) fn prepare_hull(&mut self, id: usize, points: &[Vec3]) {
        let entry = &mut self.hulls[id];
        let unchanged = entry
            .as_ref()
            .is_some_and(|cached| cached.checked || cached.source == points);
        if !unchanged {
            *entry = Some(CachedHull {
                source: points.to_vec(),
                polytope: Polytope::new(points),
                checked: true,
            });
        }
        if let Some(cached) = entry.as_mut() {
            cached.checked = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use molla_sim::runtime::RigidScene;

    fn mesh(x: f64) -> TriMesh {
        TriMesh {
            vertices: vec![
                Vec3::new(x, 0.0, 0.0),
                Vec3::new(x + 1.0, 0.0, 0.0),
                Vec3::new(x, 0.0, 1.0),
            ],
            indices: vec![[0, 1, 2]],
        }
    }

    #[test]
    fn a_model_s_meshes_are_compared_once_and_again_when_the_model_changes() {
        let (one, other) = (RigidScene::new().unwrap(), RigidScene::new().unwrap());
        let mut cache = ShapeCache::default();
        cache.begin_query(1, 0, Some(&one.model_stamp()));
        cache.prepare(0, &mesh(0.0));
        cache.begin_query(1, 0, Some(&one.model_stamp()));
        cache.prepare(0, &mesh(5.0));
        assert_eq!(cache.builds(), 1);
        cache.begin_query(1, 0, Some(&other.model_stamp()));
        cache.prepare(0, &mesh(5.0));
        assert_eq!(cache.builds(), 2);
        cache.begin_query(1, 0, None);
        cache.prepare(0, &mesh(9.0));
        assert_eq!(cache.builds(), 3);
    }

    #[test]
    fn hull_faces_are_rebuilt_only_when_the_points_change() {
        let cube: Vec<Vec3> = (0..8)
            .map(|i| Vec3::new((i & 1) as f64, ((i >> 1) & 1) as f64, ((i >> 2) & 1) as f64))
            .collect();
        let mut cache = ShapeCache::default();
        cache.begin_query(0, 1, None);
        assert!(cache.hull(0).is_none());
        cache.prepare_hull(0, &cube);
        assert_eq!(cache.hull(0).map(Polytope::face_count), Some(6));
        cache.begin_query(0, 1, None);
        let wedge = &cube[..6];
        cache.prepare_hull(0, wedge);
        assert_eq!(cache.hull(0).map(Polytope::face_count), Some(5));
    }
}
