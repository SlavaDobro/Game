//! Road network: a graph of nodes and straight segments laid over the terrain.
//!
//! Each segment has a linear height profile between its two nodes, so the road surface is a
//! plane. Terrain vertices near the road are pulled onto that plane (cut and fill), blending back
//! to the natural ground further away. Because the terrain triangles under the road then lie
//! exactly on the road plane, the road mesh can be a few flat quads.

use bevy::{
    asset::RenderAssetUsages, mesh::PrimitiveTopology, platform::collections::HashMap,
    platform::collections::HashSet, prelude::*,
};

use crate::terrain::{CELL, DirtyChunks, GRID, Heightmap, smoothstep, to_grid, vertex_pos};
use crate::water::WaterSim;

/// Half of the full road width, sidewalks included.
pub const HALF_WIDTH: f32 = 5.0;
/// Half of the carriageway (asphalt) width.
const ASPHALT_HALF: f32 = 3.6;
/// Terrain within this distance of the road centerline is fully flattened onto the road plane.
pub const FLATTEN_INNER: f32 = HALF_WIDTH + 5.0;
/// Terrain blends back to natural ground between INNER and OUTER.
pub const FLATTEN_OUTER: f32 = FLATTEN_INNER + 12.0;
pub const MAX_GRADE: f32 = 0.10;
const MAX_EARTHWORK: f32 = 14.0;
const SNAP_NODE: f32 = 9.0;
const SNAP_SEGMENT: f32 = 7.0;
const MIN_SEGMENT: f32 = 6.0;
const MIN_ROAD: f32 = 12.0;
const MIN_ANGLE_DEG: f32 = 25.0;
pub const COST_PER_METER: i64 = 15;
/// Sidewalks stop this far from a junction center; the junction plate fills the rest.
const JUNCTION_TRIM: f32 = 7.5;
const JUNCTION_RADIUS: f32 = 9.0;

const SIDEWALK_Y: f32 = 0.24;
const ASPHALT_Y: f32 = 0.10;
const MARK_Y: f32 = 0.115;

pub struct RoadsPlugin;

impl Plugin for RoadsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<RoadNetwork>()
            .add_message::<TerrainEdited>()
            .add_systems(Startup, setup_road_assets)
            .add_systems(PostUpdate, sync_road_meshes);
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct NodeId(u32);

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct SegId(u32);

pub struct RoadNode {
    pub pos: Vec2,
    pub height: f32,
    pub segments: Vec<SegId>,
}

pub struct RoadSegment {
    pub a: NodeId,
    pub b: NodeId,
}

/// Sent whenever roads reshape the ground in a rectangle (world XZ).
#[derive(Message, Clone, Copy)]
pub struct TerrainEdited {
    pub min: Vec2,
    pub max: Vec2,
}

#[derive(Resource, Default)]
pub struct RoadNetwork {
    pub nodes: HashMap<NodeId, RoadNode>,
    pub segments: HashMap<SegId, RoadSegment>,
    next_id: u32,
    /// Segments and nodes whose meshes must be (re)built or removed.
    dirty_segments: HashSet<SegId>,
    dirty_nodes: HashSet<NodeId>,
    seg_entities: HashMap<SegId, Entity>,
    node_entities: HashMap<NodeId, Entity>,
}

/// What a cursor position resolved to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SnapKind {
    Node(NodeId),
    /// A point along an existing segment, `t` in 0..1 from `a` to `b`.
    Segment(SegId, f32),
    Free,
}

#[derive(Clone, Copy, Debug)]
pub struct SnapPoint {
    pub pos: Vec2,
    pub height: f32,
    pub kind: SnapKind,
}

impl SnapPoint {
    pub fn world(&self) -> Vec3 {
        Vec3::new(self.pos.x, self.height, self.pos.y)
    }
}

/// A proposed road, checked against the rules but not yet built.
#[derive(Clone, Debug)]
pub struct RoadPlan {
    pub points: Vec<SnapPoint>,
    pub length: f32,
    pub cost: i64,
    pub error: Option<String>,
}

impl RoadPlan {
    pub fn is_valid(&self) -> bool {
        self.error.is_none()
    }
}

impl RoadNetwork {
    fn alloc(&mut self) -> u32 {
        self.next_id += 1;
        self.next_id
    }

    pub fn node_world(&self, id: NodeId) -> Vec3 {
        let n = &self.nodes[&id];
        Vec3::new(n.pos.x, n.height, n.pos.y)
    }

    pub fn segment_ends(&self, id: SegId) -> (Vec3, Vec3) {
        let s = &self.segments[&id];
        (self.node_world(s.a), self.node_world(s.b))
    }

    pub fn total_length(&self) -> f32 {
        self.segments
            .keys()
            .map(|&id| {
                let (a, b) = self.segment_ends(id);
                a.xz().distance(b.xz())
            })
            .sum()
    }

    /// Resolves a ground position to an existing node, a point on a segment, or a free point.
    pub fn snap(&self, p: Vec2, hm: &Heightmap) -> SnapPoint {
        let mut best_node: Option<(f32, NodeId)> = None;
        for (&id, n) in &self.nodes {
            let d = n.pos.distance(p);
            if d < SNAP_NODE && best_node.is_none_or(|(bd, _)| d < bd) {
                best_node = Some((d, id));
            }
        }
        if let Some((_, id)) = best_node {
            let n = &self.nodes[&id];
            return SnapPoint { pos: n.pos, height: n.height, kind: SnapKind::Node(id) };
        }

        let mut best_seg: Option<(f32, SegId, f32)> = None;
        for &id in self.segments.keys() {
            let (a, b) = self.segment_ends(id);
            let (t, d) = closest_on_segment(p, a.xz(), b.xz());
            if d < SNAP_SEGMENT && best_seg.is_none_or(|(bd, _, _)| d < bd) {
                best_seg = Some((d, id, t));
            }
        }
        if let Some((_, id, t)) = best_seg {
            let (a, b) = self.segment_ends(id);
            let w = a.lerp(b, t);
            return SnapPoint { pos: w.xz(), height: w.y, kind: SnapKind::Segment(id, t) };
        }

        SnapPoint { pos: p, height: hm.height_at(p), kind: SnapKind::Free }
    }

    /// Plans a straight road from `start` to `end`, splitting it where it crosses other roads.
    pub fn plan(
        &self,
        start: SnapPoint,
        end_raw: SnapPoint,
        hm: &Heightmap,
        water: &WaterSim,
        money: i64,
    ) -> RoadPlan {
        let mut end = end_raw;
        let fail = |points: Vec<SnapPoint>, msg: &str| RoadPlan {
            length: points.windows(2).map(|w| w[0].pos.distance(w[1].pos)).sum(),
            cost: 0,
            points,
            error: Some(msg.to_string()),
        };

        let total = start.pos.distance(end.pos);
        if total < MIN_ROAD {
            return fail(vec![start, end], "Слишком короткая дорога");
        }
        if !Heightmap::in_bounds(start.pos, 12.0) || !Heightmap::in_bounds(end.pos, 12.0) {
            return fail(vec![start, end], "Слишком близко к краю карты");
        }

        // Segments touched by the endpoints themselves are not "crossings".
        let mut skip: HashSet<SegId> = HashSet::default();
        for p in [&start, &end] {
            match p.kind {
                SnapKind::Node(n) => skip.extend(self.nodes[&n].segments.iter().copied()),
                SnapKind::Segment(s, _) => {
                    skip.insert(s);
                }
                SnapKind::Free => {}
            }
        }

        // Find crossings with existing roads.
        let mut crossings: Vec<(f32, SnapPoint)> = Vec::new();
        for (&sid, seg) in &self.segments {
            if skip.contains(&sid) {
                continue;
            }
            let (a, b) = self.segment_ends(sid);
            let Some((t, u)) = intersect(start.pos, end.pos, a.xz(), b.xz()) else {
                continue;
            };
            let seg_len = a.xz().distance(b.xz());
            let point = if u * seg_len < SNAP_NODE {
                let n = &self.nodes[&seg.a];
                SnapPoint { pos: n.pos, height: n.height, kind: SnapKind::Node(seg.a) }
            } else if (1.0 - u) * seg_len < SNAP_NODE {
                let n = &self.nodes[&seg.b];
                SnapPoint { pos: n.pos, height: n.height, kind: SnapKind::Node(seg.b) }
            } else {
                let w = a.lerp(b, u);
                SnapPoint { pos: w.xz(), height: w.y, kind: SnapKind::Segment(sid, u) }
            };
            crossings.push((t, point));
        }
        crossings.sort_by(|x, y| x.0.total_cmp(&y.0));

        let mut points = vec![start];
        for (_, c) in crossings {
            let last = points.last().unwrap();
            if let (SnapKind::Node(x), SnapKind::Node(y)) = (last.kind, c.kind)
                && x == y
            {
                continue;
            }
            points.push(c);
        }

        // A free end point may rise or sink to keep the grade legal (becoming a cut or embankment).
        if end.kind == SnapKind::Free {
            let prev = points.last().unwrap();
            let len = prev.pos.distance(end.pos);
            let max_dh = len * MAX_GRADE * 0.98;
            end.height = end.height.clamp(prev.height - max_dh, prev.height + max_dh);
        }
        points.push(end);
        // Same for a free start point when it is the first piece.
        if start.kind == SnapKind::Free && points.len() >= 2 {
            let next = points[1];
            let len = next.pos.distance(start.pos);
            let max_dh = len * MAX_GRADE * 0.98;
            if next.kind != SnapKind::Free {
                points[0].height = points[0].height.clamp(next.height - max_dh, next.height + max_dh);
            }
        }

        let length: f32 = points.windows(2).map(|w| w[0].pos.distance(w[1].pos)).sum();
        let cost = (length.round() as i64) * COST_PER_METER;
        let mut plan = RoadPlan { points, length, cost, error: None };
        plan.error = self.validate(&plan, hm, water, money);
        plan
    }

    fn validate(&self, plan: &RoadPlan, hm: &Heightmap, water: &WaterSim, money: i64) -> Option<String> {
        let pts = &plan.points;
        for w in pts.windows(2) {
            let (p, q) = (w[0], w[1]);
            let len = p.pos.distance(q.pos);
            if len < MIN_SEGMENT {
                return Some("Слишком близко к перекрёстку".into());
            }
            if let (SnapKind::Node(x), SnapKind::Node(y)) = (p.kind, q.kind)
                && self.nodes[&x].segments.iter().any(|s| {
                    let seg = &self.segments[s];
                    (seg.a == x && seg.b == y) || (seg.a == y && seg.b == x)
                })
            {
                return Some("Здесь дорога уже есть".into());
            }
            let grade = (q.height - p.height).abs() / len;
            if grade > MAX_GRADE + 0.001 {
                return Some(format!(
                    "Слишком круто: уклон {:.0}% (не больше {:.0}%)",
                    grade * 100.0,
                    MAX_GRADE * 100.0
                ));
            }
            // Walk along the piece and inspect the ground.
            let steps = (len / 2.0).ceil() as usize;
            let mut worst = 0.0f32;
            for k in 0..=steps {
                let t = k as f32 / steps as f32;
                let xz = p.pos.lerp(q.pos, t);
                let road_h = p.height + (q.height - p.height) * t;
                if water.is_wet(xz) {
                    return Some("Нельзя строить по воде (мосты появятся позже)".into());
                }
                worst = worst.max((road_h - hm.height_at(xz)).abs());
            }
            if worst > MAX_EARTHWORK {
                return Some(format!(
                    "Слишком большой перепад рельефа: {:.0} м (не больше {:.0} м). Поставьте промежуточную точку",
                    worst, MAX_EARTHWORK
                ));
            }
            // Angles against roads already meeting at either end of the piece.
            for (at, other) in [(p, q), (q, p)] {
                let dir = (other.pos - at.pos).normalize();
                if let Some(min) = self.min_angle_at(at, dir)
                    && min < MIN_ANGLE_DEG
                {
                    return Some(format!(
                        "Слишком острый угол между дорогами ({min:.0}°, нужно от {MIN_ANGLE_DEG:.0}°)"
                    ));
                }
            }
            // Keep parallel roads from overlapping.
            if let Some(msg) = self.check_clearance(p, q) {
                return Some(msg);
            }
        }
        if money < plan.cost {
            return Some(format!("Не хватает денег: нужно {}", crate::ui::fmt_money(plan.cost)));
        }
        None
    }

    /// Smallest angle (degrees) between direction `dir` leaving `at` and roads already there.
    fn min_angle_at(&self, at: SnapPoint, dir: Vec2) -> Option<f32> {
        let mut dirs: Vec<Vec2> = Vec::new();
        match at.kind {
            SnapKind::Node(n) => {
                for s in &self.nodes[&n].segments {
                    let seg = &self.segments[s];
                    let other = if seg.a == n { seg.b } else { seg.a };
                    dirs.push((self.nodes[&other].pos - at.pos).normalize());
                }
            }
            SnapKind::Segment(s, _) => {
                let (a, b) = self.segment_ends(s);
                let d = (b.xz() - a.xz()).normalize();
                dirs.push(d);
                dirs.push(-d);
            }
            SnapKind::Free => return None,
        }
        dirs.iter()
            .map(|d| d.dot(dir).clamp(-1.0, 1.0).acos().to_degrees())
            .min_by(|a, b| a.total_cmp(b))
    }

    fn check_clearance(&self, p: SnapPoint, q: SnapPoint) -> Option<String> {
        let len = p.pos.distance(q.pos);
        let steps = (len / 3.0).ceil() as usize;
        let near_end = HALF_WIDTH * 2.0 + 6.0;
        for k in 0..=steps {
            let t = k as f32 / steps as f32;
            let along = t * len;
            if along < near_end || len - along < near_end {
                continue;
            }
            let x = p.pos.lerp(q.pos, t);
            for &sid in self.segments.keys() {
                let (a, b) = self.segment_ends(sid);
                let (_, d) = closest_on_segment(x, a.xz(), b.xz());
                if d < HALF_WIDTH * 2.0 - 0.5 {
                    // A proper crossing is fine: that is handled as a junction.
                    if intersect(p.pos, q.pos, a.xz(), b.xz()).is_some() {
                        continue;
                    }
                    return Some("Слишком близко к другой дороге".into());
                }
            }
        }
        None
    }

    fn add_node(&mut self, pos: Vec2, height: f32) -> NodeId {
        let id = NodeId(self.alloc());
        self.nodes.insert(id, RoadNode { pos, height, segments: Vec::new() });
        self.dirty_nodes.insert(id);
        id
    }

    fn add_segment(&mut self, a: NodeId, b: NodeId) -> SegId {
        let id = SegId(self.alloc());
        self.segments.insert(id, RoadSegment { a, b });
        for n in [a, b] {
            self.nodes.get_mut(&n).unwrap().segments.push(id);
            self.mark_node_dirty(n);
        }
        self.dirty_segments.insert(id);
        id
    }

    /// Marks a node and every segment attached to it for a mesh rebuild
    /// (segment ends are trimmed differently depending on what they connect to).
    fn mark_node_dirty(&mut self, n: NodeId) {
        self.dirty_nodes.insert(n);
        if let Some(node) = self.nodes.get(&n) {
            self.dirty_segments.extend(node.segments.iter().copied());
        }
    }

    pub fn remove_segment(&mut self, id: SegId) -> Option<(Vec3, Vec3)> {
        let ends = self.segment_ends(id);
        let seg = self.segments.remove(&id)?;
        self.dirty_segments.insert(id);
        for n in [seg.a, seg.b] {
            let node = self.nodes.get_mut(&n).unwrap();
            node.segments.retain(|&s| s != id);
            if node.segments.is_empty() {
                self.nodes.remove(&n);
                self.dirty_nodes.insert(n);
            } else {
                self.mark_node_dirty(n);
            }
        }
        Some(ends)
    }

    fn split_segment(&mut self, id: SegId, pos: Vec2, height: f32) -> NodeId {
        let seg = &self.segments[&id];
        let (a, b) = (seg.a, seg.b);
        self.remove_segment_keep_nodes(id);
        let mid = self.add_node(pos, height);
        self.add_segment(a, mid);
        self.add_segment(mid, b);
        mid
    }

    fn remove_segment_keep_nodes(&mut self, id: SegId) {
        let seg = self.segments.remove(&id).unwrap();
        self.dirty_segments.insert(id);
        for n in [seg.a, seg.b] {
            self.nodes.get_mut(&n).unwrap().segments.retain(|&s| s != id);
            self.mark_node_dirty(n);
        }
    }

    /// Builds a validated plan. Returns the id of the last node (to continue drawing from).
    pub fn build(&mut self, plan: &RoadPlan) -> NodeId {
        let mut ids = Vec::with_capacity(plan.points.len());
        for p in &plan.points {
            let id = match p.kind {
                SnapKind::Node(n) => n,
                SnapKind::Segment(s, _) => self.split_segment(s, p.pos, p.height),
                SnapKind::Free => self.add_node(p.pos, p.height),
            };
            ids.push(id);
        }
        for w in ids.windows(2) {
            self.add_segment(w[0], w[1]);
        }
        *ids.last().unwrap()
    }

    pub fn segment_near(&self, p: Vec2, max_dist: f32) -> Option<SegId> {
        self.segments
            .keys()
            .filter_map(|&id| {
                let (a, b) = self.segment_ends(id);
                let (_, d) = closest_on_segment(p, a.xz(), b.xz());
                (d < max_dist).then_some((d, id))
            })
            .min_by(|x, y| x.0.total_cmp(&y.0))
            .map(|(_, id)| id)
    }
}

/// Re-shapes the terrain inside `[min, max]` from the natural ground plus all roads.
pub fn reshape_terrain(net: &RoadNetwork, hm: &mut Heightmap, dirty: &mut DirtyChunks, min: Vec2, max: Vec2) {
    let min = min - Vec2::splat(FLATTEN_OUTER + CELL);
    let max = max + Vec2::splat(FLATTEN_OUTER + CELL);
    let g0 = to_grid(min).floor().max(Vec2::ZERO);
    let g1 = to_grid(max).ceil().min(Vec2::splat(GRID as f32));
    let (i0, j0, i1, j1) = (g0.x as usize, g0.y as usize, g1.x as usize, g1.y as usize);

    // Only segments whose influence overlaps the region matter.
    let segs: Vec<(Vec3, Vec3)> = net
        .segments
        .keys()
        .map(|&id| net.segment_ends(id))
        .filter(|(a, b)| {
            let lo = a.xz().min(b.xz()) - Vec2::splat(FLATTEN_OUTER);
            let hi = a.xz().max(b.xz()) + Vec2::splat(FLATTEN_OUTER);
            lo.x <= max.x && hi.x >= min.x && lo.y <= max.y && hi.y >= min.y
        })
        .collect();

    // Junctions and dead ends get a level pad at the node height, so the flat junction plate
    // is never pierced by the sloped planes of the roads meeting there.
    let pads: Vec<(Vec2, f32, f32)> = net
        .nodes
        .iter()
        .filter_map(|(&id, n)| {
            let r = match node_style(net, id) {
                NodeStyle::Junction => JUNCTION_RADIUS + 1.0,
                NodeStyle::End => HALF_WIDTH + 1.0,
                NodeStyle::Straight => return None,
            };
            Some((n.pos, n.height, r))
        })
        .filter(|(p, _, r)| {
            p.x + r + 4.0 >= min.x && p.x - r - 4.0 <= max.x && p.y + r + 4.0 >= min.y && p.y - r - 4.0 <= max.y
        })
        .collect();

    for j in j0..=j1 {
        for i in i0..=i1 {
            let p = vertex_pos(i, j);
            let idx = Heightmap::idx(i, j);
            let base = hm.base[idx];
            let mut best_w = 0.0;
            let mut best_d = f32::MAX;
            let mut target = base;
            for (a, b) in &segs {
                let (t, d) = closest_on_segment(p, a.xz(), b.xz());
                if d >= FLATTEN_OUTER {
                    continue;
                }
                let w = 1.0 - smoothstep(FLATTEN_INNER, FLATTEN_OUTER, d);
                if w > best_w + 1e-4 || ((w - best_w).abs() <= 1e-4 && d < best_d) {
                    best_w = w;
                    best_d = d;
                    target = a.y + (b.y - a.y) * t;
                }
            }
            let mut h = base + (target - base) * best_w;
            for &(c, ch, r) in &pads {
                let w = 1.0 - smoothstep(r, r + 4.0, p.distance(c));
                if w > 0.0 {
                    h += (ch - h) * w;
                }
            }
            hm.height[idx] = h;
        }
    }
    dirty.mark_vertices(i0, j0, i1, j1);
}

/// Returns (t, distance) of the closest point on segment ab to p.
pub fn closest_on_segment(p: Vec2, a: Vec2, b: Vec2) -> (f32, f32) {
    let ab = b - a;
    let len2 = ab.length_squared();
    let t = if len2 > 0.0 { ((p - a).dot(ab) / len2).clamp(0.0, 1.0) } else { 0.0 };
    (t, p.distance(a + ab * t))
}

/// Intersection of segments p1p2 and q1q2 strictly inside both. Returns (t on p, u on q).
fn intersect(p1: Vec2, p2: Vec2, q1: Vec2, q2: Vec2) -> Option<(f32, f32)> {
    let r = p2 - p1;
    let s = q2 - q1;
    let denom = r.perp_dot(s);
    if denom.abs() < 1e-6 {
        return None;
    }
    let t = (q1 - p1).perp_dot(s) / denom;
    let u = (q1 - p1).perp_dot(r) / denom;
    (t > 0.001 && t < 0.999 && u >= 0.0 && u <= 1.0).then_some((t, u))
}

// ---------------------------------------------------------------------------------------------
// Meshes
// ---------------------------------------------------------------------------------------------

#[derive(Resource)]
pub struct RoadAssets {
    pub material: Handle<StandardMaterial>,
    pub preview_ok: Handle<StandardMaterial>,
    pub preview_bad: Handle<StandardMaterial>,
}

#[derive(Component)]
pub struct RoadMesh;

fn setup_road_assets(
    mut commands: Commands,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    use crate::terrain_material::texture;
    // One asphalt photo (Poly Haven, CC0) for every road surface; vertex colors scale it into
    // concrete sidewalks, curbs and worn paint (see the color constants below).
    let arm = images.add(texture("asphalt_02", "arm", 1024, false));
    let preview = |c: Color| StandardMaterial {
        base_color: c,
        alpha_mode: AlphaMode::Blend,
        unlit: true,
        ..default()
    };
    let material = materials.add(StandardMaterial {
            base_color: Color::WHITE,
            base_color_texture: Some(images.add(texture("asphalt_02", "diff", 2048, true))),
            // AO / roughness / metal maps match Bevy's channel layout.
            metallic_roughness_texture: Some(arm.clone()),
            occlusion_texture: Some(arm),
            perceptual_roughness: 1.0,
            metallic: 1.0,
            ..default()
        });
    commands.insert_resource(RoadAssets {
        material: material.clone(),
        preview_ok: materials.add(preview(Color::srgba(0.35, 0.75, 1.0, 0.55))),
        preview_bad: materials.add(preview(Color::srgba(1.0, 0.3, 0.25, 0.55))),
    });
    // A tiny road piece hidden under the map keeps the road shaders compiled from the start.
    // Otherwise the first road the player builds shows up black for a moment: its depth is
    // ready before its colour pass has finished compiling.
    let mut warm = MeshBuilder::default();
    warm.quad(
        Vec3::new(0.0, -200.0, 0.0),
        Vec3::new(1.0, -200.0, 0.0),
        Vec3::new(1.0, -200.0, 1.0),
        Vec3::new(0.0, -200.0, 1.0),
        ASPHALT,
        Vec3::Y,
    );
    commands.spawn((
        Name::new("Road shader warm-up"),
        Mesh3d(meshes.add(warm.build())),
        MeshMaterial3d(material.clone()),
        Transform::default(),
    ));
}

fn sync_road_meshes(
    mut commands: Commands,
    mut net: ResMut<RoadNetwork>,
    assets: Res<RoadAssets>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    if net.dirty_segments.is_empty() && net.dirty_nodes.is_empty() {
        return;
    }
    let segs: Vec<SegId> = net.dirty_segments.drain().collect();
    let nodes: Vec<NodeId> = net.dirty_nodes.drain().collect();

    for id in segs {
        if let Some(e) = net.seg_entities.remove(&id) {
            commands.entity(e).despawn();
        }
        if net.segments.contains_key(&id) {
            let mesh = segment_mesh(&net, id);
            let e = commands
                .spawn((
                    Name::new("Road segment"),
                    RoadMesh,
                    Mesh3d(meshes.add(mesh)),
                    MeshMaterial3d(assets.material.clone()),
                    Transform::default(),
                ))
                .id();
            net.seg_entities.insert(id, e);
        }
    }
    for id in nodes {
        if let Some(e) = net.node_entities.remove(&id) {
            commands.entity(e).despawn();
        }
        if net.nodes.contains_key(&id)
            && let Some(mesh) = node_mesh(&net, id)
        {
            let e = commands
                .spawn((
                    Name::new("Road junction"),
                    RoadMesh,
                    Mesh3d(meshes.add(mesh)),
                    MeshMaterial3d(assets.material.clone()),
                    Transform::default(),
                ))
                .id();
            net.node_entities.insert(id, e);
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum NodeStyle {
    /// Dead end: rounded cap.
    End,
    /// Two roads continuing almost straight: nothing to draw.
    Straight,
    /// A bend or a junction: an asphalt plate, sidewalks stop short of it.
    Junction,
}

fn node_style(net: &RoadNetwork, id: NodeId) -> NodeStyle {
    let node = &net.nodes[&id];
    match node.segments.len() {
        0 | 1 => NodeStyle::End,
        2 => {
            let dirs: Vec<Vec2> = node
                .segments
                .iter()
                .map(|s| {
                    let seg = &net.segments[s];
                    let other = if seg.a == id { seg.b } else { seg.a };
                    (net.nodes[&other].pos - node.pos).normalize()
                })
                .collect();
            if dirs[0].dot(dirs[1]) < -0.97 { NodeStyle::Straight } else { NodeStyle::Junction }
        }
        _ => NodeStyle::Junction,
    }
}

// Linear multipliers of the asphalt texture (its mean albedo is about 0.1): asphalt stays as it
// is, brighter values turn the same grain into concrete and painted lines.
const ASPHALT: [f32; 3] = [0.85, 0.85, 0.85];
const SIDEWALK: [f32; 3] = [3.6, 3.45, 3.25];
const CURB: [f32; 3] = [2.8, 2.75, 2.7];
const MARKING: [f32; 3] = [7.5, 7.3, 6.6];

#[derive(Default)]
struct MeshBuilder {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
    uvs: Vec<[f32; 2]>,
}

impl MeshBuilder {
    fn tri(&mut self, a: Vec3, b: Vec3, c: Vec3, color: [f32; 3], facing: Vec3) {
        let mut n = (b - a).cross(c - a);
        let (b, c) = if n.dot(facing) < 0.0 {
            n = -n;
            (c, b)
        } else {
            (b, c)
        };
        let n = n.normalize_or(Vec3::Y);
        let col = [color[0], color[1], color[2], 1.0];
        for p in [a, b, c] {
            self.positions.push(p.to_array());
            self.normals.push(n.to_array());
            self.colors.push(col);
            // World-space mapping, 7 × 7 m per repeat and turned off the world axes so the
            // photo's cracks don't line up into a visible grid along straight roads.
            let (sin, cos) = 0.47f32.sin_cos();
            self.uvs.push([(p.x * cos - p.z * sin) / 7.0, (p.x * sin + p.z * cos) / 7.0]);
        }
    }

    fn quad(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3, color: [f32; 3], facing: Vec3) {
        self.tri(a, b, c, color, facing);
        self.tri(a, c, d, color, facing);
    }

    fn disc(&mut self, center: Vec3, radius: f32, color: [f32; 3]) {
        let n = 24;
        for k in 0..n {
            let a0 = k as f32 / n as f32 * std::f32::consts::TAU;
            let a1 = (k + 1) as f32 / n as f32 * std::f32::consts::TAU;
            let p0 = center + Vec3::new(a0.cos(), 0.0, a0.sin()) * radius;
            let p1 = center + Vec3::new(a1.cos(), 0.0, a1.sin()) * radius;
            self.tri(center, p0, p1, color, Vec3::Y);
        }
    }

    fn build(self) -> Mesh {
        let mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.positions)
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals)
            .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, self.colors)
            .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, self.uvs);
        mesh
    }
}

fn segment_mesh(net: &RoadNetwork, id: SegId) -> Mesh {
    let seg = &net.segments[&id];
    let (a, b) = net.segment_ends(id);
    let style_a = node_style(net, seg.a);
    let style_b = node_style(net, seg.b);
    let trim = |s: NodeStyle| if s == NodeStyle::Junction { JUNCTION_TRIM } else { 0.0 };
    let mut m = MeshBuilder::default();
    road_strip(&mut m, a, b, trim(style_a), trim(style_b), true);
    // Zebra crossings on the approaches to junctions.
    let len = a.xz().distance(b.xz());
    if len > JUNCTION_TRIM * 2.0 + 6.0 {
        for (s, from, to) in [(style_a, a, b), (style_b, b, a)] {
            if s == NodeStyle::Junction {
                zebra(&mut m, from, to, JUNCTION_TRIM + 0.6);
            }
        }
    }
    m.build()
}

/// Road cross-section between a and b. Sidewalks are trimmed by `trim_a`/`trim_b` at each end;
/// the asphalt always runs the full length so junctions have no gaps.
fn road_strip(m: &mut MeshBuilder, a: Vec3, b: Vec3, trim_a: f32, trim_b: f32, markings: bool) {
    let len = a.xz().distance(b.xz());
    if len < 0.01 {
        return;
    }
    let dir = (b - a) / len; // includes slope
    let flat = Vec2::new(dir.x, dir.z).normalize();
    let side = Vec3::new(-flat.y, 0.0, flat.x);
    let up = Vec3::Y;
    let at = |t: f32, off: f32, y: f32| a + dir * t + side * off + up * y;

    // Asphalt.
    m.quad(
        at(0.0, -ASPHALT_HALF, ASPHALT_Y),
        at(len, -ASPHALT_HALF, ASPHALT_Y),
        at(len, ASPHALT_HALF, ASPHALT_Y),
        at(0.0, ASPHALT_HALF, ASPHALT_Y),
        ASPHALT,
        up,
    );

    // Sidewalks with curbs on both sides.
    let (t0, t1) = (trim_a, len - trim_b);
    if t1 - t0 > 0.5 {
        for s in [-1.0f32, 1.0] {
            let inner = ASPHALT_HALF * s;
            let outer = HALF_WIDTH * s;
            m.quad(
                at(t0, inner, SIDEWALK_Y),
                at(t1, inner, SIDEWALK_Y),
                at(t1, outer, SIDEWALK_Y),
                at(t0, outer, SIDEWALK_Y),
                SIDEWALK,
                up,
            );
            // Curb face towards the road.
            m.quad(
                at(t0, inner, ASPHALT_Y),
                at(t1, inner, ASPHALT_Y),
                at(t1, inner, SIDEWALK_Y),
                at(t0, inner, SIDEWALK_Y),
                CURB,
                -side * s,
            );
            // Outer skirt down into the ground, hides seams on slopes.
            m.quad(
                at(t0, outer, -1.2),
                at(t1, outer, -1.2),
                at(t1, outer, SIDEWALK_Y),
                at(t0, outer, SIDEWALK_Y),
                CURB,
                side * s,
            );
            // End caps of the sidewalk at junctions.
            for (t, face) in [(t0, -dir), (t1, dir)] {
                if (t == t0 && trim_a > 0.0) || (t == t1 && trim_b > 0.0) {
                    m.quad(
                        at(t, inner, ASPHALT_Y),
                        at(t, outer, ASPHALT_Y),
                        at(t, outer, SIDEWALK_Y),
                        at(t, inner, SIDEWALK_Y),
                        CURB,
                        face,
                    );
                }
            }
        }
    }

    // Dashed center line.
    if markings {
        let start = trim_a + 2.5;
        let end = len - trim_b - 2.5;
        let (dash, gap) = (3.0, 3.0);
        let mut t = start;
        while t + dash <= end {
            m.quad(
                at(t, -0.09, MARK_Y),
                at(t + dash, -0.09, MARK_Y),
                at(t + dash, 0.09, MARK_Y),
                at(t, 0.09, MARK_Y),
                MARKING,
                up,
            );
            t += dash + gap;
        }
    }
}

fn zebra(m: &mut MeshBuilder, from: Vec3, to: Vec3, at_dist: f32) {
    let len = from.xz().distance(to.xz());
    let dir = (to - from) / len;
    let flat = Vec2::new(dir.x, dir.z).normalize();
    let side = Vec3::new(-flat.y, 0.0, flat.x);
    let stripes = 6;
    let w = ASPHALT_HALF * 2.0 / (stripes as f32 * 2.0 - 1.0);
    for k in 0..stripes {
        let o0 = -ASPHALT_HALF + k as f32 * 2.0 * w;
        let o1 = o0 + w;
        let p = |t: f32, o: f32| from + dir * t + side * o + Vec3::Y * MARK_Y;
        m.quad(p(at_dist, o0), p(at_dist + 2.2, o0), p(at_dist + 2.2, o1), p(at_dist, o1), MARKING, Vec3::Y);
    }
}

fn node_mesh(net: &RoadNetwork, id: NodeId) -> Option<Mesh> {
    let c = net.node_world(id);
    let mut m = MeshBuilder::default();
    match node_style(net, id) {
        NodeStyle::Straight => return None,
        NodeStyle::End => {
            // Rounded dead end: sidewalk ring with an asphalt turning circle.
            m.disc(c + Vec3::Y * (SIDEWALK_Y - 0.005), HALF_WIDTH, SIDEWALK);
            m.disc(c + Vec3::Y * (SIDEWALK_Y + 0.004), ASPHALT_HALF, ASPHALT);
        }
        NodeStyle::Junction => {
            m.disc(c + Vec3::Y * (ASPHALT_Y + 0.003), JUNCTION_RADIUS, ASPHALT);
        }
    }
    Some(m.build())
}

/// Mesh for the translucent preview of a planned road.
pub fn preview_mesh(plan: &RoadPlan) -> Mesh {
    let mut m = MeshBuilder::default();
    for w in plan.points.windows(2) {
        let (a, b) = (w[0].world(), w[1].world());
        let len = a.xz().distance(b.xz());
        if len < 0.01 {
            continue;
        }
        let dir = (b - a) / len;
        let flat = Vec2::new(dir.x, dir.z).normalize();
        let side = Vec3::new(-flat.y, 0.0, flat.x);
        let y = Vec3::Y * 0.5;
        m.quad(
            a - side * HALF_WIDTH + y,
            b - side * HALF_WIDTH + y,
            b + side * HALF_WIDTH + y,
            a + side * HALF_WIDTH + y,
            [1.0, 1.0, 1.0],
            Vec3::Y,
        );
    }
    m.build()
}
