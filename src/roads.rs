//! Road network: a graph of nodes joined by segments.
//!
//! A segment follows a centreline of stations a few metres apart (straights, curves, detours)
//! with a height profile planned by [`road_route`]: on the ground the road is cut into hillsides
//! and carried on embankments, deep valleys and water are crossed by bridges and mountains by
//! tunnels. Grades never exceed [`road_route::MAX_GRADE`].
//!
//! Terrain vertices near ground pieces are pulled onto the road surface (cut and fill), blending
//! back to natural ground further away. Tunnels and bridges leave the ground as it is.

use bevy::{
    asset::RenderAssetUsages,
    mesh::PrimitiveTopology,
    platform::collections::{HashMap, HashSet},
    prelude::*,
};

use crate::road_route::{self, Pin, Span};
use crate::terrain::{CELL, DirtyChunks, GRID, Heightmap, smoothstep, to_grid, vertex_pos};
use crate::water::WaterSim;

/// Half of the full road width, sidewalks included.
pub const HALF_WIDTH: f32 = 5.0;
/// Half of the carriageway (asphalt) width.
pub(crate) const ASPHALT_HALF: f32 = 3.6;
/// Terrain within this distance of the road centreline is fully flattened onto the road.
pub const FLATTEN_INNER: f32 = HALF_WIDTH + 5.0;
/// Terrain blends back to natural ground between INNER and OUTER.
pub const FLATTEN_OUTER: f32 = FLATTEN_INNER + 12.0;
const SNAP_NODE: f32 = 9.0;
const SNAP_SEGMENT: f32 = 7.0;
const MIN_SEGMENT: f32 = 6.0;
const MIN_ROAD: f32 = 12.0;
const MIN_ANGLE_DEG: f32 = 30.0;
/// Sidewalks stop this far from a junction center; the junction plate fills the rest.
const JUNCTION_TRIM: f32 = 7.5;
const JUNCTION_RADIUS: f32 = 9.0;
/// Bridge piers are about this far apart.
const PIER_SPACING: f32 = 24.0;

pub(crate) const SIDEWALK_Y: f32 = 0.24;
pub(crate) const ASPHALT_Y: f32 = 0.10;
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
    /// Centreline from `a` to `b` with road surface heights, a station every few metres.
    pub path: Vec<Vec3>,
    /// What carries the road between `path[i]` and `path[i + 1]`.
    pub spans: Vec<Span>,
    /// What it cost to build (half is refunded on demolition).
    pub cost: i64,
}

impl RoadSegment {
    pub fn length(&self) -> f32 {
        poly_len(&self.path)
    }

    pub fn bounds(&self) -> (Vec2, Vec2) {
        self.path.iter().fold((Vec2::MAX, Vec2::MIN), |(lo, hi), p| (lo.min(p.xz()), hi.max(p.xz())))
    }

    /// Closest centreline point to `p`: (distance along from `a`, distance to it, the point,
    /// what carries the road there).
    pub fn closest(&self, p: Vec2) -> (f32, f32, Vec3, Span) {
        let mut best = (0.0, f32::MAX, self.path[0], Span::Ground);
        let mut s = 0.0;
        for (k, w) in self.path.windows(2).enumerate() {
            let len = w[0].xz().distance(w[1].xz());
            let (t, d) = closest_on_segment(p, w[0].xz(), w[1].xz());
            if d < best.1 {
                best = (s + t * len, d, w[0].lerp(w[1], t), self.spans[k]);
            }
            s += len;
        }
        best
    }

    /// Piece index and fraction for a distance along the centreline.
    fn locate(&self, along: f32) -> (usize, f32) {
        let mut s = 0.0;
        for (k, w) in self.path.windows(2).enumerate() {
            let len = w[0].xz().distance(w[1].xz());
            if along <= s + len || k == self.path.len() - 2 {
                return (k, ((along - s) / len.max(1e-6)).clamp(0.0, 1.0));
            }
            s += len;
        }
        (0, 0.0)
    }

    /// Direction in which the road leaves its `a` end (or `b` end).
    fn leaving_dir(&self, from_a: bool) -> Vec2 {
        let n = self.path.len();
        let (start, step): (usize, isize) = if from_a { (0, 1) } else { (n - 1, -1) };
        let origin = self.path[start].xz();
        let mut i = start as isize + step;
        while i >= 0 && (i as usize) < n {
            let q = self.path[i as usize].xz();
            if q.distance(origin) >= 3.0 || i == 0 || i as usize == n - 1 {
                return (q - origin).normalize_or(Vec2::X);
            }
            i += step;
        }
        Vec2::X
    }
}

pub fn poly_len(path: &[Vec3]) -> f32 {
    path.windows(2).map(|w| w[0].xz().distance(w[1].xz())).sum()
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
    /// A point on an existing segment, the distance along it from its `a` end.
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

/// How the horizontal line of a new road is chosen.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum RouteMode {
    /// Straight at the target (or a curve continuing the road it starts from); mountains get
    /// tunnels, valleys and water get bridges.
    #[default]
    Direct,
    /// Around obstacles, following the lie of the land.
    Detour,
}

/// A proposed road, checked against the rules but not yet built.
#[derive(Clone, Debug)]
pub struct RoadPlan {
    /// Centreline with road heights.
    pub path: Vec<Vec3>,
    /// What carries the road between consecutive stations.
    pub spans: Vec<Span>,
    /// Where the road meets the network or ends: station index and what is there.
    pub points: Vec<(usize, SnapPoint)>,
    /// Station indices of every crossing with existing roads (junctions and overpasses).
    pub crossings: Vec<usize>,
    pub length: f32,
    pub cost: i64,
    pub tunnel: f32,
    pub bridge: f32,
    pub max_grade: f32,
    /// Crossings without a junction (one road passes over the other).
    pub overpasses: usize,
    pub error: Option<String>,
}

impl RoadPlan {
    pub fn is_valid(&self) -> bool {
        self.error.is_none()
    }

    /// "1 240 м · 25 400 ¤ · уклон до 7% · тоннель 300 м".
    pub fn summary(&self) -> String {
        let mut s = format!(
            "{:.0} м · {} · уклон до {:.0}%",
            self.length,
            crate::ui::fmt_money(self.cost),
            self.max_grade * 100.0
        );
        if self.tunnel > 0.0 {
            s += &format!(" · тоннель {:.0} м", self.tunnel);
        }
        if self.bridge > 0.0 {
            s += &format!(" · мост {:.0} м", self.bridge);
        }
        if self.overpasses > 0 {
            s += &format!(" · развязок {}", self.overpasses);
        }
        s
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

    pub fn total_length(&self) -> f32 {
        self.segments.values().map(|s| s.length()).sum()
    }

    /// Direction in which segment `seg` leaves node `node`.
    pub(crate) fn leaving_dir(&self, seg: SegId, node: NodeId) -> Vec2 {
        let s = &self.segments[&seg];
        s.leaving_dir(s.a == node)
    }

    /// A road continued from a dead end starts along that road.
    pub fn start_tangent(&self, start: &SnapPoint) -> Option<Vec2> {
        match start.kind {
            SnapKind::Node(n) if self.nodes[&n].segments.len() == 1 => {
                Some(-self.leaving_dir(self.nodes[&n].segments[0], n))
            }
            _ => None,
        }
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

        let mut best_seg: Option<(f32, SegId, f32, Vec3)> = None;
        for (&id, seg) in &self.segments {
            let (lo, hi) = seg.bounds();
            if p.x < lo.x - SNAP_SEGMENT || p.x > hi.x + SNAP_SEGMENT || p.y < lo.y - SNAP_SEGMENT || p.y > hi.y + SNAP_SEGMENT {
                continue;
            }
            let (along, d, at, span) = seg.closest(p);
            // No junctions on bridges or in tunnels.
            if span == Span::Ground && d < SNAP_SEGMENT && best_seg.is_none_or(|(bd, ..)| d < bd) {
                best_seg = Some((d, id, along, at));
            }
        }
        if let Some((_, id, along, at)) = best_seg {
            return SnapPoint { pos: at.xz(), height: at.y, kind: SnapKind::Segment(id, along) };
        }

        SnapPoint { pos: p, height: hm.height_at(p), kind: SnapKind::Free }
    }

    /// The horizontal line for a road from `start` to `end`.
    pub fn alignment(
        &self,
        start: SnapPoint,
        end: SnapPoint,
        mode: RouteMode,
        hm: &Heightmap,
        water: &WaterSim,
    ) -> Result<Vec<Vec2>, String> {
        let tangent = self.start_tangent(&start);
        match mode {
            RouteMode::Direct => road_route::direct(start.pos, tangent, end.pos),
            RouteMode::Detour => road_route::detour(start.pos, tangent, end.pos, hm, water)
                .ok_or_else(|| "Объезд не найден".to_string()),
        }
    }

    /// Plans a road from `start` to `end` along the line chosen by `mode`.
    pub fn plan_route(
        &self,
        start: SnapPoint,
        end: SnapPoint,
        mode: RouteMode,
        hm: &Heightmap,
        water: &WaterSim,
        money: i64,
    ) -> RoadPlan {
        let line = self.alignment(start, end, mode, hm, water);
        self.plan(start, end, line, hm, water, money)
    }

    /// Plans a road along the horizontal line `alignment`: finds crossings with existing roads,
    /// lays out the height profile and checks the rules.
    pub fn plan(
        &self,
        start: SnapPoint,
        end: SnapPoint,
        alignment: Result<Vec<Vec2>, String>,
        hm: &Heightmap,
        water: &WaterSim,
        money: i64,
    ) -> RoadPlan {
        let fail = |xz: &[Vec2], msg: String| {
            let path: Vec<Vec3> = xz.iter().map(|p| Vec3::new(p.x, hm.height_at(*p), p.y)).collect();
            let n = path.len();
            RoadPlan {
                length: poly_len(&path),
                spans: vec![Span::Ground; n.saturating_sub(1)],
                points: vec![(0, start), (n.saturating_sub(1), end)],
                crossings: Vec::new(),
                path,
                cost: 0,
                tunnel: 0.0,
                bridge: 0.0,
                max_grade: 0.0,
                overpasses: 0,
                error: Some(msg),
            }
        };
        let mut xz = match alignment {
            Ok(v) if v.len() >= 2 => v,
            Ok(_) => return fail(&[start.pos, end.pos], "Слишком короткая дорога".into()),
            Err(e) => return fail(&[start.pos, end.pos], e),
        };
        let total = cumulative(&xz).last().copied().unwrap_or(0.0);
        if total < MIN_ROAD {
            return fail(&xz, "Слишком короткая дорога".into());
        }
        if xz.iter().any(|p| !Heightmap::in_bounds(*p, 12.0)) {
            return fail(&xz, "Слишком близко к краю карты".into());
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

        // Crossings with existing roads.
        struct Crossing {
            s: f32,
            at: Vec2,
            snap: Option<SnapPoint>,
            pin: Pin,
        }
        let cum = cumulative(&xz);
        let (lo, hi) = xz.iter().fold((Vec2::MAX, Vec2::MIN), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
        let mut crossings: Vec<Crossing> = Vec::new();
        for (&sid, seg) in &self.segments {
            if skip.contains(&sid) {
                continue;
            }
            let (slo, shi) = seg.bounds();
            if slo.x > hi.x || shi.x < lo.x || slo.y > hi.y || shi.y < lo.y {
                continue;
            }
            let seg_len = seg.length();
            let mut s_ex = 0.0;
            for (k, w) in seg.path.windows(2).enumerate() {
                let (ea, eb) = (w[0], w[1]);
                let len_k = ea.xz().distance(eb.xz());
                for j in 0..xz.len() - 1 {
                    let Some((t, u)) = intersect(xz[j], xz[j + 1], ea.xz(), eb.xz()) else {
                        continue;
                    };
                    let s_new = cum[j] + t * (cum[j + 1] - cum[j]);
                    if s_new < 0.5 || s_new > total - 0.5 {
                        continue;
                    }
                    let along = s_ex + u * len_k;
                    let at = ea.lerp(eb, u);
                    let crossing = if seg.spans[k] == Span::Ground {
                        let snap = if along < SNAP_NODE {
                            let n = &self.nodes[&seg.a];
                            SnapPoint { pos: n.pos, height: n.height, kind: SnapKind::Node(seg.a) }
                        } else if seg_len - along < SNAP_NODE {
                            let n = &self.nodes[&seg.b];
                            SnapPoint { pos: n.pos, height: n.height, kind: SnapKind::Node(seg.b) }
                        } else {
                            SnapPoint { pos: at.xz(), height: at.y, kind: SnapKind::Segment(sid, along) }
                        };
                        Crossing { s: s_new, at: at.xz(), snap: Some(snap), pin: Pin { height: snap.height, junction: true } }
                    } else {
                        Crossing { s: s_new, at: at.xz(), snap: None, pin: Pin { height: at.y, junction: false } }
                    };
                    crossings.push(crossing);
                }
                s_ex += len_k;
            }
        }
        crossings.sort_by(|a, b| a.s.total_cmp(&b.s));
        // The same node (or the shared station of two pieces) found twice.
        crossings.dedup_by(|b, a| {
            let same_node = matches!((a.snap.map(|s| s.kind), b.snap.map(|s| s.kind)),
                (Some(SnapKind::Node(x)), Some(SnapKind::Node(y))) if x == y);
            same_node || (b.s - a.s).abs() < 0.5
        });

        // Junctions at existing nodes: bend the line gently so it passes through the node.
        for c in &mut crossings {
            if let Some(SnapPoint { pos, kind: SnapKind::Node(_), .. }) = c.snap {
                let offset = pos - c.at;
                let n = xz.len();
                for i in 1..n - 1 {
                    let w = (1.0 - (cum[i] - c.s).abs() / 20.0).max(0.0);
                    let ends = (cum[i] / 10.0).min((total - cum[i]) / 10.0).min(1.0);
                    xz[i] += offset * w * ends;
                }
                c.at = pos;
            }
        }

        // Stations: the line plus a station exactly at every crossing.
        let mut stations: Vec<Vec2> = Vec::with_capacity(xz.len() + crossings.len());
        let mut pins: Vec<Option<Pin>> = Vec::with_capacity(xz.len() + crossings.len());
        let mut crossing_station: Vec<usize> = Vec::with_capacity(crossings.len());
        let mut next_crossing = 0;
        for (i, p) in xz.iter().enumerate() {
            while next_crossing < crossings.len() && crossings[next_crossing].s < cum[i] {
                crossing_station.push(stations.len());
                stations.push(crossings[next_crossing].at);
                pins.push(Some(crossings[next_crossing].pin));
                next_crossing += 1;
            }
            let is_end = i == 0 || i == xz.len() - 1;
            if !is_end && crossings.iter().any(|c| (c.s - cum[i]).abs() < 1.0) {
                continue;
            }
            stations.push(*p);
            pins.push(None);
        }

        let ends = [
            (start.kind != SnapKind::Free).then_some(start.height),
            (end.kind != SnapKind::Free).then_some(end.height),
        ];
        let profile = match road_route::profile(&stations, &pins, ends, hm, water) {
            Ok(p) => p,
            Err(e) => return fail(&stations, e),
        };
        let path: Vec<Vec3> = stations
            .iter()
            .zip(&profile.heights)
            .map(|(p, h)| Vec3::new(p.x, *h, p.y))
            .collect();
        let n = path.len();

        let mut points = vec![(0, SnapPoint { height: path[0].y, ..start })];
        let mut overpasses = 0;
        for (c, &st) in crossings.iter().zip(&crossing_station) {
            match c.snap {
                Some(snap) if profile.stations[st] == Span::Ground => {
                    points.push((st, SnapPoint { pos: path[st].xz(), height: path[st].y, ..snap }));
                }
                _ => overpasses += 1,
            }
        }
        points.push((n - 1, SnapPoint { height: path[n - 1].y, ..end }));

        // Statistics and price.
        let mut cost = 0.0;
        let (mut tunnel, mut bridge, mut max_grade) = (0.0, 0.0, 0.0f32);
        for (i, w) in path.windows(2).enumerate() {
            let len = w[0].xz().distance(w[1].xz());
            if len > 0.05 {
                max_grade = max_grade.max((w[1].y - w[0].y).abs() / len);
            }
            match profile.pieces[i] {
                Span::Ground => {
                    let mid = w[0].lerp(w[1], 0.5);
                    let depth = (mid.y - hm.height_at(mid.xz())).abs();
                    cost += len * (road_route::PRICE_ROAD + 1.2 * depth);
                }
                Span::Tunnel => {
                    tunnel += len;
                    cost += len * road_route::PRICE_TUNNEL;
                }
                Span::Bridge => {
                    bridge += len;
                    cost += len * road_route::PRICE_BRIDGE;
                }
            }
            if i > 0 && profile.pieces[i] != profile.pieces[i - 1] {
                let structure = if profile.pieces[i] == Span::Ground { profile.pieces[i - 1] } else { profile.pieces[i] };
                cost += if structure == Span::Tunnel { road_route::PRICE_PORTAL } else { road_route::PRICE_ABUTMENT };
            }
        }

        let mut plan = RoadPlan {
            length: poly_len(&path),
            path,
            spans: profile.pieces,
            points,
            crossings: crossing_station,
            cost: (cost / 10.0).round() as i64 * 10,
            tunnel,
            bridge,
            max_grade,
            overpasses,
            error: None,
        };
        plan.error = self.validate(&plan, money);
        plan
    }

    fn validate(&self, plan: &RoadPlan, money: i64) -> Option<String> {
        let cum: Vec<f32> = cumulative(&plan.path.iter().map(|p| p.xz()).collect::<Vec<_>>());
        for w in plan.points.windows(2) {
            let ((ia, a), (ib, b)) = (w[0], w[1]);
            if cum[ib] - cum[ia] < MIN_SEGMENT {
                return Some("Слишком близко к перекрёстку".into());
            }
            if let (SnapKind::Node(x), SnapKind::Node(y)) = (a.kind, b.kind)
                && self.nodes[&x].segments.iter().any(|s| {
                    let seg = &self.segments[s];
                    (seg.a == x && seg.b == y) || (seg.a == y && seg.b == x)
                })
            {
                return Some("Здесь дорога уже есть".into());
            }
        }
        // Angles against roads already meeting at the junction points.
        for &(idx, p) in &plan.points {
            for step in [-1isize, 1] {
                let Some(dir) = path_dir(&plan.path, idx, step) else {
                    continue;
                };
                if let Some(min) = self.min_angle_at(p, dir)
                    && min < MIN_ANGLE_DEG
                {
                    return Some(format!(
                        "Слишком острый угол между дорогами ({min:.0}°, нужно от {MIN_ANGLE_DEG:.0}°)"
                    ));
                }
            }
        }
        if let Some(msg) = self.check_clearance(plan, &cum) {
            return Some(msg);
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
                for &s in &self.nodes[&n].segments {
                    dirs.push(self.leaving_dir(s, n));
                }
            }
            SnapKind::Segment(s, along) => {
                let seg = &self.segments[&s];
                let a = seg.path[seg.locate((along - 2.0).max(0.0)).0].xz();
                let (k, t) = seg.locate((along + 2.0).min(seg.length()));
                let b = seg.path[k].xz().lerp(seg.path[k + 1].xz(), t);
                let d = (b - a).normalize_or(Vec2::X);
                dirs.push(d);
                dirs.push(-d);
            }
            SnapKind::Free => return None,
        }
        dirs.iter()
            .map(|d| d.dot(dir).clamp(-1.0, 1.0).acos().to_degrees())
            .min_by(|a, b| a.total_cmp(b))
    }

    /// Keeps parallel roads at the same level from overlapping.
    fn check_clearance(&self, plan: &RoadPlan, cum: &[f32]) -> Option<String> {
        let near_mark = HALF_WIDTH * 2.0 + 6.0;
        let marks: Vec<f32> = plan
            .points
            .iter()
            .map(|(i, _)| cum[*i])
            .chain(plan.crossings.iter().map(|i| cum[*i]))
            .collect();
        let limit = HALF_WIDTH * 2.0 - 0.5;
        for (i, p) in plan.path.iter().enumerate() {
            let piece = plan.spans[i.min(plan.spans.len() - 1)];
            if piece != Span::Ground || marks.iter().any(|m| (m - cum[i]).abs() < near_mark) {
                continue;
            }
            for seg in self.segments.values() {
                let (lo, hi) = seg.bounds();
                if p.x < lo.x - limit || p.x > hi.x + limit || p.z < lo.y - limit || p.z > hi.y + limit {
                    continue;
                }
                let (_, d, at, span) = seg.closest(p.xz());
                if d < limit && span == Span::Ground && (at.y - p.y).abs() < 5.0 {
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

    fn add_segment(&mut self, a: NodeId, b: NodeId, path: Vec<Vec3>, spans: Vec<Span>, cost: i64) -> SegId {
        let id = SegId(self.alloc());
        self.segments.insert(id, RoadSegment { a, b, path, spans, cost });
        for n in [a, b] {
            self.nodes.get_mut(&n).unwrap().segments.push(id);
            self.mark_node_dirty(n);
        }
        self.dirty_segments.insert(id);
        id
    }

    /// Marks a node and every segment attached to it for a mesh rebuild
    /// (segment ends are shaped differently depending on what they connect to).
    fn mark_node_dirty(&mut self, n: NodeId) {
        self.dirty_nodes.insert(n);
        if let Some(node) = self.nodes.get(&n) {
            self.dirty_segments.extend(node.segments.iter().copied());
        }
    }

    pub fn remove_segment(&mut self, id: SegId) -> Option<RoadSegment> {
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
        Some(seg)
    }

    fn remove_segment_keep_nodes(&mut self, id: SegId) -> RoadSegment {
        let seg = self.segments.remove(&id).unwrap();
        self.dirty_segments.insert(id);
        for n in [seg.a, seg.b] {
            self.nodes.get_mut(&n).unwrap().segments.retain(|&s| s != id);
            self.mark_node_dirty(n);
        }
        seg
    }

    /// Splits a segment at `along` metres from its `a` end; returns the new middle node.
    fn split_segment(&mut self, id: SegId, along: f32) -> NodeId {
        let seg = self.remove_segment_keep_nodes(id);
        let (k, t) = seg.locate(along);
        let last = seg.path.len() - 1;
        let (path1, spans1, path2, spans2);
        if t < 0.05 && k > 0 {
            path1 = seg.path[..=k].to_vec();
            spans1 = seg.spans[..k].to_vec();
            path2 = seg.path[k..].to_vec();
            spans2 = seg.spans[k..].to_vec();
        } else if t > 0.95 && k + 1 < last {
            path1 = seg.path[..=k + 1].to_vec();
            spans1 = seg.spans[..=k].to_vec();
            path2 = seg.path[k + 1..].to_vec();
            spans2 = seg.spans[k + 1..].to_vec();
        } else {
            let at = seg.path[k].lerp(seg.path[k + 1], t);
            let mut p1 = seg.path[..=k].to_vec();
            p1.push(at);
            let mut p2 = vec![at];
            p2.extend_from_slice(&seg.path[k + 1..]);
            path1 = p1;
            spans1 = seg.spans[..=k].to_vec();
            path2 = p2;
            spans2 = seg.spans[k..].to_vec();
        }
        let at = *path1.last().unwrap();
        let mid = self.add_node(at.xz(), at.y);
        let share = poly_len(&path1) / seg.length().max(1e-3);
        let cost1 = (seg.cost as f32 * share).round() as i64;
        self.add_segment(seg.a, mid, path1, spans1, cost1);
        self.add_segment(mid, seg.b, path2, spans2, seg.cost - cost1);
        mid
    }

    /// Splits whichever segment passes through `pos` (at ground level) there.
    fn split_at(&mut self, pos: Vec2, height: f32) -> NodeId {
        let best = self
            .segments
            .iter()
            .map(|(&id, seg)| {
                let (along, d, _, _) = seg.closest(pos);
                (id, along, d)
            })
            .min_by(|a, b| a.2.total_cmp(&b.2));
        match best {
            Some((id, along, d)) if d < 1.0 => self.split_segment(id, along),
            _ => self.add_node(pos, height),
        }
    }

    /// Builds a validated plan. Returns the id of the last node (to continue drawing from).
    pub fn build(&mut self, plan: &RoadPlan) -> NodeId {
        let mut ids = Vec::with_capacity(plan.points.len());
        for &(idx, p) in &plan.points {
            let at = plan.path[idx];
            let id = match p.kind {
                SnapKind::Node(n) => n,
                SnapKind::Segment(..) => self.split_at(at.xz(), at.y),
                SnapKind::Free => self.add_node(at.xz(), at.y),
            };
            ids.push((idx, id));
        }
        let mut spent = 0;
        for (k, w) in ids.windows(2).enumerate() {
            let ((i0, a), (i1, b)) = (w[0], w[1]);
            let path = plan.path[i0..=i1].to_vec();
            let cost = if k == ids.len() - 2 {
                plan.cost - spent
            } else {
                (plan.cost as f32 * poly_len(&path) / plan.length.max(1.0)).round() as i64
            };
            spent += cost;
            self.add_segment(a, b, path, plan.spans[i0..i1].to_vec(), cost);
        }
        ids.last().unwrap().1
    }

    pub fn segment_near(&self, p: Vec2, max_dist: f32) -> Option<SegId> {
        self.segments
            .iter()
            .filter_map(|(&id, seg)| {
                let (_, d, _, _) = seg.closest(p);
                (d < max_dist).then_some((d, id))
            })
            .min_by(|x, y| x.0.total_cmp(&y.0))
            .map(|(_, id)| id)
    }

    /// Is `p` within `r` of a road at ground level (bridges and tunnels don't count)?
    pub fn near_ground_road(&self, p: Vec2, r: f32) -> bool {
        self.segments.values().any(|seg| {
            let (lo, hi) = seg.bounds();
            if p.x < lo.x - r || p.x > hi.x + r || p.y < lo.y - r || p.y > hi.y + r {
                return false;
            }
            seg.path
                .windows(2)
                .zip(&seg.spans)
                .any(|(w, span)| *span == Span::Ground && closest_on_segment(p, w[0].xz(), w[1].xz()).1 < r)
        })
    }
}

/// Distance along a polyline at each of its points.
fn cumulative(xz: &[Vec2]) -> Vec<f32> {
    let mut out = Vec::with_capacity(xz.len());
    let mut s = 0.0;
    for (i, p) in xz.iter().enumerate() {
        if i > 0 {
            s += xz[i - 1].distance(*p);
        }
        out.push(s);
    }
    out
}

/// Direction from station `idx` of a path towards the station at least 3 m away in `step`
/// direction (+1 forward, −1 back), if there is one.
fn path_dir(path: &[Vec3], idx: usize, step: isize) -> Option<Vec2> {
    let origin = path[idx].xz();
    let mut i = idx as isize + step;
    let mut last = None;
    while i >= 0 && (i as usize) < path.len() {
        let q = path[i as usize].xz();
        last = Some(q);
        if q.distance(origin) >= 3.0 {
            break;
        }
        i += step;
    }
    last.map(|q| (q - origin).normalize_or(Vec2::X))
}

/// Re-shapes the terrain inside `[min, max]` from the natural ground plus all roads.
pub fn reshape_terrain(net: &RoadNetwork, hm: &mut Heightmap, dirty: &mut DirtyChunks, min: Vec2, max: Vec2) {
    let min = min - Vec2::splat(FLATTEN_OUTER + CELL);
    let max = max + Vec2::splat(FLATTEN_OUTER + CELL);
    let g0 = to_grid(min).floor().max(Vec2::ZERO);
    let g1 = to_grid(max).ceil().min(Vec2::splat(GRID as f32));
    let (i0, j0, i1, j1) = (g0.x as usize, g0.y as usize, g1.x as usize, g1.y as usize);
    let w = i1 - i0 + 1;
    let cells = w * (j1 - j0 + 1);
    let mut best_w = vec![0.0f32; cells];
    let mut best_d = vec![f32::MAX; cells];
    let mut target = vec![0.0f32; cells];
    // Highest the ground may reach at each vertex: just under every road surface and plate
    // above it, so the terrain mesh (which interpolates between 4 m vertices) never pokes
    // through asphalt, even where two roads or a sloped plate overlap.
    let mut limit = vec![f32::MAX; cells];
    let clamp_reach = HALF_WIDTH + CELL * 1.5;

    // Every ground piece raises or lowers the cells around it. Where a piece runs into a tunnel
    // or onto a bridge its influence stops within a few metres (the portal or the abutment),
    // instead of rounding off past the end.
    for seg in net.segments.values() {
        let (lo, hi) = seg.bounds();
        if lo.x - FLATTEN_OUTER > max.x || hi.x + FLATTEN_OUTER < min.x || lo.y - FLATTEN_OUTER > max.y || hi.y + FLATTEN_OUTER < min.y {
            continue;
        }
        let n = seg.path.len();
        for k in 0..n - 1 {
            if seg.spans[k] == Span::Tunnel {
                continue;
            }
            let (a, b) = (seg.path[k], seg.path[k + 1]);
            if seg.spans[k] == Span::Bridge {
                // Only keep the ground below the deck.
                clamp_piece(a, b, -BRIDGE_UNDERSIDE - 0.2, clamp_reach, (i0, j0, i1, j1), w, &mut limit);
                continue;
            }
            clamp_piece(a, b, -BELOW_ROAD, clamp_reach, (i0, j0, i1, j1), w, &mut limit);
            let open_a = k > 0 && seg.spans[k - 1] != Span::Ground;
            let open_b = k + 1 < n - 1 && seg.spans[k + 1] != Span::Ground;
            let plo = a.xz().min(b.xz()) - Vec2::splat(FLATTEN_OUTER);
            let phi = a.xz().max(b.xz()) + Vec2::splat(FLATTEN_OUTER);
            let q0 = to_grid(plo).floor().max(Vec2::new(i0 as f32, j0 as f32));
            let q1 = to_grid(phi).ceil().min(Vec2::new(i1 as f32, j1 as f32));
            if q0.x > q1.x || q0.y > q1.y {
                continue;
            }
            let ab = b.xz() - a.xz();
            let len2 = ab.length_squared().max(1e-6);
            let len = len2.sqrt();
            for j in q0.y as usize..=q1.y as usize {
                for i in q0.x as usize..=q1.x as usize {
                    let p = vertex_pos(i, j);
                    let t_raw = (p - a.xz()).dot(ab) / len2;
                    let t = t_raw.clamp(0.0, 1.0);
                    let over = if t_raw < 0.0 && open_a {
                        -t_raw * len
                    } else if t_raw > 1.0 && open_b {
                        (t_raw - 1.0) * len
                    } else {
                        0.0
                    };
                    let (d, wgt) = if over > 0.0 {
                        if over > 4.0 {
                            continue;
                        }
                        let d = (p - a.xz()).perp_dot(ab).abs() / len;
                        (d, (1.0 - smoothstep(FLATTEN_INNER, FLATTEN_OUTER, d)) * (1.0 - smoothstep(0.0, 4.0, over)))
                    } else {
                        let d = p.distance(a.xz() + ab * t);
                        if d >= FLATTEN_OUTER {
                            continue;
                        }
                        (d, 1.0 - smoothstep(FLATTEN_INNER, FLATTEN_OUTER, d))
                    };
                    let li = (j - j0) * w + (i - i0);
                    if wgt > best_w[li] + 1e-4 || ((wgt - best_w[li]).abs() <= 1e-4 && d < best_d[li]) {
                        best_w[li] = wgt;
                        best_d[li] = d;
                        target[li] = a.y + (b.y - a.y) * t - BELOW_ROAD;
                    }
                }
            }
        }
    }

    // Junctions and dead ends get a pad on the plane of their plate (see [`node_plane`]).
    let pads: Vec<(Vec3, Vec2, f32)> = net
        .nodes
        .iter()
        .filter(|(_, n)| {
            let r = JUNCTION_RADIUS + 6.0;
            n.pos.x + r >= min.x && n.pos.x - r <= max.x && n.pos.y + r >= min.y && n.pos.y - r <= max.y
        })
        .filter_map(|(&id, _)| {
            let r = match node_style(net, id) {
                NodeStyle::Junction => JUNCTION_RADIUS + 1.0,
                NodeStyle::End => HALF_WIDTH + 1.0,
                NodeStyle::Straight => return None,
            };
            let (c, grad) = node_plane(net, id);
            Some((c, grad, r))
        })
        .collect();

    for j in j0..=j1 {
        for i in i0..=i1 {
            let p = vertex_pos(i, j);
            let idx = Heightmap::idx(i, j);
            let li = (j - j0) * w + (i - i0);
            let base = hm.base[idx];
            let mut h = base + (target[li] - base) * best_w[li];
            for &(c, grad, r) in &pads {
                let dist = p.distance(c.xz());
                let w = 1.0 - smoothstep(r, r + 4.0, dist);
                if w > 0.0 {
                    let plane = c.y + grad.dot(p - c.xz()) - BELOW_ROAD;
                    h += (plane - h) * w;
                    if dist < r + CELL * 1.5 {
                        h = h.min(plane);
                    }
                }
            }
            hm.height[idx] = h.min(limit[li]);
        }
    }
    dirty.mark_vertices(i0, j0, i1, j1);
}

/// How far the ground is kept under the road surface (the skirts hide the step at the edge).
const BELOW_ROAD: f32 = 0.12;
/// Depth of a bridge deck's underside below the road.
const BRIDGE_UNDERSIDE: f32 = 1.2;

/// Lowers `limit` to the height of piece `ab` plus `offset` for the vertices beside it.
fn clamp_piece(a: Vec3, b: Vec3, offset: f32, reach: f32, (i0, j0, i1, j1): (usize, usize, usize, usize), w: usize, limit: &mut [f32]) {
    let lo = to_grid(a.xz().min(b.xz()) - Vec2::splat(reach)).floor().max(Vec2::new(i0 as f32, j0 as f32));
    let hi = to_grid(a.xz().max(b.xz()) + Vec2::splat(reach)).ceil().min(Vec2::new(i1 as f32, j1 as f32));
    if lo.x > hi.x || lo.y > hi.y {
        return;
    }
    for j in lo.y as usize..=hi.y as usize {
        for i in lo.x as usize..=hi.x as usize {
            let p = vertex_pos(i, j);
            let (t, d) = closest_on_segment(p, a.xz(), b.xz());
            if d < reach {
                let li = (j - j0) * w + (i - i0);
                limit[li] = limit[li].min(a.y + (b.y - a.y) * t + offset);
            }
        }
    }
}

/// The plane of a junction or dead-end plate: centre on the node and a slope fitted to the
/// roads meeting there, so the plate lies on all of them instead of floating or sinking.
pub fn node_plane(net: &RoadNetwork, id: NodeId) -> (Vec3, Vec2) {
    let c = net.node_world(id);
    let mut a = [[0.0f32; 2]; 2];
    let mut rhs = Vec2::ZERO;
    for &sid in &net.nodes[&id].segments {
        let seg = &net.segments[&sid];
        let pts: Vec<Vec3> = if seg.a == id { seg.path.clone() } else { seg.path.iter().rev().copied().collect() };
        let reach = (seg.length() * 0.5).min(JUNCTION_RADIUS);
        let mut walked = 0.0;
        let mut q = *pts.last().unwrap();
        for w in pts.windows(2) {
            let l = w[0].xz().distance(w[1].xz());
            if walked + l >= reach {
                q = w[0].lerp(w[1], ((reach - walked) / l.max(1e-6)).clamp(0.0, 1.0));
                break;
            }
            walked += l;
        }
        let d = q.xz() - c.xz();
        let dh = q.y - c.y;
        a[0][0] += d.x * d.x;
        a[0][1] += d.x * d.y;
        a[1][1] += d.y * d.y;
        rhs += d * dh;
    }
    // A little damping keeps the sideways tilt of a single road (a dead end) at zero.
    let lambda = 2.0;
    let (m00, m01, m11) = (a[0][0] + lambda, a[0][1], a[1][1] + lambda);
    let det = m00 * m11 - m01 * m01;
    let grad = if det.abs() > 1e-6 {
        Vec2::new(m11 * rhs.x - m01 * rhs.y, m00 * rhs.y - m01 * rhs.x) / det
    } else {
        Vec2::ZERO
    };
    (c, grad)
}

/// Returns (t, distance) of the closest point on segment ab to p.
pub fn closest_on_segment(p: Vec2, a: Vec2, b: Vec2) -> (f32, f32) {
    let ab = b - a;
    let len2 = ab.length_squared();
    let t = if len2 > 0.0 { ((p - a).dot(ab) / len2).clamp(0.0, 1.0) } else { 0.0 };
    (t, p.distance(a + ab * t))
}

/// Intersection of segments p1p2 (half-open: its end excluded) and q1q2. Returns (t on p, u on q).
fn intersect(p1: Vec2, p2: Vec2, q1: Vec2, q2: Vec2) -> Option<(f32, f32)> {
    let r = p2 - p1;
    let s = q2 - q1;
    let denom = r.perp_dot(s);
    if denom.abs() < 1e-6 {
        return None;
    }
    let t = (q1 - p1).perp_dot(s) / denom;
    let u = (q1 - p1).perp_dot(r) / denom;
    (t >= 0.0 && t < 1.0 && (0.0..=1.0).contains(&u)).then_some((t, u))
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
    // concrete sidewalks, curbs, bridges, portals and worn paint (see the color constants).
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
    hm: Res<Heightmap>,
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
            let mesh = segment_mesh(&net, id, &hm);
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
pub(crate) enum NodeStyle {
    /// Dead end: rounded cap.
    End,
    /// Two roads continuing almost straight: nothing to draw.
    Straight,
    /// A bend or a junction: an asphalt plate, sidewalks stop short of it.
    Junction,
}

pub(crate) fn node_style(net: &RoadNetwork, id: NodeId) -> NodeStyle {
    let node = &net.nodes[&id];
    match node.segments.len() {
        0 | 1 => NodeStyle::End,
        2 => {
            let d0 = net.leaving_dir(node.segments[0], id);
            let d1 = net.leaving_dir(node.segments[1], id);
            if d0.dot(d1) < -0.97 { NodeStyle::Straight } else { NodeStyle::Junction }
        }
        _ => NodeStyle::Junction,
    }
}

/// At a straight-through node: the common direction pointing into segment `seg`, so both
/// segments end with the same cross-section and meet without a gap.
fn through_dir(net: &RoadNetwork, node: NodeId, seg: SegId) -> Vec2 {
    let n = &net.nodes[&node];
    let other = n.segments.iter().copied().find(|&s| s != seg).unwrap_or(seg);
    (net.leaving_dir(seg, node) - net.leaving_dir(other, node)).normalize_or(net.leaving_dir(seg, node))
}

// Linear multipliers of the asphalt texture (its mean albedo is about 0.1): asphalt stays as it
// is, brighter values turn the same grain into concrete and painted lines.
const ASPHALT: [f32; 3] = [0.85, 0.85, 0.85];
const SIDEWALK: [f32; 3] = [3.6, 3.45, 3.25];
const CURB: [f32; 3] = [2.8, 2.75, 2.7];
const CONCRETE: [f32; 3] = [3.1, 3.0, 2.85];
const MARKING: [f32; 3] = [7.5, 7.3, 6.6];
const DARK: [f32; 3] = [0.0, 0.0, 0.0];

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
        // World-space mapping, 7 × 7 m per repeat and turned off the world axes so the photo's
        // cracks don't line up into a visible grid along straight roads. Walls use the
        // horizontal axis along them and the height.
        let (sin, cos) = 0.47f32.sin_cos();
        let vertical = n.y.abs() < 0.5;
        for p in [a, b, c] {
            self.positions.push(p.to_array());
            self.normals.push(n.to_array());
            self.colors.push(col);
            let uv = if vertical {
                [(p.x * n.z - p.z * n.x) / 7.0, p.y / 7.0]
            } else {
                [(p.x * cos - p.z * sin) / 7.0, (p.x * sin + p.z * cos) / 7.0]
            };
            self.uvs.push(uv);
        }
    }

    fn quad(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3, color: [f32; 3], facing: Vec3) {
        self.tri(a, b, c, color, facing);
        self.tri(a, c, d, color, facing);
    }

    /// A disc lying on the plane through `center` with slope `grad`; with `skirt`, also a rim
    /// reaching that far down into the ground.
    fn disc(&mut self, center: Vec3, grad: Vec2, radius: f32, color: [f32; 3], skirt: Option<f32>) {
        let n = 32;
        let rim = |k: usize| {
            let a = k as f32 / n as f32 * std::f32::consts::TAU;
            let o = Vec2::new(a.cos(), a.sin()) * radius;
            center + Vec3::new(o.x, grad.dot(o), o.y)
        };
        for k in 0..n {
            let (p0, p1) = (rim(k), rim(k + 1));
            self.tri(center, p0, p1, color, Vec3::Y);
            if let Some(depth) = skirt {
                let out = (p0 + p1) * 0.5 - center;
                let down = Vec3::Y * depth;
                self.quad(p0, p1, p1 - down, p0 - down, CURB, out.with_y(0.0));
            }
        }
    }

    fn build(self) -> Mesh {
        Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.positions)
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals)
            .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, self.colors)
            .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, self.uvs)
    }
}

/// A road centreline prepared for meshing: distance along, position and sideways direction
/// at every station (the side vectors are averaged at bends so pieces join without gaps).
pub(crate) struct Centerline {
    s: Vec<f32>,
    p: Vec<Vec3>,
    side: Vec<Vec3>,
}

impl Centerline {
    /// `fwd_a` / `fwd_b`: the forward direction to use at the ends instead of the end pieces.
    fn new(path: &[Vec3], fwd_a: Option<Vec2>, fwd_b: Option<Vec2>) -> Self {
        let n = path.len();
        let s = cumulative(&path.iter().map(|p| p.xz()).collect::<Vec<_>>());
        let side = (0..n)
            .map(|i| {
                let d = if i == 0 {
                    fwd_a.unwrap_or((path[1] - path[0]).xz())
                } else if i == n - 1 {
                    fwd_b.unwrap_or((path[n - 1] - path[n - 2]).xz())
                } else {
                    (path[i + 1] - path[i - 1]).xz()
                };
                let d = d.normalize_or(Vec2::X);
                Vec3::new(-d.y, 0.0, d.x)
            })
            .collect();
        Self { s, p: path.to_vec(), side }
    }

    /// The centreline of segment `id` exactly as its mesh is built (shared cross-sections at
    /// straight-through nodes).
    pub(crate) fn for_segment(net: &RoadNetwork, id: SegId) -> Self {
        let seg = &net.segments[&id];
        let fwd_a = (node_style(net, seg.a) == NodeStyle::Straight).then(|| through_dir(net, seg.a, id));
        let fwd_b = (node_style(net, seg.b) == NodeStyle::Straight).then(|| -through_dir(net, seg.b, id));
        Self::new(&seg.path, fwd_a, fwd_b)
    }

    pub(crate) fn len(&self) -> f32 {
        *self.s.last().unwrap()
    }

    /// Point at distance `s` along, `lat` to the side (+ along the side vector), `y` above
    /// the road surface.
    pub(crate) fn point(&self, s: f32, lat: f32, y: f32) -> Vec3 {
        let (p, side) = self.at(s);
        p + side * lat + Vec3::Y * y
    }

    /// Position and sideways direction at distance `s` along.
    pub(crate) fn at(&self, s: f32) -> (Vec3, Vec3) {
        let s = s.clamp(0.0, self.len());
        let k = self.s.partition_point(|&x| x <= s).saturating_sub(1).min(self.p.len() - 2);
        let t = ((s - self.s[k]) / (self.s[k + 1] - self.s[k]).max(1e-6)).clamp(0.0, 1.0);
        (self.p[k].lerp(self.p[k + 1], t), self.side[k].lerp(self.side[k + 1], t).normalize_or(self.side[k]))
    }

    fn forward(side: Vec3) -> Vec3 {
        Vec3::new(side.z, 0.0, -side.x)
    }

    /// Both ends and every station strictly between.
    fn cuts(&self, s0: f32, s1: f32) -> Vec<f32> {
        let mut v = vec![s0];
        v.extend(self.s.iter().copied().filter(|&x| x > s0 + 0.05 && x < s1 - 0.05));
        v.push(s1);
        v
    }

    /// A horizontal band between side offsets `o0..o1`, `y` above the road surface.
    #[allow(clippy::too_many_arguments)]
    fn band(&self, m: &mut MeshBuilder, s0: f32, s1: f32, o0: f32, o1: f32, y: f32, color: [f32; 3], up: bool) {
        if s1 - s0 < 0.01 {
            return;
        }
        let lift = Vec3::Y * y;
        let facing = if up { Vec3::Y } else { Vec3::NEG_Y };
        for w in self.cuts(s0, s1).windows(2) {
            let (pa, sa) = self.at(w[0]);
            let (pb, sb) = self.at(w[1]);
            m.quad(pa + sa * o0 + lift, pb + sb * o0 + lift, pb + sb * o1 + lift, pa + sa * o1 + lift, color, facing);
        }
    }

    /// A vertical wall at side offset `off` from `y0` to `y1`, facing `outward` × side.
    #[allow(clippy::too_many_arguments)]
    fn wall(&self, m: &mut MeshBuilder, s0: f32, s1: f32, off: f32, y0: f32, y1: f32, color: [f32; 3], outward: f32) {
        if s1 - s0 < 0.01 {
            return;
        }
        for w in self.cuts(s0, s1).windows(2) {
            let (pa, sa) = self.at(w[0]);
            let (pb, sb) = self.at(w[1]);
            m.quad(
                pa + sa * off + Vec3::Y * y0,
                pb + sb * off + Vec3::Y * y0,
                pb + sb * off + Vec3::Y * y1,
                pa + sa * off + Vec3::Y * y1,
                color,
                (sa + sb) * outward,
            );
        }
    }

    /// A wall across the road at distance `s`, from offset `o0` to `o1`, facing `dir` × forward.
    #[allow(clippy::too_many_arguments)]
    fn cross_wall(&self, m: &mut MeshBuilder, s: f32, o0: f32, o1: f32, y0: f32, y1: f32, color: [f32; 3], dir: f32) {
        let (p, side) = self.at(s);
        let at = |o: f32, y: f32| p + side * o + Vec3::Y * y;
        m.quad(at(o0, y0), at(o1, y0), at(o1, y1), at(o0, y1), color, Self::forward(side) * dir);
    }
}

/// Runs of equal span along a segment: (span, start, end) in metres along.
pub(crate) fn span_runs(c: &Centerline, spans: &[Span]) -> Vec<(Span, f32, f32)> {
    let mut runs: Vec<(Span, f32, f32)> = Vec::new();
    for (k, &span) in spans.iter().enumerate() {
        match runs.last_mut() {
            Some(last) if last.0 == span => last.2 = c.s[k + 1],
            _ => runs.push((span, c.s[k], c.s[k + 1])),
        }
    }
    runs
}

fn segment_mesh(net: &RoadNetwork, id: SegId, hm: &Heightmap) -> Mesh {
    let seg = &net.segments[&id];
    let c = Centerline::for_segment(net, id);
    let len = c.len();
    let (ta, tb) = (sidewalk_trim(net, seg.a), sidewalk_trim(net, seg.b));
    let runs = span_runs(&c, &seg.spans);
    let mut m = MeshBuilder::default();

    for &(span, r0, r1) in &runs {
        if span == Span::Tunnel {
            if r0 > 0.0 {
                portal(&mut m, &c, r0, -1.0, hm);
            }
            if r1 < len {
                portal(&mut m, &c, r1, 1.0, hm);
            }
            continue;
        }
        // Carriageway.
        c.band(&mut m, r0, r1, -ASPHALT_HALF, ASPHALT_HALF, ASPHALT_Y, ASPHALT, true);
        // Sidewalks with curbs on both sides, stopping short of junction plates.
        let (w0, w1) = (r0.max(ta), r1.min(len - tb));
        if w1 - w0 > 0.5 {
            for sgn in [-1.0f32, 1.0] {
                let (inner, outer) = (ASPHALT_HALF * sgn, HALF_WIDTH * sgn);
                c.band(&mut m, w0, w1, inner.min(outer), inner.max(outer), SIDEWALK_Y, SIDEWALK, true);
                c.wall(&mut m, w0, w1, inner, ASPHALT_Y, SIDEWALK_Y, CURB, -sgn);
                if span == Span::Ground {
                    // Skirt down into the ground, hides seams on slopes.
                    c.wall(&mut m, w0, w1, outer, -1.2, SIDEWALK_Y, CURB, sgn);
                }
                if ta > 0.0 && (w0 - ta).abs() < 1e-3 {
                    c.cross_wall(&mut m, w0, inner, outer, ASPHALT_Y, SIDEWALK_Y, CURB, -1.0);
                }
                if tb > 0.0 && (w1 - (len - tb)).abs() < 1e-3 {
                    c.cross_wall(&mut m, w1, inner, outer, ASPHALT_Y, SIDEWALK_Y, CURB, 1.0);
                }
            }
        }
        if span == Span::Bridge {
            bridge(&mut m, &c, r0, r1, hm);
        }
    }

    // Dashed centre line (not inside tunnels).
    let in_tunnel = |s0: f32, s1: f32| runs.iter().any(|&(sp, r0, r1)| sp == Span::Tunnel && s1 > r0 && s0 < r1);
    let (start, end) = (ta + 2.5, len - tb - 2.5);
    let mut t = start;
    while t + 3.0 <= end {
        if !in_tunnel(t, t + 3.0) {
            c.band(&mut m, t, t + 3.0, -0.09, 0.09, MARK_Y, MARKING, true);
        }
        t += 6.0;
    }
    // Zebra crossings on the approaches to junctions.
    if has_zebras(len, ta, tb) {
        let stripes = 6;
        let w = ASPHALT_HALF * 2.0 / (stripes as f32 * 2.0 - 1.0);
        let mut zebra = |s0: f32| {
            for k in 0..stripes {
                let o0 = -ASPHALT_HALF + k as f32 * 2.0 * w;
                c.band(&mut m, s0, s0 + 2.2, o0, o0 + w, MARK_Y, MARKING, true);
            }
        };
        if ta > 0.0 {
            zebra(ta + 0.6);
        }
        if tb > 0.0 {
            zebra(len - tb - 2.8);
        }
    }
    m.build()
}

/// Tunnel mouth at `s`: a concrete headwall across the cutting with a dark opening.
/// `out` is +1 if the outside is towards larger `s`, −1 otherwise.
fn portal(m: &mut MeshBuilder, c: &Centerline, s: f32, out: f32, hm: &Heightmap) {
    let (p, side) = c.at(s);
    let fwd = Centerline::forward(side) * out; // points out of the tunnel
    // As high as the natural slope at the mouth; the mountain rises behind it.
    let top = (hm.base_at(p.xz()) - p.y).clamp(7.5, 16.0);
    let half = FLATTEN_INNER + 2.0;
    let at = |o: f32, y: f32| p + side * o + Vec3::Y * y;
    m.quad(at(-half, -1.5), at(half, -1.5), at(half, top), at(-half, top), CONCRETE, fwd);
    let back = -fwd * 2.0;
    m.quad(at(-half, top), at(half, top), at(half, top) + back, at(-half, top) + back, CONCRETE, Vec3::Y);
    for o in [-half, half] {
        m.quad(at(o, -1.5), at(o, top), at(o, top) + back, at(o, -1.5) + back, CONCRETE, side * o.signum());
    }
    // The opening, and a ring framing it.
    let o = ASPHALT_HALF + 0.9;
    let lift = fwd * 0.04;
    m.quad(at(-o, ASPHALT_Y) + lift, at(o, ASPHALT_Y) + lift, at(o, 6.2) + lift, at(-o, 6.2) + lift, DARK, fwd);
    let ring = fwd * 0.4;
    m.quad(at(-o - 0.6, 6.2) + ring, at(o + 0.6, 6.2) + ring, at(o + 0.6, 6.8) + ring, at(-o - 0.6, 6.8) + ring, CURB, fwd);
    for x in [-o - 0.6, o] {
        m.quad(at(x, 0.0) + ring, at(x + 0.6, 0.0) + ring, at(x + 0.6, 6.2) + ring, at(x, 6.2) + ring, CURB, fwd);
    }
}

/// Deck edges, parapets, underside, piers and abutments of a bridge between `r0` and `r1`.
fn bridge(m: &mut MeshBuilder, c: &Centerline, r0: f32, r1: f32, hm: &Heightmap) {
    let edge = HALF_WIDTH + 0.3;
    let top = SIDEWALK_Y + 1.0;
    c.band(m, r0, r1, -edge, edge, -1.2, CONCRETE, false);
    for sgn in [-1.0f32, 1.0] {
        c.wall(m, r0, r1, edge * sgn, -1.2, top, CONCRETE, sgn);
        c.wall(m, r0, r1, HALF_WIDTH * sgn, SIDEWALK_Y, top, CONCRETE, -sgn);
        let (a, b) = (HALF_WIDTH * sgn, edge * sgn);
        c.band(m, r0, r1, a.min(b), a.max(b), top, CURB, true);
    }
    // Piers.
    let length = r1 - r0;
    if length > 30.0 {
        let count = (length / PIER_SPACING).round().max(2.0) as usize;
        for k in 1..count {
            let (p, side) = c.at(r0 + length * k as f32 / count as f32);
            let fwd = Centerline::forward(side);
            let corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(a, b)| p + side * 3.0 * a + fwd * 0.8 * b);
            let bottom = corners.iter().map(|q| hm.height_at(q.xz())).fold(f32::MAX, f32::min) - 0.5;
            let top = p.y - 1.2;
            for i in 0..4 {
                let (q0, q1) = (corners[i], corners[(i + 1) % 4]);
                let out = (q0 + q1) * 0.5 - p;
                m.quad(
                    Vec3::new(q0.x, bottom, q0.z),
                    Vec3::new(q1.x, bottom, q1.z),
                    Vec3::new(q1.x, top, q1.z),
                    Vec3::new(q0.x, top, q0.z),
                    CONCRETE,
                    Vec3::new(out.x, 0.0, out.z),
                );
            }
        }
    }
    // Abutments: walls from the deck down into the embankment at both ends.
    for (s, dir) in [(r0, 1.0), (r1, -1.0)] {
        let (p, _) = c.at(s);
        let depth = (p.y - hm.height_at(p.xz()) + 2.0).max(1.5);
        c.cross_wall(m, s, -edge, edge, -depth, -BRIDGE_UNDERSIDE, CONCRETE, dir);
    }
}

fn node_mesh(net: &RoadNetwork, id: NodeId) -> Option<Mesh> {
    let style = node_style(net, id);
    if style == NodeStyle::Straight {
        return None;
    }
    let (c, grad) = node_plane(net, id);
    let mut m = MeshBuilder::default();
    if style == NodeStyle::End {
        // Rounded dead end: sidewalk ring with an asphalt turning circle.
        m.disc(c + Vec3::Y * (SIDEWALK_Y - 0.005), grad, HALF_WIDTH, SIDEWALK, Some(1.4));
        m.disc(c + Vec3::Y * (SIDEWALK_Y + 0.004), grad, ASPHALT_HALF, ASPHALT, None);
    } else {
        m.disc(c + Vec3::Y * (ASPHALT_Y + 0.003), grad, JUNCTION_RADIUS, ASPHALT, Some(1.3));
        // Sidewalks round the corners, from the end of one road's sidewalk to the next.
        for corner in junction_corners(net, id) {
            let edge = |(seg, s, lat): (SegId, f32, f32)| {
                let line = Centerline::for_segment(net, seg);
                let sign = lat.signum();
                (line.point(s, sign * ASPHALT_HALF, SIDEWALK_Y), line.point(s, sign * HALF_WIDTH, SIDEWALK_Y))
            };
            let ((in0, out0), (in1, out1)) = (edge(corner.from), edge(corner.to));
            m.quad(in0, out0, out1, in1, SIDEWALK, Vec3::Y);
            let curb = Vec3::Y * (SIDEWALK_Y - ASPHALT_Y);
            let towards = c - (in0 + in1) * 0.5;
            m.quad(in0, in1, in1 - curb, in0 - curb, CURB, towards.with_y(0.0));
            let skirt = Vec3::Y * (SIDEWALK_Y + 1.2);
            m.quad(out0, out1, out1 - skirt, out0 - skirt, CURB, -towards.with_y(0.0));
        }
    }
    Some(m.build())
}

// ---------------------------------------------------------------------------------------------
// Sidewalks (used by the meshes and by pedestrians)
// ---------------------------------------------------------------------------------------------

/// Middle of a sidewalk, sideways from the centreline.
pub const SIDEWALK_MID: f32 = (ASPHALT_HALF + HALF_WIDTH) * 0.5;

/// Where sidewalks stop short of node `node` (at junction plates).
pub(crate) fn sidewalk_trim(net: &RoadNetwork, node: NodeId) -> f32 {
    if node_style(net, node) == NodeStyle::Junction { JUNCTION_TRIM } else { 0.0 }
}

fn has_zebras(len: f32, ta: f32, tb: f32) -> bool {
    len > ta + tb + 6.0
}

/// Distances along segment `id` of the zebra crossings' middles near its `a` and `b` ends.
pub(crate) fn zebra_centres(net: &RoadNetwork, id: SegId) -> [Option<f32>; 2] {
    let seg = &net.segments[&id];
    let len = seg.length();
    let (ta, tb) = (sidewalk_trim(net, seg.a), sidewalk_trim(net, seg.b));
    if !has_zebras(len, ta, tb) {
        return [None, None];
    }
    [(ta > 0.0).then_some(ta + 1.7), (tb > 0.0).then_some(len - tb - 1.7)]
}

/// A sidewalk round a junction corner, between the sidewalk ends of two neighbouring roads:
/// (segment, distance along, signed side offset) at each end.
pub(crate) struct Corner {
    pub from: (SegId, f32, f32),
    pub to: (SegId, f32, f32),
}

/// The corners of a junction: between every pair of neighbouring roads that leave it at an
/// angle of 40-200 degrees (a narrower or reflex gap gets no sidewalk).
pub(crate) fn junction_corners(net: &RoadNetwork, node: NodeId) -> Vec<Corner> {
    let mut arms: Vec<(SegId, Vec2, f32)> = net.nodes[&node]
        .segments
        .iter()
        .map(|&seg| {
            let d = net.leaving_dir(seg, node);
            (seg, d, d.y.atan2(d.x))
        })
        .collect();
    if arms.len() < 2 {
        return Vec::new();
    }
    arms.sort_by(|a, b| a.2.total_cmp(&b.2));
    // The sidewalk end of `seg` at this node on the side facing `towards`.
    let end = |seg: SegId, towards: Vec2| {
        let s_seg = &net.segments[&seg];
        let line = Centerline::for_segment(net, seg);
        let s = if s_seg.a == node { sidewalk_trim(net, node) } else { line.len() - sidewalk_trim(net, node) };
        let (_, side) = line.at(s);
        (seg, s, SIDEWALK_MID * side.xz().dot(towards).signum())
    };
    let mut out = Vec::new();
    for i in 0..arms.len() {
        let (a, b) = (arms[i], arms[(i + 1) % arms.len()]);
        if a.0 == b.0 {
            continue;
        }
        let gap = (b.2 - a.2).rem_euclid(std::f32::consts::TAU).to_degrees();
        if !(40.0..=200.0).contains(&gap) {
            continue;
        }
        // The corner lies anticlockwise of `a` and clockwise of `b`.
        out.push(Corner { from: end(a.0, Vec2::new(-a.1.y, a.1.x)), to: end(b.0, Vec2::new(b.1.y, -b.1.x)) });
    }
    out
}

/// Height at which the preview and outlines of a planned road are drawn: on the road, or on
/// the ground above a tunnel.
pub fn preview_height(plan: &RoadPlan, i: usize, hm: &Heightmap) -> f32 {
    let p = plan.path[i];
    let span_before = if i > 0 { plan.spans[i - 1] } else { Span::Ground };
    let span_after = plan.spans.get(i).copied().unwrap_or(Span::Ground);
    if span_before == Span::Tunnel || span_after == Span::Tunnel {
        p.y.max(hm.height_at(p.xz()))
    } else {
        p.y
    }
}

/// Colour of a planned piece in the preview (multiplied with the preview material).
pub fn span_tint(span: Span) -> [f32; 3] {
    match span {
        Span::Ground => [1.0, 1.0, 1.0],
        Span::Tunnel => [0.75, 0.45, 1.0],
        Span::Bridge => [1.0, 0.85, 0.35],
    }
}

/// Mesh for the translucent preview of a planned road.
pub fn preview_mesh(plan: &RoadPlan, hm: &Heightmap) -> Mesh {
    let mut m = MeshBuilder::default();
    if plan.path.len() < 2 {
        return m.build();
    }
    let lifted: Vec<Vec3> = (0..plan.path.len())
        .map(|i| plan.path[i].with_y(preview_height(plan, i, hm) + 0.5))
        .collect();
    let c = Centerline::new(&lifted, None, None);
    for (span, r0, r1) in span_runs(&c, &plan.spans) {
        c.band(&mut m, r0, r1, -HALF_WIDTH, HALF_WIDTH, 0.0, span_tint(span), true);
    }
    m.build()
}
