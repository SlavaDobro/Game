//! Road alignment, the way a highway engineer would lay it out:
//!
//! - the horizontal line: a straight, an arc continuing the road it starts from (never tighter
//!   than [`MIN_RADIUS`]), or a detour found over the terrain that keeps grades gentle;
//! - the vertical profile: heights along the line chosen by dynamic programming so that the
//!   grade never exceeds [`MAX_GRADE`], with the cheapest mix of cuts, embankments, tunnels and
//!   bridges, then smoothed into gentle vertical curves.

use std::{cmp::Ordering, collections::BinaryHeap};

use bevy::prelude::*;

use crate::terrain::{HALF, Heightmap};
use crate::water::WaterSim;

/// Spacing of centreline stations (metres).
pub const STEP: f32 = 4.0;
/// Steepest grade a road may have (8 %, a main road in hilly country).
pub const MAX_GRADE: f32 = 0.08;
/// Tightest horizontal curve (metres).
pub const MIN_RADIUS: f32 = 25.0;

/// Deepest cut and highest embankment before a tunnel or a bridge is required.
const MAX_CUT: f32 = 14.0;
const MAX_FILL: f32 = 10.0;
/// A tunnel needs this much rock above the road (6 m clearance + cover).
const TUNNEL_COVER: f32 = 9.0;
/// Clearance under a bridge, above dry ground or the water surface.
const BRIDGE_CLEARANCE: f32 = 3.0;
/// Two roads crossing without a junction must be this far apart vertically.
pub const SEPARATION: f32 = 7.0;
/// How far from the centreline water forces a bridge.
const WATER_CHECK: f32 = 7.0;
/// A road on the ground stays this much above any water within [`FLOOD_RADIUS`], or its cutting
/// would fill up with water.
const FLOOD_MARGIN: f32 = 0.6;
const FLOOD_RADIUS: f32 = 24.0;
/// Roads run nearly level for this far into a junction or a dead end (a landing), so the
/// junction plate sits flush with every road meeting there.
pub const LANDING: f32 = 10.0;
const LANDING_GRADE: f32 = 0.01;

/// Most a road can climb between two points `ds` apart along it (landings at both ends).
fn max_rise(ds: f32) -> f32 {
    let landing = (2.0 * LANDING).min(ds);
    LANDING_GRADE * landing + MAX_GRADE * (ds - landing)
}

/// Construction prices (also the optimiser's costs), per metre unless noted.
pub const PRICE_ROAD: f32 = 15.0;
const PRICE_EARTH: f32 = 0.8; // × depth², per metre
pub const PRICE_TUNNEL: f32 = 120.0;
pub const PRICE_BRIDGE: f32 = 70.0;
pub const PRICE_PORTAL: f32 = 1500.0; // each tunnel mouth
pub const PRICE_ABUTMENT: f32 = 400.0; // each bridge end

/// What carries the road over a piece of the centreline.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Span {
    Ground,
    Tunnel,
    Bridge,
}

const SPANS: [Span; 3] = [Span::Ground, Span::Tunnel, Span::Bridge];

/// Evenly spaced stations along a polyline, at most `step` apart; ends are kept exactly.
pub fn resample(points: &[Vec2], step: f32) -> Vec<Vec2> {
    let total: f32 = points.windows(2).map(|w| w[0].distance(w[1])).sum();
    if points.len() < 2 || total < 1e-3 {
        return points.to_vec();
    }
    let n = (total / step).ceil().max(1.0) as usize;
    let spacing = total / n as f32;
    let mut out = vec![points[0]];
    let mut piece = 0;
    let mut piece_start = 0.0;
    for k in 1..n {
        let s = k as f32 * spacing;
        while piece + 1 < points.len() - 1 && piece_start + points[piece].distance(points[piece + 1]) < s {
            piece_start += points[piece].distance(points[piece + 1]);
            piece += 1;
        }
        let len = points[piece].distance(points[piece + 1]).max(1e-6);
        out.push(points[piece].lerp(points[piece + 1], ((s - piece_start) / len).clamp(0.0, 1.0)));
    }
    out.push(*points.last().unwrap());
    out
}

/// The direct line: straight, or one circular arc leaving `start` along `tangent`.
pub fn direct(start: Vec2, tangent: Option<Vec2>, end: Vec2) -> Result<Vec<Vec2>, String> {
    let chord = end - start;
    let len = chord.length();
    let Some(t) = tangent else {
        return Ok(resample(&[start, end], STEP));
    };
    // Angle between the tangent and the chord; the arc turns twice that.
    let alpha = t.perp_dot(chord).atan2(t.dot(chord));
    if alpha.abs() < 0.02 {
        return Ok(resample(&[start, end], STEP));
    }
    if alpha.abs() > 100f32.to_radians() {
        return Err("Дорога не может развернуться назад".into());
    }
    let radius = len / (2.0 * alpha.sin().abs());
    if radius < MIN_RADIUS {
        return Err(format!(
            "Слишком крутой поворот: радиус {radius:.0} м (нужно от {MIN_RADIUS:.0} м)"
        ));
    }
    let sign = alpha.signum();
    let center = start + t.perp() * sign * radius;
    let turn = 2.0 * alpha;
    let n = ((radius * turn.abs()) / STEP).ceil().max(1.0) as usize;
    let mut out: Vec<Vec2> = (0..n)
        .map(|k| center + Vec2::from_angle(turn * k as f32 / n as f32).rotate(start - center))
        .collect();
    out.push(end);
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Detour search
// ---------------------------------------------------------------------------------------------

/// Search grid cell (metres).
const GRID_CELL: f32 = 8.0;
/// Sixteen headings; a step may turn by one heading (22.5°), which keeps curves wide.
const DIRS: [(i32, i32); 16] = [
    (1, 0),
    (2, 1),
    (1, 1),
    (1, 2),
    (0, 1),
    (-1, 2),
    (-1, 1),
    (-2, 1),
    (-1, 0),
    (-2, -1),
    (-1, -1),
    (-1, -2),
    (0, -1),
    (1, -2),
    (1, -1),
    (2, -1),
];

#[derive(PartialEq)]
struct Open {
    f: f32,
    state: u32,
}
impl Eq for Open {}
impl Ord for Open {
    fn cmp(&self, other: &Self) -> Ordering {
        other.f.total_cmp(&self.f) // min-heap
    }
}
impl PartialOrd for Open {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// A route from `start` to `end` that follows the lie of the land: steep ground is avoided
/// (the road winds along slopes, with serpentines where it must climb), water costs a bridge.
/// Returns stations [`STEP`] apart, or None if no route exists.
pub fn detour(start: Vec2, tangent: Option<Vec2>, end: Vec2, hm: &Heightmap, water: &WaterSim) -> Option<Vec<Vec2>> {
    let n = (2.0 * HALF / GRID_CELL) as i32;
    let cell_of = |p: Vec2| -> (i32, i32) {
        let g = ((p + Vec2::splat(HALF)) / GRID_CELL).floor();
        (g.x.clamp(0.0, n as f32 - 1.0) as i32, g.y.clamp(0.0, n as f32 - 1.0) as i32)
    };
    let center = |i: i32, j: i32| Vec2::new(-HALF + (i as f32 + 0.5) * GRID_CELL, -HALF + (j as f32 + 0.5) * GRID_CELL);
    let (s0, g0) = (cell_of(start), cell_of(end));
    if s0 == g0 {
        return Some(resample(&[start, end], STEP));
    }
    let cells = (n * n) as usize;
    let mut height = vec![0.0f32; cells];
    let mut wet = vec![false; cells];
    for j in 0..n {
        for i in 0..n {
            let c = center(i, j);
            height[(j * n + i) as usize] = hm.height_at(c);
            wet[(j * n + i) as usize] = water.is_wet(c);
        }
    }
    let idx = |i: i32, j: i32| (j * n + i) as usize;
    let goal = center(g0.0, g0.1);
    let mut g_cost = vec![f32::INFINITY; cells * 16];
    let mut parent = vec![u32::MAX; cells * 16];
    let mut open = BinaryHeap::new();
    let first_dirs: Vec<usize> = match tangent {
        Some(t) => {
            let a = t.y.atan2(t.x).rem_euclid(std::f32::consts::TAU);
            let d = ((a / (std::f32::consts::TAU / 16.0)).round() as usize) % 16;
            vec![(d + 15) % 16, d, (d + 1) % 16]
        }
        None => (0..16).collect(),
    };
    for d in first_dirs {
        let st = idx(s0.0, s0.1) * 16 + d;
        g_cost[st] = 0.0;
        open.push(Open { f: center(s0.0, s0.1).distance(goal), state: st as u32 });
    }
    let margin = 2;
    let mut found = None;
    let mut expanded = 0;
    while let Some(Open { f, state }) = open.pop() {
        let st = state as usize;
        let (cell, d) = (st / 16, st % 16);
        let (i, j) = ((cell as i32) % n, (cell as i32) / n);
        let g = g_cost[st];
        if f - center(i, j).distance(goal) > g + 1e-3 {
            continue; // stale entry
        }
        if (i, j) == g0 {
            found = Some(st);
            break;
        }
        expanded += 1;
        if expanded > 600_000 {
            break;
        }
        for turn in [15usize, 0, 1] {
            let nd = (d + turn) % 16;
            let (dx, dy) = DIRS[nd];
            let (ni, nj) = (i + dx, j + dy);
            if ni < margin || nj < margin || ni >= n - margin || nj >= n - margin {
                continue;
            }
            let len = Vec2::new(dx as f32, dy as f32).length() * GRID_CELL;
            let (h0, h1) = (height[idx(i, j)], height[idx(ni, nj)]);
            let grade = (h1 - h0).abs() / len;
            let excess = (grade - 0.065).max(0.0);
            let mut cost = len * (1.0 + 60.0 * excess);
            let mid = idx(i + dx / 2, j + dy / 2);
            if wet[idx(ni, nj)] || wet[mid] {
                cost += len * 6.0;
            }
            if turn != 0 {
                cost += 0.5;
            }
            let ns = idx(ni, nj) * 16 + nd;
            let ng = g + cost;
            if ng < g_cost[ns] {
                g_cost[ns] = ng;
                parent[ns] = st as u32;
                open.push(Open { f: ng + center(ni, nj).distance(goal), state: ns as u32 });
            }
        }
    }
    let mut st = found?;
    let mut cells_path = Vec::new();
    loop {
        let cell = (st / 16) as i32;
        cells_path.push(center(cell % n, cell / n));
        let p = parent[st];
        if p == u32::MAX {
            break;
        }
        st = p as usize;
    }
    cells_path.reverse();
    // Exact ends instead of the first and last cell centres.
    cells_path[0] = start;
    *cells_path.last_mut().unwrap() = end;
    // Chaikin corner cutting rounds the 22.5° steps into smooth curves.
    let mut pts = cells_path;
    for _ in 0..3 {
        if pts.len() < 3 {
            break;
        }
        let mut next = vec![pts[0]];
        for w in pts.windows(2) {
            next.push(w[0].lerp(w[1], 0.25));
            next.push(w[0].lerp(w[1], 0.75));
        }
        next.push(*pts.last().unwrap());
        // Drop the cut points next to the fixed ends so the ends keep their exact position.
        next.remove(1);
        next.remove(next.len() - 2);
        pts = next;
    }
    Some(resample(&pts, STEP))
}

// ---------------------------------------------------------------------------------------------
// Vertical profile
// ---------------------------------------------------------------------------------------------

/// A height constraint at a station where the new road crosses an existing one.
#[derive(Clone, Copy, Debug)]
pub struct Pin {
    /// Height of the existing road there.
    pub height: f32,
    /// The existing road is at ground level there, so the two may meet in a junction.
    pub junction: bool,
}

pub struct Profile {
    pub heights: Vec<f32>,
    /// What carries each station (ends are always ground).
    pub stations: Vec<Span>,
    /// What carries each piece between consecutive stations.
    pub pieces: Vec<Span>,
}

const DY: f32 = 0.1;

/// Heights along the stations `xz` (first and last are road ends; `ends` gives their fixed
/// height if they join an existing road). Minimises construction cost with the grade limit.
pub fn profile(
    xz: &[Vec2],
    pins: &[Option<Pin>],
    ends: [Option<f32>; 2],
    hm: &Heightmap,
    water: &WaterSim,
) -> Result<Profile, String> {
    let n = xz.len();
    let mut s = vec![0.0f32; n];
    for i in 1..n {
        s[i] = s[i - 1] + xz[i - 1].distance(xz[i]);
    }
    let total = s[n - 1];
    if let [Some(a), Some(b)] = ends {
        let need = (b - a).abs() / total.max(1e-3);
        if (b - a).abs() > max_rise(total) {
            return Err(format!(
                "Слишком круто: перепад {:.0} м на {:.0} м, уклон {:.0}% (не больше {:.0}%). Попробуйте объезд (Tab)",
                (b - a).abs(),
                total,
                need * 100.0,
                MAX_GRADE * 100.0
            ));
        }
    }

    // Ground, water and station weights.
    let mut ground = vec![0.0f32; n];
    let mut wet = vec![false; n];
    let mut surface = vec![f32::MIN; n];
    let mut weight = vec![0.0f32; n];
    let mut flood = vec![f32::MIN; n];
    for i in 0..n {
        let p = xz[i];
        ground[i] = hm.height_at(p);
        let dir = (xz[(i + 1).min(n - 1)] - xz[i.saturating_sub(1)]).normalize_or(Vec2::X);
        for o in [0.0, WATER_CHECK, -WATER_CHECK] {
            let q = p + dir.perp() * o;
            if water.is_wet(q) {
                wet[i] = true;
                surface[i] = surface[i].max(hm.height_at(q) + water.depth_at(q));
            }
        }
        // Highest water surface around the station.
        for r in [0.0, FLOOD_RADIUS * 0.5, FLOOD_RADIUS] {
            for k in 0..if r == 0.0 { 1 } else { 8 } {
                let q = p + Vec2::from_angle(k as f32 * std::f32::consts::FRAC_PI_4) * r;
                if water.is_wet(q) {
                    flood[i] = flood[i].max(hm.height_at(q) + water.depth_at(q));
                }
            }
        }
        let prev = if i > 0 { s[i] - s[i - 1] } else { 0.0 };
        let next = if i + 1 < n { s[i + 1] - s[i] } else { 0.0 };
        weight[i] = (prev + next) * 0.5;
    }

    // Height levels.
    let mut lo = ground.iter().copied().fold(f32::MAX, f32::min) - 30.0;
    let mut hi = ground.iter().zip(&surface).map(|(g, w)| g.max(*w)).fold(f32::MIN, f32::max) + 20.0;
    for h in ends.iter().flatten().chain(pins.iter().flatten().map(|p| &p.height)) {
        lo = lo.min(*h - 1.0);
        hi = hi.max(*h + SEPARATION + 1.0);
    }
    let levels = (((hi - lo) / DY).ceil() as usize + 1).min(4000);
    let level_y = |k: usize| lo + k as f32 * DY;
    let level_of = |y: f32| ((y - lo) / DY).round().clamp(0.0, levels as f32 - 1.0) as usize;

    let station_cost = |i: usize, k: usize, t: usize| -> f32 {
        let y = level_y(k);
        let d = y - ground[i];
        let span = SPANS[t];
        let end = if i == 0 { Some(ends[0]) } else if i == n - 1 { Some(ends[1]) } else { None };
        if let Some(fixed) = end {
            if span != Span::Ground {
                return f32::INFINITY;
            }
            if let Some(h) = fixed
                && k != level_of(h)
            {
                return f32::INFINITY;
            }
        }
        if let Some(pin) = pins[i] {
            let at_junction = pin.junction && span == Span::Ground && (y - pin.height).abs() <= DY * 0.51;
            if !at_junction && (y - pin.height).abs() < SEPARATION {
                return f32::INFINITY;
            }
        }
        let w = weight[i].max(0.5);
        match span {
            Span::Ground => {
                if wet[i] || d > MAX_FILL || d < -MAX_CUT || y < flood[i] + FLOOD_MARGIN {
                    f32::INFINITY
                } else {
                    w * (PRICE_ROAD + PRICE_EARTH * d * d)
                }
            }
            Span::Tunnel => {
                if d > -TUNNEL_COVER {
                    f32::INFINITY
                } else {
                    w * PRICE_TUNNEL
                }
            }
            Span::Bridge => {
                let base = if wet[i] { surface[i].max(ground[i]) } else { ground[i] };
                if y < base + BRIDGE_CLEARANCE { f32::INFINITY } else { w * PRICE_BRIDGE }
            }
        }
    };
    let transition = |from: usize, to: usize| -> f32 {
        match (SPANS[from], SPANS[to]) {
            (a, b) if a == b => 0.0,
            (Span::Ground, Span::Tunnel) | (Span::Tunnel, Span::Ground) => PRICE_PORTAL,
            (Span::Ground, Span::Bridge) | (Span::Bridge, Span::Ground) => PRICE_ABUTMENT,
            _ => f32::INFINITY,
        }
    };

    // Landings: near the ends and where the road may form a junction it runs almost level.
    let mut marks: Vec<f32> = vec![0.0, total];
    marks.extend((0..n).filter(|&i| pins[i].is_some_and(|p| p.junction)).map(|i| s[i]));
    let landing: Vec<bool> = (0..n).map(|i| marks.iter().any(|m| (s[i] - m).abs() < LANDING)).collect();

    // Dynamic programming over (station, level, span).
    let width = levels * 3;
    let mut cur = vec![f32::INFINITY; width];
    let mut back = vec![0u8; n * width];
    for k in 0..levels {
        cur[k * 3] = station_cost(0, k, 0);
    }
    let mut next = vec![f32::INFINITY; width];
    for i in 1..n {
        let ds = s[i] - s[i - 1];
        let grade = if landing[i] && landing[i - 1] { LANDING_GRADE } else { MAX_GRADE };
        let kmax = ((grade * ds / DY + 1e-3).floor() as i32).clamp(0, 8);
        // Levels reachable at all from the previous station.
        let (mut kmin_prev, mut kmax_prev) = (usize::MAX, 0);
        for k in 0..levels {
            if cur[k * 3..k * 3 + 3].iter().any(|c| c.is_finite()) {
                kmin_prev = kmin_prev.min(k);
                kmax_prev = kmax_prev.max(k);
            }
        }
        next.fill(f32::INFINITY);
        if kmin_prev == usize::MAX {
            break;
        }
        let k_from = kmin_prev.saturating_sub(kmax as usize);
        let k_to = (kmax_prev + kmax as usize).min(levels - 1);
        for k in k_from..=k_to {
            for t in 0..3 {
                let c = station_cost(i, k, t);
                if !c.is_finite() {
                    continue;
                }
                let mut best = f32::INFINITY;
                let mut best_code = 0u8;
                for dk in -kmax..=kmax {
                    let kp = k as i32 - dk;
                    if kp < 0 || kp >= levels as i32 {
                        continue;
                    }
                    let base = kp as usize * 3;
                    for tp in 0..3 {
                        let v = cur[base + tp] + transition(tp, t);
                        if v < best {
                            best = v;
                            best_code = ((dk + 8) * 3 + tp as i32) as u8;
                        }
                    }
                }
                if best.is_finite() {
                    next[k * 3 + t] = best + c;
                    back[i * width + k * 3 + t] = best_code;
                }
            }
        }
        std::mem::swap(&mut cur, &mut next);
    }
    let Some((mut k, _)) = (0..levels)
        .map(|k| (k, cur[k * 3]))
        .filter(|(_, c)| c.is_finite())
        .min_by(|a, b| a.1.total_cmp(&b.1))
    else {
        return Err("Здесь дорогу не проложить: мешают рельеф или вода. Попробуйте объезд (Tab) или другую точку".into());
    };

    let mut heights = vec![0.0f32; n];
    let mut stations = vec![Span::Ground; n];
    let mut t = 0usize;
    for i in (0..n).rev() {
        heights[i] = level_y(k);
        stations[i] = SPANS[t];
        if i == 0 {
            break;
        }
        let code = back[i * width + k * 3 + t] as i32;
        let (dk, tp) = (code / 3 - 8, (code % 3) as usize);
        k = (k as i32 - dk) as usize;
        t = tp;
    }

    // Exact heights where the road meets other roads.
    let mut fixed: Vec<(f32, f32)> = Vec::new();
    for i in 0..n {
        let h = if i == 0 {
            Some(ends[0].unwrap_or(heights[0]))
        } else if i == n - 1 {
            Some(ends[1].unwrap_or(heights[n - 1]))
        } else {
            pins[i].filter(|p| p.junction && stations[i] == Span::Ground).map(|p| p.height)
        };
        if let Some(h) = h {
            heights[i] = h;
            fixed.push((s[i], h));
        }
    }
    // Vertical curves: average out the kinks (keeps the grade limit), then hold the fixed
    // heights exactly with cones of the maximum grade around them.
    let is_fixed: Vec<bool> = (0..n).map(|i| fixed.iter().any(|&(sf, _)| sf == s[i])).collect();
    for _ in 0..3 {
        let src = heights.clone();
        for i in 1..n - 1 {
            // Symmetric window, narrower near the ends.
            let r = 3.min(i).min(n - 1 - i);
            heights[i] = src[i - r..=i + r].iter().sum::<f32>() / (2 * r + 1) as f32;
        }
        for i in 0..n {
            for &(sf, h) in &fixed {
                let ds = (s[i] - sf).abs();
                let reach = LANDING_GRADE * ds.min(LANDING) + MAX_GRADE * (ds - LANDING).max(0.0);
                heights[i] = heights[i].clamp(h - reach, h + reach);
            }
        }
    }
    // Uneven station spacing can leave a piece slightly too steep: relax those.
    for _ in 0..100 {
        let mut worst = 0.0f32;
        for i in 0..n - 1 {
            let limit = MAX_GRADE * (s[i + 1] - s[i]);
            let dh = heights[i + 1] - heights[i];
            let excess = dh.abs() - limit;
            if excess <= 1e-4 {
                continue;
            }
            worst = worst.max(excess);
            let fix = excess * dh.signum();
            match (is_fixed[i], is_fixed[i + 1]) {
                (false, false) => {
                    heights[i] += fix * 0.5;
                    heights[i + 1] -= fix * 0.5;
                }
                (true, false) => heights[i + 1] -= fix,
                (false, true) => heights[i] += fix,
                (true, true) => {}
            }
        }
        if worst <= 1e-4 {
            break;
        }
    }

    let pieces = (0..n - 1)
        .map(|i| match (stations[i], stations[i + 1]) {
            (Span::Ground, other) | (other, Span::Ground) => other,
            (a, _) => a,
        })
        .collect();
    Ok(Profile { heights, stations, pieces })
}
