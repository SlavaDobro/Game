//! Townspeople: a man, a woman and a child (built in Blender by
//! tools/blender/people_generate.py) who walk the sidewalks.
//!
//! A person keeps a sidewalk cursor: a segment, a distance along it, a side and a direction.
//! Walking happens in legs, short polylines of world points:
//! - along the sidewalk, up to a zebra crossing, a tunnel mouth or the end of the sidewalk;
//! - across the road, only on a zebra;
//! - round a junction corner, on the corner sidewalk to the next road;
//! - round the turning circle of a dead end, back along the other side;
//! - a turn on the spot where the sidewalk ends (a tunnel, a corner too narrow for a sidewalk).
//!
//! People never step off the sidewalks except on zebras. Meshes and textures are one skinned
//! mesh and one material per person, so a crowd costs one draw call per person; the walk
//! animation's playback speed is matched to the walking speed so feet don't slide.

use bevy::{
    prelude::*,
    world_serialization::{WorldAsset, WorldAssetRoot, WorldInstanceReady},
};

use crate::road_route::Span;
use crate::roads::{
    self, Centerline, NodeStyle, RoadNetwork, SegId, ASPHALT_Y, SIDEWALK_MID, SIDEWALK_Y,
};
use crate::terrain::assets_dir;
use crate::terrain_material::{cutout_texture, linear_texture};

pub struct PeoplePlugin;

impl Plugin for PeoplePlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, load_people)
            .add_systems(Update, (spawn_people, follow_road_changes, walk).chain());
    }
}

struct Kind {
    key: &'static str,
    name: &'static str,
    /// Walking speed, m/s.
    speed: f32,
}

const KINDS: [Kind; 3] = [
    Kind { key: "man", name: "Мужчина", speed: 1.4 },
    Kind { key: "woman", name: "Женщина", speed: 1.25 },
    // Keeps pace with his mother.
    Kind { key: "child", name: "Ребёнок", speed: 1.25 },
];

/// Chance of taking a zebra crossing when passing one.
const CROSS_CHANCE: f32 = 0.35;
/// How fast people turn to face where they walk, rad/s.
const TURN_RATE: f32 = 5.0;

struct KindAssets {
    scene: Handle<WorldAsset>,
    graph: Handle<AnimationGraph>,
    walk: AnimationNodeIndex,
    material: Handle<StandardMaterial>,
    /// Metres travelled per walk cycle (from the Blender export).
    stride: f32,
}

#[derive(Resource)]
struct PeopleAssets(Vec<KindAssets>);

#[derive(Component)]
pub struct Person {
    kind: usize,
    cursor: Cursor,
    /// Points of the current leg and the index of the one being walked to.
    leg: Vec<Vec3>,
    next: usize,
    yaw: f32,
    rng: u32,
}

impl Person {
    pub fn key(&self) -> &'static str {
        KINDS[self.kind].key
    }
}

/// Where a person is on the sidewalks once the current leg is walked.
#[derive(Clone, Copy)]
struct Cursor {
    seg: SegId,
    /// Distance along the segment from its `a` end.
    s: f32,
    /// Side offset, signed along the segment's side vector.
    lat: f32,
    /// +1 walking towards `b`, -1 towards `a`.
    dir: f32,
    /// A zebra just used or passed up (its distance along), so it isn't considered again.
    skip_zebra: Option<f32>,
}

fn load_people(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mut graphs: ResMut<Assets<AnimationGraph>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    let strides = read_strides();
    let kinds = KINDS
        .iter()
        .map(|k| {
            let path = format!("models/people/{}.glb", k.key);
            let (graph, walk) = AnimationGraph::from_clip(asset_server.load(GltfAssetLabel::Animation(0).from_asset(path.clone())));
            let material = materials.add(StandardMaterial {
                base_color_texture: Some(images.add(cutout_texture(&format!("textures/people/{}_diff.png", k.key), 0.5))),
                normal_map_texture: Some(images.add(linear_texture(&format!("textures/people/{}_nor.png", k.key)))),
                // Hair and eyebrows are cut-outs in the same atlas as the body.
                alpha_mode: AlphaMode::Mask(0.5),
                perceptual_roughness: 0.8,
                double_sided: true,
                cull_mode: None,
                ..default()
            });
            KindAssets {
                scene: asset_server.load(GltfAssetLabel::Scene(0).from_asset(path)),
                graph: graphs.add(graph),
                walk,
                material,
                stride: strides.iter().find(|(key, _)| key == k.key).map_or(1.3, |&(_, s)| s),
            }
        })
        .collect();
    commands.insert_resource(PeopleAssets(kinds));
}

/// "<key> <stride>" lines written next to the models by the Blender script.
fn read_strides() -> Vec<(String, f32)> {
    let path = assets_dir().join("models/people/people.txt");
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    text.lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| {
            let mut it = l.split_whitespace();
            Some((it.next()?.to_string(), it.next()?.parse().ok()?))
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Spawning and road changes
// ---------------------------------------------------------------------------------------------

/// Stretches of sidewalk on segment `id` (distance along, from..to): not in tunnels and not
/// on junction plates.
fn walkable_runs(net: &RoadNetwork, id: SegId, line: &Centerline) -> Vec<(f32, f32)> {
    let seg = &net.segments[&id];
    let (lo, hi) = (roads::sidewalk_trim(net, seg.a), line.len() - roads::sidewalk_trim(net, seg.b));
    let mut runs: Vec<(f32, f32)> = Vec::new();
    for (span, r0, r1) in roads::span_runs(line, &seg.spans) {
        if span == Span::Tunnel {
            continue;
        }
        match runs.last_mut() {
            Some(last) if (last.1 - r0).abs() < 1e-3 => last.1 = r1,
            _ => runs.push((r0, r1)),
        }
    }
    runs.into_iter()
        .map(|(a, b)| (a.max(lo), b.min(hi)))
        .filter(|(a, b)| b - a > 0.5)
        .collect()
}

/// The family appears together on a sidewalk once there is a road long enough.
fn spawn_people(
    mut commands: Commands,
    assets: Option<Res<PeopleAssets>>,
    net: Res<RoadNetwork>,
    people: Query<&Person>,
) {
    let Some(assets) = assets else { return };
    if !people.is_empty() || net.segments.is_empty() {
        return;
    }
    // The longest stretch of sidewalk in the network.
    let mut best: Option<(SegId, f32, f32)> = None;
    for &id in net.segments.keys() {
        let line = Centerline::for_segment(&net, id);
        for (a, b) in walkable_runs(&net, id, &line) {
            if b - a > best.map_or(12.0, |(_, a0, b0)| b0 - a0) {
                best = Some((id, a, b));
            }
        }
    }
    let Some((seg, a, b)) = best else { return };
    let line = Centerline::for_segment(&net, seg);
    let start = (a + b) * 0.5;
    // Man ahead, the child between, the woman behind, all on the same side.
    for (kind, back) in [(0usize, 0.0f32), (1, 2.6), (2, 1.3)] {
        let cursor = Cursor { seg, s: start - back, lat: SIDEWALK_MID, dir: 1.0, skip_zebra: None };
        let pos = line.point(cursor.s, cursor.lat, SIDEWALK_Y);
        let dir = (line.point(cursor.s + 1.0, cursor.lat, 0.0) - line.point(cursor.s, cursor.lat, 0.0)).xz();
        let yaw = dir.x.atan2(dir.y);
        commands
            .spawn((
                Name::new(KINDS[kind].name),
                // The child shares the mother's dice, so he takes the same turns and crossings
                // and follows her.
                Person { kind, cursor, leg: Vec::new(), next: 0, yaw, rng: 0x9E37_79B9 ^ (kind.min(1) as u32 * 7919 + 17) },
                Transform::from_translation(pos).with_rotation(Quat::from_rotation_y(yaw)),
                Visibility::default(),
                WorldAssetRoot(assets.0[kind].scene.clone()),
            ))
            .observe(on_person_ready);
    }
}

/// Starts the walk animation and gives the meshes the person's atlas material.
fn on_person_ready(
    ready: On<WorldInstanceReady>,
    mut commands: Commands,
    assets: Res<PeopleAssets>,
    people: Query<&Person>,
    children: Query<&Children>,
    mut players: Query<&mut AnimationPlayer>,
    meshes: Query<(), With<Mesh3d>>,
) {
    let Ok(person) = people.get(ready.entity) else { return };
    let kind = &assets.0[person.kind];
    let speed = KINDS[person.kind].speed / kind.stride;
    for child in children.iter_descendants(ready.entity) {
        if let Ok(mut player) = players.get_mut(child) {
            // Out of step with each other.
            let phase = (person.kind as f32 * 0.37).fract();
            player.play(kind.walk).repeat().set_speed(speed).seek_to(phase);
            commands.entity(child).insert(AnimationGraphHandle(kind.graph.clone()));
        }
        if meshes.contains(child) {
            commands.entity(child).insert(MeshMaterial3d(kind.material.clone()));
        }
    }
}

/// After any road change, everyone steps back onto the nearest sidewalk (their segment may be
/// gone, split, or have new junctions), or leaves if no road is left nearby.
fn follow_road_changes(mut commands: Commands, net: Res<RoadNetwork>, mut people: Query<(Entity, &mut Person, &Transform)>) {
    if !net.is_changed() || net.is_added() {
        return;
    }
    for (e, mut person, tf) in &mut people {
        match nearest_sidewalk(&net, tf.translation) {
            Some((cursor, point)) => {
                let dir = person.cursor.dir;
                person.cursor = Cursor { dir, ..cursor };
                person.leg = vec![point];
                person.next = 0;
            }
            None => commands.entity(e).despawn(),
        }
    }
}

fn nearest_sidewalk(net: &RoadNetwork, pos: Vec3) -> Option<(Cursor, Vec3)> {
    let seg = net.segment_near(pos.xz(), 40.0)?;
    let line = Centerline::for_segment(net, seg);
    let (along, _, centre, _) = net.segments[&seg].closest(pos.xz());
    let runs = walkable_runs(net, seg, &line);
    let s = runs
        .iter()
        .map(|&(a, b)| along.clamp(a, b))
        .min_by(|x, y| (x - along).abs().total_cmp(&(y - along).abs()))?;
    let (_, side) = line.at(s);
    let lat = SIDEWALK_MID * if (pos - centre).xz().dot(side.xz()) >= 0.0 { 1.0 } else { -1.0 };
    let cursor = Cursor { seg, s, lat, dir: 1.0, skip_zebra: None };
    Some((cursor, line.point(s, lat, SIDEWALK_Y)))
}

// ---------------------------------------------------------------------------------------------
// Walking
// ---------------------------------------------------------------------------------------------

fn walk(time: Res<Time>, net: Res<RoadNetwork>, mut people: Query<(&mut Person, &mut Transform)>) {
    let dt = time.delta_secs().min(0.1);
    for (mut person, mut tf) in &mut people {
        step(&net, &mut person, &mut tf, dt);
    }
}

/// Walks a person for `dt` seconds.
fn step(net: &RoadNetwork, person: &mut Person, tf: &mut Transform, dt: f32) {
    {
        let mut budget = KINDS[person.kind].speed * dt;
        let mut heading = None;
        for _ in 0..8 {
            if person.next >= person.leg.len() {
                match plan_leg(net, &mut person.cursor, &mut person.rng) {
                    Some(leg) => {
                        person.leg = leg;
                        person.next = 0;
                    }
                    None => break,
                }
                continue;
            }
            let target = person.leg[person.next];
            let d = target - tf.translation;
            let dist = d.length();
            if dist > 1e-4 {
                heading = Some(d.xz());
            }
            if dist <= budget {
                tf.translation = target;
                budget -= dist;
                person.next += 1;
            } else {
                tf.translation += d / dist * budget;
                break;
            }
        }
        if let Some(h) = heading.filter(|h| h.length_squared() > 1e-8) {
            let want = h.x.atan2(h.y);
            let diff = (want - person.yaw + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
            person.yaw += diff.clamp(-TURN_RATE * dt, TURN_RATE * dt);
        }
        tf.rotation = Quat::from_rotation_y(person.yaw);
    }
}

fn random(rng: &mut u32) -> f32 {
    *rng ^= *rng << 13;
    *rng ^= *rng >> 17;
    *rng ^= *rng << 5;
    (*rng >> 8) as f32 / (1u32 << 24) as f32
}

/// Plans the next leg from cursor `c` and moves the cursor to its end. `None` if the cursor's
/// segment is gone (the next road change relocates the person).
fn plan_leg(net: &RoadNetwork, c: &mut Cursor, rng: &mut u32) -> Option<Vec<Vec3>> {
    let seg = net.segments.get(&c.seg)?;
    let line = Centerline::for_segment(net, c.seg);
    let runs = walkable_runs(net, c.seg, &line);
    let &(r0, r1) = runs.iter().find(|&&(a, b)| c.s >= a - 0.05 && c.s <= b + 0.05)?;
    let here = line.point(c.s, c.lat, SIDEWALK_Y);
    let end = if c.dir > 0.0 { r1 } else { r0 };

    // A zebra ahead on the way to a junction: stop there and decide.
    let zebras = roads::zebra_centres(net, c.seg);
    let zebra = if c.dir > 0.0 { zebras[1] } else { zebras[0] }
        .filter(|&z| z > r0 && z < r1 && c.skip_zebra.is_none_or(|k| (k - z).abs() > 0.1));
    if let Some(z) = zebra {
        if (c.s - z).abs() < 0.05 {
            c.skip_zebra = Some(z);
            if random(rng) < CROSS_CHANCE {
                let sign = c.lat.signum();
                let curb = roads::ASPHALT_HALF;
                let leg = vec![
                    line.point(z, sign * (curb + 0.25), SIDEWALK_Y),
                    line.point(z, sign * (curb - 0.25), ASPHALT_Y),
                    line.point(z, -sign * (curb - 0.25), ASPHALT_Y),
                    line.point(z, -sign * (curb + 0.25), SIDEWALK_Y),
                    line.point(z, -c.lat, SIDEWALK_Y),
                ];
                c.lat = -c.lat;
                if random(rng) < 0.5 {
                    c.dir = -c.dir;
                }
                return Some(leg);
            }
        } else if (z - c.s) * c.dir > 0.0 {
            return Some(sidewalk_leg(&line, c, z));
        }
    }

    if (c.s - end).abs() > 0.05 {
        return Some(sidewalk_leg(&line, c, end));
    }

    // At the end of the sidewalk.
    let node = if c.dir > 0.0 { seg.b } else { seg.a };
    let at_node = if c.dir > 0.0 {
        end >= line.len() - roads::sidewalk_trim(net, node) - 0.05
    } else {
        end <= roads::sidewalk_trim(net, node) + 0.05
    };
    if !at_node {
        // A tunnel ahead: turn round.
        c.dir = -c.dir;
        c.skip_zebra = None;
        return Some(Vec::new());
    }
    match roads::node_style(net, node) {
        NodeStyle::Straight => {
            let &other = net.nodes[&node].segments.iter().find(|&&s| s != c.seg)?;
            let o_line = Centerline::for_segment(net, other);
            let at_a = net.segments[&other].a == node;
            let s = if at_a { 0.0 } else { o_line.len() };
            let (p, side) = o_line.at(s);
            let lat = SIDEWALK_MID * if (here - p).xz().dot(side.xz()) >= 0.0 { 1.0 } else { -1.0 };
            *c = Cursor { seg: other, s, lat, dir: if at_a { 1.0 } else { -1.0 }, skip_zebra: None };
            Some(Vec::new())
        }
        NodeStyle::End => {
            // Round the turning circle, the far way round, back along the other side.
            let (centre, grad) = roads::node_plane(net, node);
            let start = (here - centre).xz();
            let into_road = net.leaving_dir(c.seg, node);
            let a0 = start.y.atan2(start.x);
            let mid_ccw = Vec2::from_angle(a0 + std::f32::consts::FRAC_PI_2);
            let turn = if mid_ccw.dot(-into_road) >= 0.0 { 1.0 } else { -1.0 };
            let leg = (1..=12)
                .map(|k| {
                    let a = a0 + turn * std::f32::consts::PI * k as f32 / 12.0;
                    let o = Vec2::from_angle(a) * SIDEWALK_MID;
                    Vec3::new(centre.x + o.x, centre.y + grad.dot(o) + SIDEWALK_Y, centre.z + o.y)
                })
                .collect();
            c.lat = -c.lat;
            c.dir = -c.dir;
            c.skip_zebra = None;
            Some(leg)
        }
        NodeStyle::Junction => {
            // Round the corner on this side to the next road, if there is a corner sidewalk.
            let mine = |(s, at, lat): (SegId, f32, f32)| s == c.seg && (at - c.s).abs() < 0.5 && lat * c.lat > 0.0;
            let target = roads::junction_corners(net, node).into_iter().find_map(|k| {
                if mine(k.from) {
                    Some(k.to)
                } else if mine(k.to) {
                    Some(k.from)
                } else {
                    None
                }
            });
            let Some((to_seg, to_s, to_lat)) = target else {
                c.dir = -c.dir;
                c.skip_zebra = None;
                return Some(Vec::new());
            };
            let t_line = Centerline::for_segment(net, to_seg);
            let there = t_line.point(to_s, to_lat, SIDEWALK_Y);
            let steps = (here.distance(there) / 1.0).ceil().max(1.0) as usize;
            let leg = (1..=steps).map(|k| here.lerp(there, k as f32 / steps as f32)).collect();
            let at_a = net.segments[&to_seg].a == node;
            *c = Cursor { seg: to_seg, s: to_s, lat: to_lat, dir: if at_a { 1.0 } else { -1.0 }, skip_zebra: None };
            Some(leg)
        }
    }
}

/// Along the sidewalk from the cursor to distance `to`, through every station between.
fn sidewalk_leg(line: &Centerline, c: &mut Cursor, to: f32) -> Vec<Vec3> {
    let (from, step) = (c.s, 2.0);
    let n = ((to - from).abs() / step).ceil().max(1.0) as usize;
    let leg = (1..=n)
        .map(|k| line.point(from + (to - from) * k as f32 / n as f32, c.lat, SIDEWALK_Y))
        .collect();
    c.s = to;
    leg
}

