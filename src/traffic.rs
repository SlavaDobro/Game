//! Cars (built in Blender by tools/blender/cars_generate.py) driving on the roads.
//!
//! Three body styles: a boxy 1980s saloon, a 1990s wedge and a modern saloon. Every car is a
//! body and four wheel nodes sharing one palette material; paint colours are separate
//! copies of that palette whose paint row is filled with one colour, so any body in any
//! colour is still one material per car.
//!
//! A car keeps a lane cursor: a segment, a distance along it and a direction. It drives on
//! the right-hand lane, in legs like the townspeople walk:
//! - along the lane up to a junction plate or the end of the road;
//! - across a junction plate on a curve into another road, picked at random;
//! - round the turning circle of a dead end, back the other way.
//!
//! Cars go through tunnels and over bridges, slow down for turns and keep their distance to
//! the car ahead.

use bevy::{
    asset::RenderAssetUsages,
    image::{ImageSampler, ImageSamplerDescriptor},
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
    world_serialization::{WorldAsset, WorldAssetRoot, WorldInstanceReady},
};

use crate::roads::{self, Centerline, NodeId, NodeStyle, RoadNetwork, SegId, ASPHALT_Y};
use crate::terrain::assets_dir;

pub struct TrafficPlugin;

impl Plugin for TrafficPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, load_cars)
            .add_systems(Update, (spawn_cars, follow_road_changes, drive, spin_wheels).chain());
    }
}

/// Body styles, as exported by the Blender script.
const KINDS: [&str; 3] = ["classic", "wedge", "modern"];
/// Paint columns of the palette's first row, in order.
const PAINTS: [&str; 8] = ["white", "beige", "silver", "cherry", "blue", "green", "black", "sky"];
/// How often each paint turns up (white and silver cars are the most common).
const PAINT_WEIGHTS: [f32; 8] = [3.0, 1.5, 3.0, 1.2, 1.0, 1.0, 1.5, 0.6];

/// Middle of the right-hand lane from the centreline, m.
const LANE: f32 = 1.8;
/// Cruising speed in town, m/s (about 40 km/h).
const CRUISE: f32 = 11.0;
/// Speed through a junction turn, m/s.
const TURN_SPEED: f32 = 5.5;
/// Speed round a dead end, m/s.
const U_TURN_SPEED: f32 = 3.5;
const ACCEL: f32 = 2.5;
const BRAKE: f32 = 4.5;
/// Gap kept to the car ahead (bumper to bumper, roughly), m.
const GAP: f32 = 7.0;
/// One car per this much road, up to `MAX_CARS`.
const ROAD_PER_CAR: f32 = 70.0;
const MAX_CARS: usize = 60;

struct KindAssets {
    scene: Handle<WorldAsset>,
    wheel_r: f32,
}

#[derive(Resource)]
struct CarAssets {
    kinds: Vec<KindAssets>,
    /// One palette material per paint colour.
    paints: Vec<Handle<StandardMaterial>>,
}

#[derive(Component)]
pub struct Car {
    kind: usize,
    paint: usize,
    lane: Lane,
    leg: Leg,
    speed: f32,
    yaw: f32,
    pitch: f32,
    /// Distance driven, m (turns the wheels).
    travelled: f32,
    wheels: Vec<(Entity, Quat)>,
    rng: u32,
}

impl Car {
    pub fn key(&self) -> &'static str {
        KINDS[self.kind]
    }

    pub fn paint(&self) -> &'static str {
        PAINTS[self.paint]
    }
}

/// Where a car is on the roads once the current leg is driven.
#[derive(Clone, Copy)]
struct Lane {
    seg: SegId,
    /// Distance along the segment from its `a` end.
    s: f32,
    /// +1 driving towards `b`, -1 towards `a`.
    dir: f32,
}

#[derive(Default)]
struct Leg {
    points: Vec<Vec3>,
    next: usize,
    /// Speed limit on this leg and at its end (for the next leg), m/s.
    limit: f32,
    end_limit: f32,
}

impl Leg {
    fn remaining(&self, from: Vec3) -> f32 {
        let mut d = 0.0;
        let mut p = from;
        for &q in &self.points[self.next.min(self.points.len())..] {
            d += p.distance(q);
            p = q;
        }
        d
    }
}

fn load_cars(mut commands: Commands, asset_server: Res<AssetServer>, mut materials: ResMut<Assets<StandardMaterial>>, mut images: ResMut<Assets<Image>>) {
    let info = read_info();
    let kinds = KINDS
        .iter()
        .map(|key| KindAssets {
            scene: asset_server.load(GltfAssetLabel::Scene(0).from_asset(format!("models/cars/{key}.glb"))),
            wheel_r: info.iter().find(|(k, _)| k == key).map_or(0.29, |&(_, r)| r),
        })
        .collect();
    let colour = image::open(assets_dir().join("textures/cars/palette.png")).expect("car palette").to_rgba8();
    let mr = image::open(assets_dir().join("textures/cars/palette_mr.png")).expect("car palette").to_rgba8();
    let paints = (0..PAINTS.len() as u32)
        .map(|col| {
            materials.add(StandardMaterial {
                base_color_texture: Some(images.add(paint_image(&colour, col, TextureFormat::Rgba8UnormSrgb))),
                metallic_roughness_texture: Some(images.add(paint_image(&mr, col, TextureFormat::Rgba8Unorm))),
                // The texture carries both.
                metallic: 1.0,
                perceptual_roughness: 1.0,
                ..default()
            })
        })
        .collect();
    commands.insert_resource(CarAssets { kinds, paints });
}

/// The palette with its whole paint row (row 0) in the colour of column `col`. Every face
/// samples the middle of one flat swatch, so no filtering or mipmaps are needed.
fn paint_image(src: &image::RgbaImage, col: u32, format: TextureFormat) -> Image {
    let mut img = src.clone();
    let cell = img.width() / 8;
    let swatch = *src.get_pixel(col * cell + cell / 2, cell / 2);
    for y in 0..cell {
        for x in 0..img.width() {
            img.put_pixel(x, y, swatch);
        }
    }
    let mut image = Image::new(
        Extent3d { width: img.width(), height: img.height(), depth_or_array_layers: 1 },
        TextureDimension::D2,
        img.into_raw(),
        format,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor::nearest());
    image
}

/// "<key> <wheel radius> ..." lines written next to the models by the Blender script.
fn read_info() -> Vec<(String, f32)> {
    let text = std::fs::read_to_string(assets_dir().join("models/cars/cars.txt")).unwrap_or_default();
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

/// Where cars drive on segment `id`: from the junction plate (or the road's end) at `a` to the
/// one at `b`.
fn lane_range(net: &RoadNetwork, id: SegId) -> (f32, f32) {
    let seg = &net.segments[&id];
    (roads::sidewalk_trim(net, seg.a), seg.length() - roads::sidewalk_trim(net, seg.b))
}

fn lane_point(line: &Centerline, s: f32, dir: f32) -> Vec3 {
    line.point(s, LANE * dir, ASPHALT_Y)
}

/// Keeps about one car per `ROAD_PER_CAR` metres of road: adds one a frame where the lane is
/// clear, removes the extra ones when roads are demolished.
fn spawn_cars(
    mut commands: Commands,
    assets: Option<Res<CarAssets>>,
    net: Res<RoadNetwork>,
    cars: Query<(Entity, &Transform), With<Car>>,
    mut seed: Local<u32>,
) {
    let Some(assets) = assets else { return };
    if *seed == 0 {
        *seed = 0x2545_F491;
    }
    let total: f32 = net.segments.values().map(|s| s.length()).sum();
    let want = ((total / ROAD_PER_CAR) as usize).min(MAX_CARS);
    let have = cars.iter().count();
    if have > want {
        for (e, _) in cars.iter().take(have - want) {
            commands.entity(e).despawn();
        }
        return;
    }
    if have == want {
        return;
    }
    // A random point on the network, weighted by length.
    let mut pick = random(&mut seed) * total;
    let Some((&seg, _)) = net.segments.iter().find(|(_, s)| {
        pick -= s.length();
        pick <= 0.0
    }) else {
        return;
    };
    let (lo, hi) = lane_range(&net, seg);
    if hi - lo < 8.0 {
        return;
    }
    let s = lo + 2.0 + random(&mut seed) * (hi - lo - 4.0);
    let dir = if random(&mut seed) < 0.5 { 1.0 } else { -1.0 };
    let line = Centerline::for_segment(&net, seg);
    let pos = lane_point(&line, s, dir);
    if cars.iter().any(|(_, tf)| tf.translation.distance_squared(pos) < 14.0 * 14.0) {
        return;
    }
    let ahead = lane_point(&line, s + dir, dir) - pos;
    let yaw = (-ahead.z).atan2(ahead.x);
    let kind = (random(&mut seed) * KINDS.len() as f32) as usize % KINDS.len();
    let paint = weighted(&PAINT_WEIGHTS, random(&mut seed));
    commands
        .spawn((
            Name::new(format!("Машина {}", KINDS[kind])),
            Car {
                kind,
                paint,
                lane: Lane { seg, s, dir },
                leg: Leg::default(),
                speed: CRUISE * 0.5,
                yaw,
                pitch: 0.0,
                travelled: 0.0,
                wheels: Vec::new(),
                rng: *seed ^ 0x9E37_79B9,
            },
            Transform::from_translation(pos).with_rotation(Quat::from_rotation_y(yaw)),
            Visibility::default(),
            WorldAssetRoot(assets.kinds[kind].scene.clone()),
        ))
        .observe(on_car_ready);
}

fn weighted(weights: &[f32], r: f32) -> usize {
    let mut x = r * weights.iter().sum::<f32>();
    for (i, w) in weights.iter().enumerate() {
        x -= w;
        if x <= 0.0 {
            return i;
        }
    }
    weights.len() - 1
}

/// Paints the car and finds its wheels.
fn on_car_ready(
    ready: On<WorldInstanceReady>,
    mut commands: Commands,
    assets: Res<CarAssets>,
    mut cars: Query<&mut Car>,
    children: Query<&Children>,
    names: Query<(&Name, &Transform)>,
    meshes: Query<(), With<Mesh3d>>,
) {
    let Ok(mut car) = cars.get_mut(ready.entity) else { return };
    let material = assets.paints[car.paint].clone();
    for child in children.iter_descendants(ready.entity) {
        if meshes.contains(child) {
            commands.entity(child).insert(MeshMaterial3d(material.clone()));
        }
        if let Ok((name, tf)) = names.get(child) {
            if name.as_str().starts_with("Wheel_") {
                car.wheels.push((child, tf.rotation));
            }
        }
    }
}

/// After any road change, every car moves to the nearest lane (its segment may be gone or
/// split), or leaves if no road is left nearby.
fn follow_road_changes(mut commands: Commands, net: Res<RoadNetwork>, mut cars: Query<(Entity, &mut Car, &Transform)>) {
    if !net.is_changed() || net.is_added() {
        return;
    }
    for (e, mut car, tf) in &mut cars {
        let Some(seg) = net.segment_near(tf.translation.xz(), 30.0) else {
            commands.entity(e).despawn();
            continue;
        };
        let line = Centerline::for_segment(&net, seg);
        let (along, _, _, _) = net.segments[&seg].closest(tf.translation.xz());
        let (lo, hi) = lane_range(&net, seg);
        let s = along.clamp(lo, hi.max(lo));
        let (p0, _) = line.at(s);
        let (p1, _) = line.at(s + 1.0);
        let heading = Vec2::new(car.yaw.cos(), -car.yaw.sin());
        let dir = if (p1 - p0).xz().dot(heading) >= 0.0 { 1.0 } else { -1.0 };
        car.lane = Lane { seg, s, dir };
        car.leg = Leg { points: vec![lane_point(&line, s, dir)], next: 0, limit: U_TURN_SPEED, end_limit: U_TURN_SPEED };
    }
}

// ---------------------------------------------------------------------------------------------
// Driving
// ---------------------------------------------------------------------------------------------

fn drive(time: Res<Time>, net: Res<RoadNetwork>, mut cars: Query<(&mut Car, &mut Transform)>) {
    let dt = time.delta_secs().min(0.1);
    // Positions and headings first, to keep a distance to whoever is ahead.
    let others: Vec<(Vec3, Vec2)> = cars.iter().map(|(c, tf)| (tf.translation, Vec2::new(c.yaw.cos(), -c.yaw.sin()))).collect();
    for (mut car, mut tf) in &mut cars {
        let car = &mut *car;
        let pos = tf.translation;
        let heading = Vec2::new(car.yaw.cos(), -car.yaw.sin());
        // Closest car ahead in this lane, going the same way.
        let mut gap = f32::INFINITY;
        for &(p, h) in &others {
            let d = (p - pos).xz();
            let along = d.dot(heading);
            if along > 0.1 && d.perp_dot(heading).abs() < 1.6 && h.dot(heading) > 0.3 && (p.y - pos.y).abs() < 3.0 {
                gap = gap.min(along);
            }
        }
        let mut target = car.leg.limit;
        let left = car.leg.remaining(pos);
        target = target.min((car.leg.end_limit * car.leg.end_limit + 2.0 * BRAKE * 0.6 * left).sqrt());
        if gap.is_finite() {
            let room = (gap - 4.5 - GAP).max(0.0);
            target = target.min((2.0 * BRAKE * 0.6 * room).sqrt());
        }
        car.speed = if target > car.speed { (car.speed + ACCEL * dt).min(target) } else { (car.speed - BRAKE * dt).max(target) };

        let mut budget = car.speed * dt;
        for _ in 0..8 {
            if car.leg.next >= car.leg.points.len() {
                match plan_leg(&net, &mut car.lane, &mut car.rng) {
                    Some(leg) => car.leg = leg,
                    None => break,
                }
                continue;
            }
            let target = car.leg.points[car.leg.next];
            let d = target - tf.translation;
            let dist = d.length();
            if dist <= budget {
                tf.translation = target;
                budget -= dist;
                car.leg.next += 1;
            } else {
                tf.translation += d / dist * budget;
                break;
            }
        }
        // Face along the way the car moved (or towards the next point when standing).
        let moved = tf.translation - pos;
        let look = if moved.xz().length_squared() > 1e-6 {
            moved
        } else {
            car.leg.points.get(car.leg.next).map_or(Vec3::ZERO, |&p| p - tf.translation)
        };
        if look.xz().length_squared() > 1e-6 {
            let want = (-look.z).atan2(look.x);
            let diff = (want - car.yaw + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
            let rate = 1.0 + car.speed * 0.6;
            car.yaw += diff.clamp(-rate * dt, rate * dt);
            let want_pitch = (look.y / look.xz().length()).atan().clamp(-0.2, 0.2);
            car.pitch += (want_pitch - car.pitch) * (dt * 6.0).min(1.0);
        }
        car.travelled += car.speed * dt;
        tf.rotation = Quat::from_rotation_y(car.yaw) * Quat::from_rotation_z(car.pitch);
    }
}

/// Wheels turn with the distance driven (their axles are along the car's local Z).
fn spin_wheels(assets: Option<Res<CarAssets>>, cars: Query<&Car>, mut wheels: Query<&mut Transform, Without<Car>>) {
    let Some(assets) = assets else { return };
    for car in &cars {
        let angle = -(car.travelled / assets.kinds[car.kind].wheel_r) % std::f32::consts::TAU;
        for &(e, base) in &car.wheels {
            if let Ok(mut tf) = wheels.get_mut(e) {
                tf.rotation = base * Quat::from_rotation_z(angle);
            }
        }
    }
}

fn random(rng: &mut u32) -> f32 {
    *rng ^= *rng << 13;
    *rng ^= *rng >> 17;
    *rng ^= *rng << 5;
    (*rng >> 8) as f32 / (1u32 << 24) as f32
}

/// Plans the next leg from lane cursor `c` and moves the cursor to its end. `None` if the
/// segment is gone (the next road change moves the car).
fn plan_leg(net: &RoadNetwork, c: &mut Lane, rng: &mut u32) -> Option<Leg> {
    let seg = net.segments.get(&c.seg)?;
    let line = Centerline::for_segment(net, c.seg);
    let (lo, hi) = lane_range(net, c.seg);
    let end = if c.dir > 0.0 { hi } else { lo };
    let node = if c.dir > 0.0 { seg.b } else { seg.a };
    let style = roads::node_style(net, node);

    if (c.s - end).abs() > 0.05 {
        // Along the lane to the junction or the end of the road.
        let n = ((end - c.s).abs() / 3.0).ceil().max(1.0) as usize;
        let points = (1..=n).map(|k| lane_point(&line, c.s + (end - c.s) * k as f32 / n as f32, c.dir)).collect();
        c.s = end;
        let end_limit = match style {
            NodeStyle::Straight => CRUISE,
            NodeStyle::Junction => TURN_SPEED,
            NodeStyle::End => U_TURN_SPEED,
        };
        return Some(Leg { points, next: 0, limit: CRUISE, end_limit });
    }

    let here = lane_point(&line, c.s, c.dir);
    match style {
        NodeStyle::Straight => {
            let &other = net.nodes[&node].segments.iter().find(|&&s| s != c.seg)?;
            let at_a = net.segments[&other].a == node;
            let s = if at_a { 0.0 } else { net.segments[&other].length() };
            *c = Lane { seg: other, s, dir: if at_a { 1.0 } else { -1.0 } };
            Some(Leg { points: Vec::new(), next: 0, limit: CRUISE, end_limit: CRUISE })
        }
        NodeStyle::End => {
            // Round the turning circle, swinging out a little, back along the other lane.
            let (centre, grad) = roads::node_plane(net, node);
            let start = (here - centre).xz();
            let into_road = net.leaving_dir(c.seg, node);
            let a0 = start.y.atan2(start.x);
            let mid_ccw = Vec2::from_angle(a0 + std::f32::consts::FRAC_PI_2);
            let turn = if mid_ccw.dot(-into_road) >= 0.0 { 1.0 } else { -1.0 };
            let points = (1..=16)
                .map(|k| {
                    let t = k as f32 / 16.0;
                    let a = a0 + turn * std::f32::consts::PI * t;
                    let o = Vec2::from_angle(a) * (LANE + 1.4 * (std::f32::consts::PI * t).sin());
                    Vec3::new(centre.x + o.x, centre.y + grad.dot(o) + ASPHALT_Y, centre.z + o.y)
                })
                .collect();
            c.dir = -c.dir;
            Some(Leg { points, next: 0, limit: U_TURN_SPEED, end_limit: U_TURN_SPEED })
        }
        NodeStyle::Junction => {
            let n = &net.nodes[&node];
            let choices: Vec<SegId> = n.segments.iter().copied().filter(|&s| s != c.seg).collect();
            if choices.is_empty() {
                c.dir = -c.dir;
                return Some(Leg { points: Vec::new(), next: 0, limit: U_TURN_SPEED, end_limit: U_TURN_SPEED });
            }
            let to = choices[(random(rng) * choices.len() as f32) as usize % choices.len()];
            Some(junction_turn(net, node, c, here, to))
        }
    }
}

/// A curve across the junction plate at `node` from the end of the current lane into road `to`.
fn junction_turn(net: &RoadNetwork, node: NodeId, c: &mut Lane, here: Vec3, to: SegId) -> Leg {
    let t_line = Centerline::for_segment(net, to);
    let at_a = net.segments[&to].a == node;
    let (lo, hi) = lane_range(net, to);
    let (s, dir) = if at_a { (lo, 1.0) } else { (hi, -1.0) };
    let there = lane_point(&t_line, s, dir);
    let in_dir = -net.leaving_dir(c.seg, node);
    let out_dir = net.leaving_dir(to, node);
    let reach = here.xz().distance(there.xz()) * 0.45;
    let (p0, p3) = (here.xz(), there.xz());
    let (p1, p2) = (p0 + in_dir * reach, p3 - out_dir * reach);
    let (centre, grad) = roads::node_plane(net, node);
    let steps = ((p0.distance(p3) / 1.0).ceil() as usize).max(4);
    let points = (1..=steps)
        .map(|k| {
            let t = k as f32 / steps as f32;
            let u = 1.0 - t;
            let p = p0 * u * u * u + p1 * 3.0 * u * u * t + p2 * 3.0 * u * t * t + p3 * t * t * t;
            let y = if k == steps { there.y } else { centre.y + grad.dot(p - centre.xz()) + ASPHALT_Y };
            Vec3::new(p.x, y, p.y)
        })
        .collect();
    *c = Lane { seg: to, s, dir };
    Leg { points, next: 0, limit: TURN_SPEED, end_limit: CRUISE }
}
