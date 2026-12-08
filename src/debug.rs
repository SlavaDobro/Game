//! Screenshots (F12) and a scripted demo used to check the game without a human at the mouse.
//!
//! `DOLINA_DEMO=1 cargo run` builds a small road network through the same code path as the
//! road tool, takes screenshots from several camera angles into `screenshots/` and exits.

use bevy::{
    prelude::*,
    render::view::screenshot::{Screenshot, save_to_disk},
};

use crate::camera::RtsCamera;
use crate::economy::Budget;
use crate::road_route::Span;
use crate::roads::{RoadNetwork, RouteMode, TerrainEdited};
use crate::terrain::{DirtyChunks, Heightmap};
use crate::tools::{build_road, demolish_road};

pub struct DebugPlugin;

impl Plugin for DebugPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Update, screenshot_on_f12);
        if std::env::var("DOLINA_DEMO").is_ok() {
            app.add_systems(Update, demo_script);
        }
    }
}

fn screenshot_on_f12(mut commands: Commands, keys: Res<ButtonInput<KeyCode>>) {
    if keys.just_pressed(KeyCode::F12) {
        let _ = std::fs::create_dir_all("screenshots");
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        commands
            .spawn(Screenshot::primary_window())
            .observe(save_to_disk(format!("screenshots/shot-{stamp}.png")));
    }
}

/// Demo roads: (from, to) pairs in world XZ and how to route them, drawn one after another.
const DEMO_ROADS: &[((f32, f32), (f32, f32), RouteMode)] = &[
    // Main street along the valley, east of the river.
    ((60.0, -160.0), (70.0, 40.0), RouteMode::Direct),
    ((70.0, 40.0), (55.0, 230.0), RouteMode::Direct),
    // Cross streets.
    ((10.0, -60.0), (190.0, -70.0), RouteMode::Direct),
    ((30.0, 120.0), (200.0, 135.0), RouteMode::Direct),
    ((140.0, -150.0), (150.0, 220.0), RouteMode::Direct),
    // A road climbing into the hills (gets a cut / embankment).
    ((150.0, 220.0), (300.0, 300.0), RouteMode::Direct),
    // Across the river: a bridge.
    ((10.0, 40.0), (-120.0, 40.0), RouteMode::Direct),
    // Through the southern mountains: a tunnel.
    ((-40.0, -404.0), (179.0, -366.0), RouteMode::Direct),
    // Over the same range, around the peak: a detour along the slopes.
    ((88.0, -196.0), (59.0, -426.0), RouteMode::Detour),
];

#[allow(clippy::too_many_arguments)]
fn demo_script(
    mut frame: Local<u32>,
    mut portals: Local<Vec<(Vec3, Vec3)>>,
    mut abutments: Local<Vec<(Vec3, Vec3)>>,
    mut net: ResMut<RoadNetwork>,
    mut heightmap: ResMut<Heightmap>,
    mut dirty: ResMut<DirtyChunks>,
    mut budget: ResMut<Budget>,
    mut edited: MessageWriter<TerrainEdited>,
    mut cams: Query<&mut RtsCamera>,
    mut commands: Commands,
    mut exit: MessageWriter<AppExit>,
    water: Res<crate::water::WaterSim>,
    people: Query<(&crate::people::Person, &Transform)>,
    cars: Query<(&crate::traffic::Car, &Transform)>,
) {
    *frame += 1;
    // The first seconds go to compiling shaders (sky, terrain, SSAO, TAA): the screen is blank
    // until then, so the script starts later.
    let f = frame.saturating_sub(150);
    let shot = |commands: &mut Commands, name: &str| {
        let _ = std::fs::create_dir_all("screenshots");
        commands
            .spawn(Screenshot::primary_window())
            .observe(save_to_disk(format!("screenshots/{name}.png")));
    };
    let Ok(mut cam) = cams.single_mut() else {
        return;
    };
    let ground = |hm: &Heightmap, x: f32, z: f32| Vec3::new(x, hm.height_at(Vec2::new(x, z)), z);

    match f {
        30 => {
            cam.snap_to(ground(&heightmap, 0.0, 0.0), 0.5, 0.9, 1100.0);
        }
        60 => shot(&mut commands, "01-overview"),
        70 => {
            for &((x0, z0), (x1, z1), mode) in DEMO_ROADS {
                let start = net.snap(Vec2::new(x0, z0), &heightmap);
                let end = net.snap(Vec2::new(x1, z1), &heightmap);
                let t = std::time::Instant::now();
                let plan = net.plan_route(start, end, mode, &heightmap, &water, budget.money);
                let ms = t.elapsed().as_secs_f32() * 1000.0;
                match &plan.error {
                    None => {
                        // Tunnel mouths, for the close-up: position and outward direction.
                        for (i, w) in plan.spans.windows(2).enumerate() {
                            let p = plan.path[i + 1];
                            if w[0] == Span::Ground && w[1] == Span::Tunnel {
                                portals.push((p, (plan.path[i] - p).normalize()));
                            }
                            if w[0] == Span::Ground && w[1] == Span::Bridge {
                                abutments.push((p, (plan.path[i] - p).normalize()));
                            }
                            if w[0] == Span::Tunnel && w[1] == Span::Ground {
                                portals.push((p, (plan.path[i + 2] - p).normalize()));
                            }
                        }
                        build_road(&mut net, &mut heightmap, &mut dirty, &mut budget, &mut edited, &plan);
                        info!("demo road ({x0},{z0})->({x1},{z1}) {mode:?} built in {ms:.1} ms: {}", plan.summary());
                    }
                    Some(e) => info!("demo road ({x0},{z0})->({x1},{z1}) {mode:?} rejected ({ms:.1} ms): {e}"),
                }
            }
            cam.snap_to(ground(&heightmap, 100.0, 40.0), 0.7, 0.75, 380.0);
        }
        100 => shot(&mut commands, "02-roads"),
        110 => cam.snap_to(ground(&heightmap, 145.0, -65.0), 2.3, 0.6, 70.0),
        140 => shot(&mut commands, "03-junction"),
        150 => cam.snap_to(ground(&heightmap, 230.0, 262.0), -0.6, 0.45, 120.0),
        180 => shot(&mut commands, "04-hill-road"),
        185 => {
            // Bulldoze the hill road: the ground must return to its natural shape.
            let money = budget.money;
            match net.segment_near(Vec2::new(225.0, 260.0), 60.0) {
                Some(seg) => {
                    let r = demolish_road(&mut net, &mut heightmap, &mut dirty, &mut budget, seg);
                    info!("demo bulldoze: {r:?}, money {money} -> {}", budget.money);
                }
                None => info!("demo bulldoze: no road found"),
            }
        }
        188 => shot(&mut commands, "04b-hill-road-removed"),
        190 => cam.snap_to(ground(&heightmap, -60.0, -350.0), 3.4, 0.35, 420.0),
        220 => shot(&mut commands, "05-mountains"),
        // The river: two frames a moment apart show the ripples drifting with the flow.
        230 => {
            cam.snap_to(ground(&heightmap, -75.0, 60.0), 0.9, 0.55, 110.0);
            // Deepest point across the river at a few stations: depth and speed.
            for z in [-300.0f32, -200.0, -100.0, 0.0, 100.0, 200.0, 300.0, 400.0] {
                let best = (-200..=100)
                    .map(|x| Vec2::new(x as f32 * 2.0, z))
                    .max_by(|a, b| water.depth_at(*a).total_cmp(&water.depth_at(*b)))
                    .unwrap();
                let g = crate::terrain::to_grid(best).round();
                let (i, j) = (g.x as usize, g.y as usize);
                let v = water.velocity[j * crate::terrain::Heightmap::SIDE + i];
                info!("river z={z}: x={:.0} depth {:.2} m, speed {:.2} m/s", best.x, water.depth_at(best), v.length());
            }
        }
        270 => shot(&mut commands, "06-river-a"),
        285 => shot(&mut commands, "06-river-b"),
        295 => cam.snap_to(ground(&heightmap, -20.0, -300.0), 2.6, 0.6, 220.0),
        330 => shot(&mut commands, "07-spring"),
        335 => cam.snap_to(ground(&heightmap, 60.0, 120.0), 0.8, 0.22, 55.0),
        365 => shot(&mut commands, "08-forest-close"),
        370 => cam.snap_to(ground(&heightmap, 60.0, 120.0), 0.8, 0.5, 160.0),
        400 => shot(&mut commands, "09-forest-above"),
        410 => cam.snap_to(ground(&heightmap, -55.0, 40.0), 0.6, 0.4, 130.0),
        440 => shot(&mut commands, "10-bridge"),
        445 => cam.snap_to(ground(&heightmap, 80.0, -340.0), 0.2, 0.75, 520.0),
        475 => shot(&mut commands, "11-mountain-roads"),
        480 => {
            if let Some(&(p, out)) = portals.first() {
                cam.snap_to(p, out.x.atan2(out.z), 0.3, 70.0);
            }
        }
        510 => shot(&mut commands, "12-tunnel-portal"),
        515 => {
            if let Some(&(p, out)) = portals.get(1) {
                cam.snap_to(p, out.x.atan2(out.z), 0.3, 70.0);
            }
        }
        545 => shot(&mut commands, "13-tunnel-portal-2"),
        // Close-ups where the road meets the ground: bridge end, dead end, junction.
        550 => {
            if let Some(&(p, out)) = abutments.first() {
                cam.snap_to(p, out.x.atan2(out.z) + 0.5, 0.5, 40.0);
            }
        }
        580 => shot(&mut commands, "14-bridge-end"),
        585 => cam.snap_to(ground(&heightmap, -120.0, 40.0), 1.2, 0.5, 35.0),
        615 => shot(&mut commands, "15-dead-end"),
        620 => cam.snap_to(ground(&heightmap, 66.0, -64.0), 2.0, 0.55, 45.0),
        650 => shot(&mut commands, "16-junction"),
        655 => cam.snap_to(ground(&heightmap, 150.0, 130.0), 0.4, 0.6, 50.0),
        685 => shot(&mut commands, "17-junction-2"),
        // The townspeople, from the front and from above.
        690 | 725 | 760 => {
            let (key, yaw, pitch, dist) = match f {
                690 => ("man", 0.5, 0.22, 6.0),
                725 => ("child", -0.6, 0.3, 6.5),
                _ => ("woman", 2.4, 0.75, 22.0),
            };
            if let Some((_, tf)) = people.iter().find(|(p, _)| p.key() == key) {
                let facing = tf.rotation * Vec3::Z;
                info!("{key} at {:.1} on the sidewalk", tf.translation);
                cam.snap_to(tf.translation + Vec3::Y * 1.0 + facing * 1.5, facing.x.atan2(facing.z) + yaw, pitch, dist);
            }
        }
        720 => shot(&mut commands, "18-man"),
        755 => shot(&mut commands, "19-child"),
        790 => shot(&mut commands, "20-family"),
        // Traffic: each body style close up, then a junction from above.
        795 | 830 | 865 => {
            let (key, yaw, pitch, dist) = match f {
                795 => ("classic", 0.7, 0.2, 9.0),
                830 => ("wedge", -0.8, 0.25, 9.0),
                _ => ("modern", 2.3, 0.22, 9.0),
            };
            let n = cars.iter().count();
            if let Some((car, tf)) = cars.iter().find(|(c, _)| c.key() == key) {
                let facing = tf.rotation * Vec3::X;
                info!("{n} cars; {key} ({}) at {:.1}", car.paint(), tf.translation);
                cam.snap_to(tf.translation + Vec3::Y * 0.8, facing.x.atan2(facing.z) + yaw, pitch, dist);
            }
        }
        800 => shot(&mut commands, "21-classic"),
        835 => shot(&mut commands, "22-wedge"),
        870 => shot(&mut commands, "23-modern"),
        875 => cam.snap_to(ground(&heightmap, 66.0, -64.0), 2.0, 0.75, 70.0),
        905 => shot(&mut commands, "24-traffic"),
        910 => {
            exit.write(AppExit::Success);
        }
        _ => {}
    }
}
