//! Sun, sky and vegetation (trees, bushes and rocks modelled in Blender).

use bevy::{
    gltf::{Gltf, GltfMesh},
    light::{Atmosphere, CascadeShadowConfigBuilder, SunDisk, atmosphere::ScatteringMedium, light_consts},
    prelude::*,
};
use noise::{NoiseFn, Perlin};

use crate::roads::{FLATTEN_OUTER, RoadNetwork, TerrainEdited, closest_on_segment};
use crate::terrain::{HALF, Heightmap, hash2, smoothstep};

pub struct EnvironmentPlugin;

impl Plugin for EnvironmentPlugin {
    fn build(&self, app: &mut App) {
        // Ambient light comes from the sky (AtmosphereEnvironmentMapLight on the camera).
        app.insert_resource(GlobalAmbientLight::NONE)
            .add_systems(Startup, (spawn_sun, load_vegetation))
            .add_systems(Update, (spawn_vegetation, clear_trees_under_roads));
    }
}

fn spawn_sun(mut commands: Commands, mut media: ResMut<Assets<ScatteringMedium>>) {
    commands.spawn((Name::new("Atmosphere"), Atmosphere::earth(media.add(ScatteringMedium::default()))));
    // Raw sunlight: the atmosphere reddens and dims it by itself depending on sun height.
    commands.spawn((
        Name::new("Sun"),
        DirectionalLight {
            illuminance: light_consts::lux::RAW_SUNLIGHT,
            shadow_maps_enabled: true,
            ..default()
        },
        SunDisk::EARTH,
        // Mid-afternoon sun: high enough for clear colors, low enough for long soft shadows.
        Transform::from_xyz(300.0, 330.0, 180.0).looking_at(Vec3::ZERO, Vec3::Y),
        CascadeShadowConfigBuilder {
            num_cascades: 4,
            first_cascade_far_bound: 80.0,
            maximum_distance: 1400.0,
            ..default()
        }
        .build(),
    ));
}

/// Any vegetation or rock instance; cleared where roads are built.
#[derive(Component)]
pub struct Tree;

/// Models made in Blender by tools/blender/trees_generate.py.
#[derive(Resource)]
struct VegetationAssets {
    gltf: Handle<Gltf>,
    spawned: bool,
}

fn load_vegetation(mut commands: Commands, asset_server: Res<AssetServer>) {
    commands.insert_resource(VegetationAssets {
        gltf: asset_server.load("models/trees.glb"),
        spawned: false,
    });
}

/// Scatters the vegetation once the glTF file has loaded.
fn spawn_vegetation(
    mut commands: Commands,
    mut assets: ResMut<VegetationAssets>,
    gltfs: Res<Assets<Gltf>>,
    gltf_meshes: Res<Assets<GltfMesh>>,
    heightmap: Res<Heightmap>,
    water: Res<crate::water::WaterSim>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    if assets.spawned {
        return;
    }
    let Some(gltf) = gltfs.get(&assets.gltf) else {
        return;
    };
    let mesh = |name: &str| -> Option<Handle<Mesh>> {
        let handle = gltf.named_meshes.get(name)?;
        Some(gltf_meshes.get(handle)?.primitives.first()?.mesh.clone())
    };
    let names = [
        "Spruce_A", "Spruce_B", "Pine_A", "Pine_B", "Oak_A", "Oak_B", "Birch_A", "Bush_A", "Rock_A",
        "Rock_B",
    ];
    let mut models = Vec::new();
    for name in names {
        match mesh(name) {
            Some(m) => models.push(m),
            None => {
                error!("trees.glb has no mesh {name}; re-run tools/blender/trees_generate.py");
                assets.spawned = true;
                return;
            }
        }
    }
    let [spruce_a, spruce_b, pine_a, pine_b, oak_a, oak_b, birch, bush, rock_a, rock_b] =
        <[Handle<Mesh>; 10]>::try_from(models).unwrap();
    assets.spawned = true;

    // Colors come from the vertex colors painted in Blender.
    let material = materials.add(StandardMaterial {
        base_color: Color::WHITE,
        perceptual_roughness: 0.9,
        ..default()
    });
    let forest = Perlin::new(42);
    let mut spawn = |mesh: &Handle<Mesh>, p: Vec2, y: f32, yaw: f32, scale: Vec3| {
        commands.spawn((
            Tree,
            Mesh3d(mesh.clone()),
            MeshMaterial3d(material.clone()),
            Transform::from_xyz(p.x, y, p.y)
                .with_rotation(Quat::from_rotation_y(yaw))
                .with_scale(scale),
        ));
    };

    // Jittered grid scatter, density driven by a forest noise mask.
    let spacing = 9.0;
    let n = (HALF * 2.0 / spacing) as u32;
    let mut count = 0;
    for gz in 0..n {
        for gx in 0..n {
            let jx = hash2(gx, gz * 3 + 1);
            let jz = hash2(gx * 7 + 3, gz);
            let p = Vec2::new(
                -HALF + (gx as f32 + jx) * spacing,
                -HALF + (gz as f32 + jz) * spacing,
            );
            let h = heightmap.height_at(p);
            if h < 0.5 {
                continue;
            }
            // Keep a strip of open bank along the river and the sea.
            if [Vec2::ZERO, Vec2::X * 7.0, -Vec2::X * 7.0, Vec2::Y * 7.0, -Vec2::Y * 7.0]
                .iter()
                .any(|o| water.depth_at(p + *o) > 0.05)
            {
                continue;
            }
            let dx = heightmap.height_at(p + Vec2::X * 2.0) - heightmap.height_at(p - Vec2::X * 2.0);
            let dz = heightmap.height_at(p + Vec2::Y * 2.0) - heightmap.height_at(p - Vec2::Y * 2.0);
            let slope = (dx * dx + dz * dz).sqrt() / 4.0;
            let yaw = hash2(gx + 3, gz + 5) * std::f32::consts::TAU;
            let pick = hash2(gx + 101, gz + 37);
            let size = hash2(gx + 7, gz + 77);

            // Bare rock: steep faces and high mountains get boulders instead of trees.
            if slope > 0.55 || h > 48.0 {
                if hash2(gx * 5 + 2, gz * 3 + 9) < 0.12 {
                    let rock = if pick < 0.5 { &rock_a } else { &rock_b };
                    let s = 0.8 + size * 1.4;
                    spawn(rock, p, h - 0.3 * s, yaw, Vec3::new(s, s * (0.7 + pick * 0.5), s));
                    count += 1;
                }
                continue;
            }

            let mask = forest.get([p.x as f64 * 0.006, p.y as f64 * 0.006]) as f32;
            let density = smoothstep(0.05, 0.45, mask) * 0.9 + 0.025;
            let roll = hash2(gx * 13 + 5, gz * 17 + 11);
            if roll > density {
                // Open meadow: an occasional bush or stone, more of them at forest edges.
                let edge = smoothstep(-0.15, 0.1, mask) * 0.12 + 0.02;
                if roll - density < edge {
                    if pick < 0.8 {
                        let s = 0.7 + size * 0.8;
                        spawn(&bush, p, h - 0.1, yaw, Vec3::splat(s));
                    } else {
                        let s = 0.5 + size * 0.7;
                        spawn(&rock_a, p, h - 0.25 * s, yaw, Vec3::splat(s));
                    }
                    count += 1;
                }
                continue;
            }

            // Spruce takes over with altitude; the valley has oak, birch and pine.
            let high = smoothstep(14.0, 32.0, h);
            let model = if pick < 0.2 + high * 0.75 {
                if size < 0.5 { &spruce_a } else { &spruce_b }
            } else {
                let q = hash2(gx + 59, gz + 23);
                if q < 0.4 {
                    if size < 0.5 { &oak_a } else { &oak_b }
                } else if q < 0.7 {
                    &birch
                } else if size < 0.5 {
                    &pine_a
                } else {
                    &pine_b
                }
            };
            let s = 0.75 + size * 0.5;
            spawn(model, p, h - 0.2, yaw, Vec3::splat(s));
            count += 1;
        }
    }
    info!("vegetation: {count} instances");
}

fn clear_trees_under_roads(
    mut commands: Commands,
    mut edits: MessageReader<TerrainEdited>,
    net: Res<RoadNetwork>,
    trees: Query<(Entity, &Transform), With<Tree>>,
) {
    let rects: Vec<TerrainEdited> = edits.read().copied().collect();
    if rects.is_empty() {
        return;
    }
    let segs: Vec<(Vec2, Vec2)> = net
        .segments
        .keys()
        .map(|&id| {
            let (a, b) = net.segment_ends(id);
            (a.xz(), b.xz())
        })
        .collect();
    for (e, t) in &trees {
        let p = t.translation.xz();
        let inside = rects.iter().any(|r| {
            p.x >= r.min.x - FLATTEN_OUTER
                && p.x <= r.max.x + FLATTEN_OUTER
                && p.y >= r.min.y - FLATTEN_OUTER
                && p.y <= r.max.y + FLATTEN_OUTER
        });
        if inside && segs.iter().any(|(a, b)| closest_on_segment(p, *a, *b).1 < FLATTEN_OUTER) {
            commands.entity(e).despawn();
        }
    }
}
