//! Sun, sky and vegetation (trees, bushes and rocks modelled in Blender).

use bevy::{
    gltf::{Gltf, GltfMesh},
    light::{Atmosphere, CascadeShadowConfigBuilder, SunDisk, atmosphere::ScatteringMedium, light_consts},
    prelude::*,
};
use noise::{NoiseFn, Perlin};

use crate::roads::{FLATTEN_OUTER, RoadNetwork, TerrainEdited, closest_on_segment};
use crate::terrain::{HALF, Heightmap, hash2, smoothstep};
use crate::terrain_material::{card_texture, texture};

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

/// One plant: its meshes (bark and leaves, or a single rock) with their materials.
type Model = Vec<(Handle<Mesh>, Handle<StandardMaterial>)>;

/// Bark, foliage and rock materials from the CC0 Poly Haven textures (see textures/CREDITS.md).
struct VegetationMaterials {
    spruce_bark: Handle<StandardMaterial>,
    spruce_leaves: Handle<StandardMaterial>,
    pine_bark: Handle<StandardMaterial>,
    pine_leaves: Handle<StandardMaterial>,
    oak_bark: Handle<StandardMaterial>,
    oak_leaves: Handle<StandardMaterial>,
    birch_bark: Handle<StandardMaterial>,
    birch_leaves: Handle<StandardMaterial>,
    rock: Handle<StandardMaterial>,
}

/// Alpha cutoff of the foliage cards; their mips are built for the same value.
const LEAF_CUTOFF: f32 = 0.5;

impl VegetationMaterials {
    fn load(images: &mut Assets<Image>, materials: &mut Assets<StandardMaterial>) -> Self {
        let started = std::time::Instant::now();
        // Bark and rock: albedo, normal and AO/roughness/metal maps ("folder:prefix").
        let pbr_sets = [
            "trees/fir_tree_01:bark",
            "trees/pine_tree_01:bark",
            "trees/tree_small_02:branch",
            "aerial_rocks_02:",
        ];
        let card_names = ["spruce", "pine", "broadleaf"];
        let (pbr, card_images) = std::thread::scope(|s| {
            let pbr: Vec<_> = pbr_sets
                .iter()
                .map(|entry| {
                    s.spawn(move || {
                        let (set, part) = entry.split_once(':').unwrap();
                        let map = |m: &str| if part.is_empty() { m.to_string() } else { format!("{part}_{m}") };
                        [
                            texture(set, &map("diff"), 1024, true),
                            texture(set, &map("nor_gl"), 512, false),
                            texture(set, &map("arm"), 512, false),
                        ]
                    })
                })
                .collect();
            let cards: Vec<_> = card_names.iter().map(|c| s.spawn(move || card_texture(c, LEAF_CUTOFF))).collect();
            (
                pbr.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>(),
                cards.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>(),
            )
        });
        let pbr: Vec<[Handle<Image>; 3]> = pbr.into_iter().map(|maps| maps.map(|i| images.add(i))).collect();
        let cards: Vec<Handle<Image>> = card_images.into_iter().map(|i| images.add(i)).collect();

        let mut surface = |maps: &[Handle<Image>; 3], tint: Color| {
            materials.add(StandardMaterial {
                base_color: tint,
                base_color_texture: Some(maps[0].clone()),
                normal_map_texture: Some(maps[1].clone()),
                metallic_roughness_texture: Some(maps[2].clone()),
                occlusion_texture: Some(maps[2].clone()),
                perceptual_roughness: 1.0,
                metallic: 1.0,
                ..default()
            })
        };
        let spruce_bark = surface(&pbr[0], Color::WHITE);
        let pine_bark = surface(&pbr[1], Color::WHITE);
        let oak_bark = surface(&pbr[2], Color::WHITE);
        // No birch bark in the library: lighten the broadleaf bark towards birch white.
        let birch_bark = surface(&pbr[2], Color::linear_rgb(2.6, 2.6, 2.5));
        let rock = surface(&pbr[3], Color::WHITE);

        // Foliage cards: alpha-tested, drawn from both sides but lit with the normals from
        // Blender, which point away from the crown (no back-face flipping), so the canopy
        // shades as one volume; some light passes through the leaves.
        let mut leaves = |card: &Handle<Image>, tint: Color| {
            materials.add(StandardMaterial {
                base_color: tint,
                base_color_texture: Some(card.clone()),
                alpha_mode: AlphaMode::Mask(LEAF_CUTOFF),
                cull_mode: None,
                double_sided: false,
                perceptual_roughness: 0.75,
                reflectance: 0.3,
                diffuse_transmission: 0.3,
                ..default()
            })
        };
        let spruce_leaves = leaves(&cards[0], Color::WHITE);
        let pine_leaves = leaves(&cards[1], Color::WHITE);
        let oak_leaves = leaves(&cards[2], Color::WHITE);
        let birch_leaves = leaves(&cards[2], Color::linear_rgb(1.15, 1.25, 0.85));
        info!("vegetation textures: {} ms", started.elapsed().as_millis());
        Self {
            spruce_bark,
            spruce_leaves,
            pine_bark,
            pine_leaves,
            oak_bark,
            oak_leaves,
            birch_bark,
            birch_leaves,
            rock,
        }
    }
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
    mut images: ResMut<Assets<Image>>,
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
        "Spruce_A_Bark", "Spruce_A_Leaves", "Spruce_B_Bark", "Spruce_B_Leaves", "Pine_A_Bark",
        "Pine_A_Leaves", "Pine_B_Bark", "Pine_B_Leaves", "Oak_A_Bark", "Oak_A_Leaves", "Oak_B_Bark",
        "Oak_B_Leaves", "Birch_A_Bark", "Birch_A_Leaves", "Bush_A_Bark", "Bush_A_Leaves", "Rock_A",
        "Rock_B",
    ];
    let mut found = Vec::new();
    for name in names {
        match mesh(name) {
            Some(m) => found.push(m),
            None => {
                error!("trees.glb has no mesh {name}; re-run tools/blender/trees_generate.py");
                assets.spawned = true;
                return;
            }
        }
    }
    assets.spawned = true;
    let m = VegetationMaterials::load(&mut images, &mut materials);
    let tree = |i: usize, bark: &Handle<StandardMaterial>, leaves: &Handle<StandardMaterial>| -> Model {
        vec![(found[i].clone(), bark.clone()), (found[i + 1].clone(), leaves.clone())]
    };
    let spruce_a = tree(0, &m.spruce_bark, &m.spruce_leaves);
    let spruce_b = tree(2, &m.spruce_bark, &m.spruce_leaves);
    let pine_a = tree(4, &m.pine_bark, &m.pine_leaves);
    let pine_b = tree(6, &m.pine_bark, &m.pine_leaves);
    let oak_a = tree(8, &m.oak_bark, &m.oak_leaves);
    let oak_b = tree(10, &m.oak_bark, &m.oak_leaves);
    let birch = tree(12, &m.birch_bark, &m.birch_leaves);
    let bush = tree(14, &m.oak_bark, &m.oak_leaves);
    let rock_a: Model = vec![(found[16].clone(), m.rock.clone())];
    let rock_b: Model = vec![(found[17].clone(), m.rock.clone())];

    let forest = Perlin::new(42);
    let mut spawn = |model: &Model, p: Vec2, y: f32, yaw: f32, scale: Vec3| {
        commands
            .spawn((
                Tree,
                Transform::from_xyz(p.x, y, p.y)
                    .with_rotation(Quat::from_rotation_y(yaw))
                    .with_scale(scale),
                Visibility::default(),
            ))
            .with_children(|parent| {
                for (mesh, material) in model {
                    parent.spawn((Mesh3d(mesh.clone()), MeshMaterial3d(material.clone())));
                }
            });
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
