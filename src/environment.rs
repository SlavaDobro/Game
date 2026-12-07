//! Sun, sky and decorative vegetation.

use bevy::{
    asset::RenderAssetUsages, light::CascadeShadowConfigBuilder, mesh::PrimitiveTopology,
    prelude::*,
};
use noise::{NoiseFn, Perlin};

use crate::roads::{FLATTEN_OUTER, RoadNetwork, TerrainEdited, closest_on_segment};
use crate::terrain::{HALF, Heightmap, hash2, smoothstep};

pub struct EnvironmentPlugin;

impl Plugin for EnvironmentPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(ClearColor(Color::srgb(0.62, 0.76, 0.90)))
            .insert_resource(GlobalAmbientLight {
                color: Color::srgb(0.80, 0.86, 1.0),
                brightness: 900.0,
                ..default()
            })
            .add_systems(Startup, (spawn_sun, spawn_trees))
            .add_systems(Update, clear_trees_under_roads);
    }
}

fn spawn_sun(mut commands: Commands) {
    commands.spawn((
        Name::new("Sun"),
        DirectionalLight {
            color: Color::srgb(1.0, 0.95, 0.86),
            illuminance: 9_000.0,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(300.0, 400.0, 180.0).looking_at(Vec3::ZERO, Vec3::Y),
        CascadeShadowConfigBuilder {
            num_cascades: 4,
            first_cascade_far_bound: 80.0,
            maximum_distance: 1400.0,
            ..default()
        }
        .build(),
    ));
}

#[derive(Component)]
pub struct Tree;

fn spawn_trees(
    mut commands: Commands,
    heightmap: Res<Heightmap>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let material = materials.add(StandardMaterial {
        base_color: Color::WHITE,
        perceptual_roughness: 0.9,
        ..default()
    });
    let conifer = meshes.add(tree_mesh(TreeKind::Conifer));
    let broadleaf = meshes.add(tree_mesh(TreeKind::Broadleaf));
    let forest = Perlin::new(42);

    // Jittered grid scatter, density driven by a forest noise mask.
    let spacing = 9.0;
    let n = (HALF * 2.0 / spacing) as u32;
    for gz in 0..n {
        for gx in 0..n {
            let jx = hash2(gx, gz * 3 + 1);
            let jz = hash2(gx * 7 + 3, gz);
            let p = Vec2::new(
                -HALF + (gx as f32 + jx) * spacing,
                -HALF + (gz as f32 + jz) * spacing,
            );
            let h = heightmap.height_at(p);
            if !(1.6..48.0).contains(&h) {
                continue;
            }
            // Avoid steep rock faces.
            let dx = heightmap.height_at(p + Vec2::X * 2.0) - heightmap.height_at(p - Vec2::X * 2.0);
            let dz = heightmap.height_at(p + Vec2::Y * 2.0) - heightmap.height_at(p - Vec2::Y * 2.0);
            if (dx * dx + dz * dz).sqrt() / 4.0 > 0.55 {
                continue;
            }
            let mask = forest.get([p.x as f64 * 0.006, p.y as f64 * 0.006]) as f32;
            let density = smoothstep(0.05, 0.45, mask) * 0.9 + 0.025;
            if hash2(gx * 13 + 5, gz * 17 + 11) > density {
                continue;
            }
            let high = smoothstep(14.0, 30.0, h);
            let kind_conifer = hash2(gx + 101, gz + 37) < 0.35 + high * 0.6;
            let scale = 0.75 + hash2(gx + 7, gz + 77) * 0.6;
            let yaw = hash2(gx + 3, gz + 5) * std::f32::consts::TAU;
            commands.spawn((
                Tree,
                Mesh3d(if kind_conifer { conifer.clone() } else { broadleaf.clone() }),
                MeshMaterial3d(material.clone()),
                Transform::from_xyz(p.x, h - 0.2, p.y)
                    .with_rotation(Quat::from_rotation_y(yaw))
                    .with_scale(Vec3::splat(scale)),
            ));
        }
    }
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

enum TreeKind {
    Conifer,
    Broadleaf,
}

/// A tiny low-poly tree with vertex colors.
fn tree_mesh(kind: TreeKind) -> Mesh {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut colors: Vec<[f32; 4]> = Vec::new();
    // Winding is fixed up so every face points away from the trunk axis (flat caps face down).
    let mut tri = |a: Vec3, b: Vec3, c: Vec3, col: Color| {
        let centroid = (a + b + c) / 3.0;
        let facing = if (a.y - b.y).abs() < 1e-4 && (b.y - c.y).abs() < 1e-4 {
            Vec3::NEG_Y // flat faces are the undersides of the foliage
        } else {
            Vec3::new(centroid.x, 0.25, centroid.z)
        };
        let mut n = (b - a).cross(c - a).normalize_or(Vec3::Y);
        let (b, c) = if n.dot(facing) < 0.0 {
            n = -n;
            (c, b)
        } else {
            (b, c)
        };
        let col = LinearRgba::from(col).to_f32_array();
        for p in [a, b, c] {
            positions.push(p.to_array());
            normals.push(n.to_array());
            colors.push(col);
        }
    };
    let sides = 6;
    let ring = |r: f32, y: f32, k: usize| {
        let a = k as f32 / sides as f32 * std::f32::consts::TAU;
        Vec3::new(a.cos() * r, y, a.sin() * r)
    };
    let trunk = Color::srgb(0.42, 0.30, 0.20);
    // Trunk.
    for k in 0..sides {
        let (a0, a1) = (ring(0.35, 0.0, k), ring(0.35, 0.0, k + 1));
        let (b0, b1) = (ring(0.28, 2.6, k), ring(0.28, 2.6, k + 1));
        tri(a0, b1, b0, trunk);
        tri(a0, a1, b1, trunk);
    }
    match kind {
        TreeKind::Conifer => {
            let greens = [Color::srgb(0.20, 0.40, 0.25), Color::srgb(0.24, 0.46, 0.28)];
            for (layer, (y0, r, hgt)) in [(1.8, 3.0, 5.0), (4.2, 2.3, 4.6), (6.6, 1.5, 3.8)].into_iter().enumerate() {
                let tip = Vec3::new(0.0, y0 + hgt, 0.0);
                for k in 0..sides {
                    let (p0, p1) = (ring(r, y0, k), ring(r, y0, k + 1));
                    tri(p0, tip, p1, greens[(layer + k) % 2]);
                    tri(p0, p1, Vec3::new(0.0, y0, 0.0), greens[0]);
                }
            }
        }
        TreeKind::Broadleaf => {
            // A faceted blob: two stacked hexagonal "domes".
            let leaf = [Color::srgb(0.36, 0.56, 0.24), Color::srgb(0.42, 0.62, 0.27)];
            let rings = [(2.0, 1.4), (3.6, 3.1), (5.6, 3.3), (7.4, 2.2)];
            for w in rings.windows(2) {
                let ((y0, r0), (y1, r1)) = (w[0], w[1]);
                for k in 0..sides {
                    let (a0, a1) = (ring(r0, y0, k), ring(r0, y0, k + 1));
                    let (b0, b1) = (ring(r1, y1, k), ring(r1, y1, k + 1));
                    tri(a0, b1, b0, leaf[k % 2]);
                    tri(a0, a1, b1, leaf[(k + 1) % 2]);
                }
            }
            let top = Vec3::new(0.0, 8.6, 0.0);
            let bottom = Vec3::new(0.0, 2.0, 0.0);
            for k in 0..sides {
                tri(ring(2.2, 7.4, k), ring(2.2, 7.4, k + 1), top, leaf[k % 2]);
                tri(ring(1.4, 2.0, k + 1), ring(1.4, 2.0, k), bottom, leaf[0]);
            }
        }
    }
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colors)
}
