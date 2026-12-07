//! Terrain: heightmap baked from Blender, chunked low-poly meshes, height queries and ray casts.
//!
//! The source terrain lives in `art/terrain.blend` and is baked into `assets/terrain/height.bin`
//! by `tools/blender/terrain_export.py`. The terrain is a regular grid of vertices. Each cell is
//! split into two triangles along the same diagonal everywhere, and `height_at` interpolates over
//! exactly those triangles, so anything placed with `height_at` sits precisely on the surface.

use std::path::{Path, PathBuf};

use bevy::{
    asset::RenderAssetUsages, mesh::PrimitiveTopology, platform::collections::HashSet, prelude::*,
};

/// Number of cells along each side of the map.
pub const GRID: usize = 256;
/// Size of one cell in meters.
pub const CELL: f32 = 4.0;
/// Cells per chunk side. The map is split into (GRID / CHUNK)^2 chunk meshes.
pub const CHUNK: usize = 32;
pub const CHUNKS: usize = GRID / CHUNK;
/// Half of the map extent in meters. The map spans [-HALF, HALF] on X and Z.
pub const HALF: f32 = GRID as f32 * CELL * 0.5;
/// Level of the lake around the map.
pub const WATER_LEVEL: f32 = 0.0;

pub struct TerrainPlugin;

impl Plugin for TerrainPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(Heightmap::load())
            .init_resource::<DirtyChunks>()
            .add_systems(Startup, spawn_terrain)
            .add_systems(PostUpdate, rebuild_dirty_chunks);
    }
}

/// Folder with the game's assets (next to Cargo.toml under `cargo run`, next to the exe otherwise).
pub fn assets_dir() -> PathBuf {
    bevy::asset::io::file::FileAssetReader::get_base_path().join("assets")
}

/// Reads a grid file written by `terrain_export.py`: magic, u32 side, f32 cell, side*side f32.
pub fn read_grid(path: &Path, magic: &[u8; 4]) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() < 12 || &bytes[0..4] != magic {
        return Err(format!("{}: not a {} file", path.display(), String::from_utf8_lossy(magic)));
    }
    let side = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let cell = f32::from_le_bytes(bytes[8..12].try_into().unwrap());
    if side != Heightmap::SIDE || (cell - CELL).abs() > 1e-3 {
        return Err(format!(
            "{}: grid {side} x {cell} m, the game expects {} x {CELL} m",
            path.display(),
            Heightmap::SIDE
        ));
    }
    let data = &bytes[12..];
    if data.len() != side * side * 4 {
        return Err(format!("{}: truncated", path.display()));
    }
    Ok(data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}

#[derive(Resource)]
pub struct Heightmap {
    /// Natural terrain, never modified. Used to restore ground when roads are removed.
    pub base: Vec<f32>,
    /// Current terrain, including road cuts and fills.
    pub height: Vec<f32>,
    /// Water depth the map starts with (river and lake), used for river bed and beach colors.
    pub initial_water: Vec<f32>,
}

impl Heightmap {
    pub const SIDE: usize = GRID + 1;

    fn load() -> Self {
        let dir = assets_dir().join("terrain");
        let base = read_grid(&dir.join("height.bin"), b"DLHM").unwrap_or_else(|e| {
            panic!(
                "Cannot load terrain ({e}). Bake it with: blender -b art/terrain.blend -P tools/blender/terrain_export.py"
            )
        });
        let initial_water = read_grid(&dir.join("water.bin"), b"DLWD").unwrap_or_else(|e| {
            warn!("No initial water ({e}), starting with only the lake");
            base.iter().map(|h| (WATER_LEVEL - h).max(0.0)).collect()
        });
        Self { height: base.clone(), base, initial_water }
    }

    #[inline]
    pub fn idx(i: usize, j: usize) -> usize {
        j * Self::SIDE + i
    }

    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f32 {
        self.height[Self::idx(i, j)]
    }

    /// Height of the rendered surface at world position (x, z).
    pub fn height_at(&self, p: Vec2) -> f32 {
        sample(&self.height, p)
    }

    pub fn in_bounds(p: Vec2, margin: f32) -> bool {
        p.x.abs() <= HALF - margin && p.y.abs() <= HALF - margin
    }

    /// Finds where a ray first hits the terrain surface.
    pub fn raycast(&self, ray: Ray3d) -> Option<Vec3> {
        let dir = *ray.direction;
        let mut t = 0.0;
        let step = 2.0;
        let max_t = 4000.0;
        let above = |t: f32| {
            let p = ray.origin + dir * t;
            p.y - self.height_at(Vec2::new(p.x, p.z))
        };
        let mut prev = above(t);
        while t < max_t {
            let next_t = t + step;
            let p = ray.origin + dir * next_t;
            if p.x.abs() > HALF + 2000.0 || p.z.abs() > HALF + 2000.0 {
                return None;
            }
            let cur = above(next_t);
            if prev > 0.0 && cur <= 0.0 {
                // Refine the crossing by bisection.
                let (mut lo, mut hi) = (t, next_t);
                for _ in 0..24 {
                    let mid = (lo + hi) * 0.5;
                    if above(mid) > 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let hit = ray.origin + dir * hi;
                if Self::in_bounds(Vec2::new(hit.x, hit.z), 0.0) {
                    return Some(hit);
                }
                return None;
            }
            prev = cur;
            t = next_t;
        }
        None
    }
}

/// World XZ position of grid vertex (i, j).
#[inline]
pub fn vertex_pos(i: usize, j: usize) -> Vec2 {
    Vec2::new(i as f32 * CELL - HALF, j as f32 * CELL - HALF)
}

/// Grid coordinates (fractional) of a world XZ position.
#[inline]
pub fn to_grid(p: Vec2) -> Vec2 {
    (p + Vec2::splat(HALF)) / CELL
}

fn sample(heights: &[f32], p: Vec2) -> f32 {
    let g = to_grid(p).clamp(Vec2::ZERO, Vec2::splat(GRID as f32 - 0.0001));
    let (i, j) = (g.x as usize, g.y as usize);
    let (fx, fz) = (g.x - i as f32, g.y - j as f32);
    let s = Heightmap::SIDE;
    let h00 = heights[j * s + i];
    let h10 = heights[j * s + i + 1];
    let h01 = heights[(j + 1) * s + i];
    let h11 = heights[(j + 1) * s + i + 1];
    // Same diagonal split (00 -> 11) as the mesh.
    if fz > fx {
        h00 + fx * (h11 - h01) + fz * (h01 - h00)
    } else {
        h00 + fx * (h10 - h00) + fz * (h11 - h10)
    }
}

pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Cheap deterministic hash in [0, 1).
pub fn hash2(i: u32, j: u32) -> f32 {
    let mut h = i.wrapping_mul(0x8da6_b343) ^ j.wrapping_mul(0xd816_3841) ^ 0x9e37_79b9;
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    (h & 0x00ff_ffff) as f32 / 16_777_216.0
}

#[derive(Component)]
pub struct TerrainChunk {
    pub cx: usize,
    pub cz: usize,
}

#[derive(Resource, Default)]
pub struct DirtyChunks(pub HashSet<(usize, usize)>);

impl DirtyChunks {
    /// Marks every chunk touching grid vertices in [i0, i1] x [j0, j1].
    pub fn mark_vertices(&mut self, i0: usize, j0: usize, i1: usize, j1: usize) {
        let c = |v: usize| (v.saturating_sub(1) / CHUNK, (v / CHUNK).min(CHUNKS - 1));
        let (ci0, _) = c(i0);
        let (_, ci1) = c(i1);
        let (cj0, _) = c(j0);
        let (_, cj1) = c(j1);
        for cz in cj0..=cj1 {
            for cx in ci0..=ci1 {
                self.0.insert((cx, cz));
            }
        }
    }
}

fn spawn_terrain(
    mut commands: Commands,
    heightmap: Res<Heightmap>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let material = materials.add(StandardMaterial {
        base_color: Color::WHITE,
        perceptual_roughness: 0.95,
        reflectance: 0.15,
        ..default()
    });

    for cz in 0..CHUNKS {
        for cx in 0..CHUNKS {
            commands.spawn((
                Name::new(format!("Terrain chunk {cx},{cz}")),
                TerrainChunk { cx, cz },
                Mesh3d(meshes.add(build_chunk_mesh(&heightmap, cx, cz))),
                MeshMaterial3d(material.clone()),
                Transform::default(),
            ));
        }
    }

    // Lake bed outside the playable area, seen through the water.
    commands.spawn((
        Name::new("Outer ground"),
        Mesh3d(meshes.add(Plane3d::default().mesh().size(HALF * 6.0, HALF * 6.0))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.30, 0.42, 0.24),
            perceptual_roughness: 1.0,
            ..default()
        })),
        Transform::from_xyz(0.0, -13.0, 0.0),
    ));
}

fn rebuild_dirty_chunks(
    mut dirty: ResMut<DirtyChunks>,
    heightmap: Res<Heightmap>,
    chunks: Query<(&TerrainChunk, &Mesh3d)>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    if dirty.0.is_empty() {
        return;
    }
    for (chunk, mesh) in &chunks {
        if dirty.0.contains(&(chunk.cx, chunk.cz)) {
            let _ = meshes.insert(mesh.id(), build_chunk_mesh(&heightmap, chunk.cx, chunk.cz));
        }
    }
    dirty.0.clear();
}

/// Builds a flat-shaded (faceted) mesh for one chunk with per-triangle colors.
fn build_chunk_mesh(hm: &Heightmap, cx: usize, cz: usize) -> Mesh {
    let tris = CHUNK * CHUNK * 2;
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(tris * 3);
    let mut normals: Vec<[f32; 3]> = Vec::with_capacity(tris * 3);
    let mut colors: Vec<[f32; 4]> = Vec::with_capacity(tris * 3);

    let v = |i: usize, j: usize| {
        let p = vertex_pos(i, j);
        Vec3::new(p.x, hm.get(i, j), p.y)
    };

    for j in cz * CHUNK..(cz + 1) * CHUNK {
        for i in cx * CHUNK..(cx + 1) * CHUNK {
            let (p00, p10, p01, p11) = (v(i, j), v(i + 1, j), v(i, j + 1), v(i + 1, j + 1));
            // Two triangles split along the 00-11 diagonal, wound counter-clockwise from above.
            for (k, tri) in [[p00, p01, p11], [p00, p11, p10]].into_iter().enumerate() {
                let n = (tri[1] - tri[0]).cross(tri[2] - tri[0]).normalize();
                let color = surface_color(hm, i, j, k as u32, tri, n);
                for p in tri {
                    positions.push(p.to_array());
                    normals.push(n.to_array());
                    colors.push(color);
                }
            }
        }
    }

    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colors)
}

fn surface_color(hm: &Heightmap, i: usize, j: usize, k: u32, tri: [Vec3; 3], n: Vec3) -> [f32; 4] {
    let h = (tri[0].y + tri[1].y + tri[2].y) / 3.0;
    let slope = 1.0 - n.y; // 0 = flat
    let jitter = hash2(i as u32 * 2 + k, j as u32) * 0.06 - 0.03;
    // Large-scale patchiness so meadows aren't uniform.
    let patch = hash2((i / 6) as u32, (j / 6) as u32) * 0.05;

    // Ground reshaped by a road shows as bare earth, more so the deeper the cut or fill.
    let corners = if k == 0 { [(i, j), (i, j + 1), (i + 1, j + 1)] } else { [(i, j), (i + 1, j + 1), (i + 1, j)] };
    let dh = corners
        .iter()
        .map(|&(a, b)| {
            let idx = Heightmap::idx(a, b);
            (hm.height[idx] - hm.base[idx]).abs()
        })
        .sum::<f32>()
        / 3.0;
    let disturbed = smoothstep(0.6, 2.5, dh) * 0.85;

    let sand = Vec3::new(0.84, 0.77, 0.55);
    let grass = Vec3::new(0.42 + patch, 0.62 + patch * 0.6, 0.30);
    let dark_grass = Vec3::new(0.30, 0.50, 0.25);
    let earth = Vec3::new(0.58, 0.48, 0.36);
    let rock = Vec3::new(0.55, 0.53, 0.50);
    let snow = Vec3::new(0.93, 0.95, 0.97);
    let riverbed = Vec3::new(0.55, 0.52, 0.40);

    let mut c = grass.lerp(dark_grass, smoothstep(12.0, 30.0, h));
    c = c.lerp(earth, disturbed);
    c = c.lerp(rock, smoothstep(0.18, 0.34, slope));
    c = c.lerp(rock, smoothstep(40.0, 55.0, h));
    c = c.lerp(snow, smoothstep(72.0, 80.0, h) * (1.0 - smoothstep(0.35, 0.55, slope)));
    // Beaches and river beds come from where the water starts out.
    let wet = |a: usize, b: usize| hm.initial_water[Heightmap::idx(a, b)];
    let under = corners.iter().map(|&(a, b)| wet(a, b)).fold(0.0f32, f32::max);
    // Beach strength fades with distance to the nearest wet point (up to ~2.5 cells).
    let center = (corners[0].0 as f32 + corners[1].0 as f32 + corners[2].0 as f32) / 3.0;
    let center_j = (corners[0].1 as f32 + corners[1].1 as f32 + corners[2].1 as f32) / 3.0;
    let mut near = 0.0f32;
    for dj in -3i32..=3 {
        for di in -3i32..=3 {
            let (a, b) = (i as i32 + di, j as i32 + dj);
            if a >= 0 && b >= 0 && (a as usize) < Heightmap::SIDE && (b as usize) < Heightmap::SIDE {
                let dist = Vec2::new(a as f32 - center, b as f32 - center_j).length();
                let w = smoothstep(0.05, 0.3, wet(a as usize, b as usize)) * (1.0 - smoothstep(0.8, 2.2, dist));
                near = near.max(w);
            }
        }
    }
    c = c.lerp(sand, near);
    c = c.lerp(riverbed, smoothstep(0.2, 0.6, under));
    let c = c + Vec3::splat(jitter);
    // Vertex colors are linear; the palette above is authored in sRGB.
    LinearRgba::from(Color::srgb(c.x, c.y, c.z)).to_f32_array()
}
