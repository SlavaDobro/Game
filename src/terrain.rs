//! Terrain: heightmap baked from Blender, chunked low-poly meshes, height queries and ray casts.
//!
//! The source terrain lives in `art/terrain.blend` and is baked into `assets/terrain/height.bin`
//! by `tools/blender/terrain_export.py`. The terrain is a regular grid of vertices. Each cell is
//! split into two triangles along the same diagonal everywhere, and `height_at` interpolates over
//! exactly those triangles, so anything placed with `height_at` sits precisely on the surface.

use std::path::{Path, PathBuf};

use crate::terrain_material::{self, TerrainMaterial};
use bevy::{
    asset::RenderAssetUsages, mesh::{Indices, PrimitiveTopology}, platform::collections::HashSet, prelude::*,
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
        app.add_plugins(MaterialPlugin::<TerrainMaterial>::default())
            .insert_resource(Heightmap::load())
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

    /// Height of the natural ground (before any road earthworks) at world position (x, z).
    pub fn base_at(&self, p: Vec2) -> f32 {
        sample(&self.base, p)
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
    mut terrain_materials: ResMut<Assets<TerrainMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    let material = terrain_material::create(&mut images, &mut terrain_materials);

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

    // Sea bed outside the playable area, seen through the water; reaches the horizon.
    commands.spawn((
        Name::new("Outer ground"),
        Mesh3d(meshes.add(Plane3d::default().mesh().size(40_000.0, 40_000.0))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.30, 0.33, 0.28),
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

/// Builds a smooth-shaded mesh for one chunk. Vertex colors carry the texture blend weights
/// for the terrain shader: r = beach sand, g = earthworks, b = river/sea bed.
fn build_chunk_mesh(hm: &Heightmap, cx: usize, cz: usize) -> Mesh {
    let side = CHUNK + 1;
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(side * side);
    let mut normals: Vec<[f32; 3]> = Vec::with_capacity(side * side);
    let mut colors: Vec<[f32; 4]> = Vec::with_capacity(side * side);
    let last = Heightmap::SIDE - 1;

    for j in cz * CHUNK..=(cz + 1) * CHUNK {
        for i in cx * CHUNK..=(cx + 1) * CHUNK {
            let p = vertex_pos(i, j);
            positions.push([p.x, hm.get(i, j), p.y]);
            // Central differences over the whole map keep normals continuous across chunks.
            let (l, r) = (hm.get(i.saturating_sub(1), j), hm.get((i + 1).min(last), j));
            let (t, b) = (hm.get(i, j.saturating_sub(1)), hm.get(i, (j + 1).min(last)));
            let span_x = ((i + 1).min(last) - i.saturating_sub(1)) as f32 * CELL;
            let span_z = ((j + 1).min(last) - j.saturating_sub(1)) as f32 * CELL;
            let n = Vec3::new((l - r) / span_x, 1.0, (t - b) / span_z).normalize();
            normals.push(n.to_array());
            colors.push(blend_weights(hm, i, j));
        }
    }

    // Two triangles per cell split along the 00-11 diagonal (matches `Heightmap::height_at`),
    // wound counter-clockwise from above.
    let mut indices: Vec<u32> = Vec::with_capacity(CHUNK * CHUNK * 6);
    for j in 0..CHUNK {
        for i in 0..CHUNK {
            let v00 = (j * side + i) as u32;
            let v10 = v00 + 1;
            let v01 = v00 + side as u32;
            let v11 = v01 + 1;
            indices.extend_from_slice(&[v00, v01, v11, v00, v11, v10]);
        }
    }

    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colors)
        .with_inserted_indices(Indices::U32(indices))
}

/// Texture blend weights at a vertex (see `assets/shaders/terrain.wesl`).
fn blend_weights(hm: &Heightmap, i: usize, j: usize) -> [f32; 4] {
    let idx = Heightmap::idx(i, j);
    // Ground reshaped by a road shows as bare earth, more so the deeper the cut or fill.
    let earth = smoothstep(0.6, 2.5, (hm.height[idx] - hm.base[idx]).abs());
    // Beaches and banks fade with distance to the nearest water (where water starts out).
    let wet = |a: usize, b: usize| hm.initial_water[Heightmap::idx(a, b)];
    let mut sand = 0.0f32;
    for dj in -3i32..=3 {
        for di in -3i32..=3 {
            let (a, b) = (i as i32 + di, j as i32 + dj);
            if a >= 0 && b >= 0 && (a as usize) < Heightmap::SIDE && (b as usize) < Heightmap::SIDE {
                let dist = Vec2::new(di as f32, dj as f32).length();
                let w = smoothstep(0.05, 0.3, wet(a as usize, b as usize)) * (1.0 - smoothstep(1.0, 3.2, dist));
                sand = sand.max(w);
            }
        }
    }
    // Sand gives way to earthworks where a road cuts through a beach.
    let sand = sand * (1.0 - earth);
    let bed = smoothstep(0.2, 0.7, wet(i, j));
    [sand, earth, bed, 1.0]
}
