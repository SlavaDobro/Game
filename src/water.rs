//! Water: a shallow-water simulation on the terrain grid and its rendering.
//!
//! Uses the "virtual pipes" model: every grid point holds a water column, neighbors exchange
//! water through pipes driven by the difference in water surface height. Water therefore flows
//! downhill, fills hollows, backs up behind obstacles and reacts to any change of the ground
//! (roads today, a terraforming tool later), because each step reads the current terrain.
//!
//! The sea around the island is a fixed-level reservoir (the border cells); springs add water.
//! The water surface is a mesh rebuilt from the simulation; `assets/shaders/water.wesl` draws
//! ripples that drift with the simulated flow, foam on fast or shallow water and depth tinting.

use bevy::{
    asset::RenderAssetUsages,
    camera::visibility::NoFrustumCulling,
    light::NotShadowCaster,
    mesh::{Indices, PrimitiveTopology, VertexAttributeValues},
    pbr::{ExtendedMaterial, MaterialExtension},
    prelude::*,
    render::render_resource::AsBindGroup,
    shader::ShaderRef,
};

use crate::terrain::{CELL, HALF, Heightmap, WATER_LEVEL, assets_dir, vertex_pos};

const SIDE: usize = Heightmap::SIDE;
const GRAVITY: f32 = 9.81;
/// Simulation step. Small enough to stay stable for the deepest lake cells.
const STEP: f32 = 1.0 / 30.0;
/// Most steps run in one frame, so a hitch doesn't snowball.
const MAX_STEPS_PER_FRAME: u32 = 4;
/// Steps simulated at startup so the river is already flowing when the game opens.
const WARMUP_STEPS: u32 = 3000;
const WARMUP_STEP: f32 = 0.15;
/// Water shallower than this counts as dry ground.
pub const WET_DEPTH: f32 = 0.1;
/// Manning roughness of the river bed (natural channel).
const MANNING_N: f32 = 0.035;

pub type WaterMaterial = ExtendedMaterial<StandardMaterial, WaterExtension>;

pub struct WaterPlugin;

impl Plugin for WaterPlugin {
    fn build(&self, app: &mut App) {
        let sim = {
            let hm = app.world().resource::<Heightmap>();
            let mut sim = WaterSim::load(hm);
            let t = std::time::Instant::now();
            for _ in 0..WARMUP_STEPS {
                sim.step(WARMUP_STEP, &hm.height);
            }
            info!("water warm-up: {:.0} ms", t.elapsed().as_secs_f32() * 1000.0);
            sim
        };
        app.insert_resource(sim)
            .add_plugins(MaterialPlugin::<WaterMaterial>::default())
            .add_systems(Startup, spawn_water)
            .add_systems(Update, (simulate, update_water_mesh).chain());
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Spring {
    pub pos: Vec2,
    /// Flow in cubic meters per second.
    pub flow: f32,
}

#[derive(Resource)]
pub struct WaterSim {
    pub depth: Vec<f32>,
    /// Outflow through the pipes to the -x, +x, -z, +z neighbors (m^3/s).
    flux: Vec<[f32; 4]>,
    /// Depth-averaged velocity (m/s), x and z.
    pub velocity: Vec<Vec2>,
    pub springs: Vec<Spring>,
    accumulator: f32,
    /// Set when the depth changed and the mesh needs a refresh.
    changed: bool,
}

impl WaterSim {
    fn load(hm: &Heightmap) -> Self {
        let path = assets_dir().join("terrain").join("springs.txt");
        let springs = std::fs::read_to_string(&path)
            .map(|text| parse_springs(&text))
            .unwrap_or_else(|e| {
                warn!("{}: {e}, the river will have no source", path.display());
                Vec::new()
            });
        Self {
            depth: hm.initial_water.clone(),
            flux: vec![[0.0; 4]; SIDE * SIDE],
            velocity: vec![Vec2::ZERO; SIDE * SIDE],
            springs,
            accumulator: 0.0,
            changed: true,
        }
    }

    /// Water depth at a world position (bilinear).
    pub fn depth_at(&self, p: Vec2) -> f32 {
        let g = crate::terrain::to_grid(p).clamp(Vec2::ZERO, Vec2::splat((SIDE - 1) as f32 - 0.001));
        let (i, j) = (g.x as usize, g.y as usize);
        let (fx, fz) = (g.x - i as f32, g.y - j as f32);
        let d = |a: usize, b: usize| self.depth[b * SIDE + a];
        let top = d(i, j) * (1.0 - fx) + d(i + 1, j) * fx;
        let bottom = d(i, j + 1) * (1.0 - fx) + d(i + 1, j + 1) * fx;
        top * (1.0 - fz) + bottom * fz
    }

    /// True if any grid point around `p` holds water.
    pub fn is_wet(&self, p: Vec2) -> bool {
        let g = crate::terrain::to_grid(p).clamp(Vec2::ZERO, Vec2::splat((SIDE - 1) as f32 - 0.001));
        let (i, j) = (g.x as usize, g.y as usize);
        [(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)]
            .iter()
            .any(|&(a, b)| self.depth[b * SIDE + a] > WET_DEPTH)
    }

    /// Advances the simulation by `dt` seconds over the terrain `ground`.
    pub fn step(&mut self, dt: f32, ground: &[f32]) {
        let n = SIDE;
        let area = CELL * CELL;
        // Each pipe has length CELL and a cross-section CELL wide and as deep as the water
        // it drains (upwind), so flux += dt * (CELL * d) * g * dh / CELL = dt * g * d * dh.
        // A fixed CELL^2 cross-section would accelerate shallow water as if it were 4 m deep.
        let damping = 0.999;
        let manning = GRAVITY * MANNING_N * MANNING_N;

        // 1. Update outflow through each pipe.
        for j in 0..n {
            for i in 0..n {
                let idx = j * n + i;
                let d = self.depth[idx];
                let h = ground[idx] + d;
                let surface = |o: usize| ground[o] + self.depth[o];
                let k = dt * GRAVITY * d;
                let mut f = self.flux[idx];
                // Bed friction (Manning): shallow fast water is slowed the most, which keeps
                // streams from racing downhill as a thin film.
                let speed = self.velocity[idx].length();
                if speed > 0.0 {
                    let dm = d.max(0.05);
                    let friction = 1.0 / (1.0 + dt * manning * speed / (dm * dm.cbrt()));
                    for v in &mut f {
                        *v *= friction;
                    }
                }
                f[0] = if i > 0 { (f[0] * damping + k * (h - surface(idx - 1))).max(0.0) } else { 0.0 };
                f[1] = if i + 1 < n { (f[1] * damping + k * (h - surface(idx + 1))).max(0.0) } else { 0.0 };
                f[2] = if j > 0 { (f[2] * damping + k * (h - surface(idx - n))).max(0.0) } else { 0.0 };
                f[3] = if j + 1 < n { (f[3] * damping + k * (h - surface(idx + n))).max(0.0) } else { 0.0 };
                // Never send away more water than the column holds.
                let out = (f[0] + f[1] + f[2] + f[3]) * dt;
                let volume = d * area;
                if out > volume {
                    let s = if out > 0.0 { volume / out } else { 0.0 };
                    for v in &mut f {
                        *v *= s;
                    }
                }
                self.flux[idx] = f;
            }
        }

        // 2. Move water and derive velocities.
        for j in 0..n {
            for i in 0..n {
                let idx = j * n + i;
                let f = self.flux[idx];
                let from_left = if i > 0 { self.flux[idx - 1][1] } else { 0.0 };
                let from_right = if i + 1 < n { self.flux[idx + 1][0] } else { 0.0 };
                let from_top = if j > 0 { self.flux[idx - n][3] } else { 0.0 };
                let from_bottom = if j + 1 < n { self.flux[idx + n][2] } else { 0.0 };
                let inflow = from_left + from_right + from_top + from_bottom;
                let outflow = f[0] + f[1] + f[2] + f[3];
                let old = self.depth[idx];
                let new = (old + dt * (inflow - outflow) / area).max(0.0);
                self.depth[idx] = new;

                let mean = 0.5 * (old + new);
                self.velocity[idx] = if mean > 0.02 {
                    let wx = 0.5 * (from_left - f[0] + f[1] - from_right);
                    let wz = 0.5 * (from_top - f[2] + f[3] - from_bottom);
                    (Vec2::new(wx, wz) / (CELL * mean)).clamp_length_max(6.0)
                } else {
                    Vec2::ZERO
                };
            }
        }

        // 3. Springs feed the river.
        for s in &self.springs {
            let g = crate::terrain::to_grid(s.pos).round();
            let (ci, cj) = (g.x as i32, g.y as i32);
            // Spread over 3x3 points so the source doesn't spike.
            let per = s.flow * dt / (9.0 * area);
            for dj in -1..=1 {
                for di in -1..=1 {
                    let (a, b) = (ci + di, cj + dj);
                    if a >= 0 && b >= 0 && (a as usize) < n && (b as usize) < n {
                        self.depth[b as usize * n + a as usize] += per;
                    }
                }
            }
        }

        // 4. The lake at the border holds a fixed level and absorbs whatever flows in.
        for t in 0..n {
            for idx in [t, (n - 1) * n + t, t * n, t * n + n - 1] {
                self.depth[idx] = (WATER_LEVEL - ground[idx]).max(0.0);
            }
        }
        self.changed = true;
    }
}

fn parse_springs(text: &str) -> Vec<Spring> {
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .filter_map(|l| {
            let v: Vec<f32> = l.split_whitespace().filter_map(|t| t.parse().ok()).collect();
            (v.len() >= 3).then(|| Spring { pos: Vec2::new(v[0], v[1]), flow: v[2] })
        })
        .collect()
}

fn simulate(mut sim: ResMut<WaterSim>, hm: Res<Heightmap>, time: Res<Time>) {
    sim.accumulator += time.delta_secs();
    let mut steps = 0;
    while sim.accumulator >= STEP && steps < MAX_STEPS_PER_FRAME {
        sim.step(STEP, &hm.height);
        sim.accumulator -= STEP;
        steps += 1;
    }
    if steps == MAX_STEPS_PER_FRAME {
        sim.accumulator = 0.0;
    }
}

// ---------------------------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------------------------

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
pub struct WaterExtension {
    /// rgb: shallow water tint.
    #[uniform(100)]
    pub shallow: LinearRgba,
    /// rgb: deep water tint.
    #[uniform(100)]
    pub deep: LinearRgba,
    /// x: ripple scale, y: ripple strength, z: foam amount, w: unused.
    #[uniform(100)]
    pub params: Vec4,
}

impl MaterialExtension for WaterExtension {
    fn fragment_shader() -> ShaderRef {
        "shaders/water.wesl".into()
    }
}

#[derive(Component)]
struct WaterSurface;

/// Grid vertices first, then the lake ring around the map.
const RING_VERTS: usize = 8;

fn spawn_water(
    mut commands: Commands,
    sim: Res<WaterSim>,
    hm: Res<Heightmap>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<WaterMaterial>>,
) {
    let n = SIDE;
    let mut indices: Vec<u32> = Vec::with_capacity((n - 1) * (n - 1) * 6 + 24);
    for j in 0..n - 1 {
        for i in 0..n - 1 {
            let a = (j * n + i) as u32;
            let (b, c, d) = (a + 1, a + n as u32, a + n as u32 + 1);
            // Same diagonal as the terrain, wound counter-clockwise seen from above.
            indices.extend_from_slice(&[a, c, d, a, d, b]);
        }
    }
    // Lake ring: an inner square on the map border and an outer square far away.
    let base = (n * n) as u32;
    let (inner, outer) = (base, base + 4);
    for k in 0..4u32 {
        let (i0, i1, o0, o1) = (inner + k, inner + (k + 1) % 4, outer + k, outer + (k + 1) % 4);
        indices.extend_from_slice(&[i0, o0, o1, i0, o1, i1]);
    }

    let vertex_count = n * n + RING_VERTS;
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, vec![[0.0f32; 3]; vertex_count])
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0f32, 1.0, 0.0]; vertex_count])
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, vec![[0.0f32; 2]; vertex_count])
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_1, vec![[0.0f32; 2]; vertex_count])
        .with_inserted_indices(Indices::U32(indices));
    write_surface(&mut mesh, &sim, &hm);
    fix_ring_winding(&mut mesh);

    commands.spawn((
        Name::new("Water"),
        WaterSurface,
        Mesh3d(meshes.add(mesh)),
        MeshMaterial3d(materials.add(WaterMaterial {
            base: StandardMaterial {
                base_color: Color::WHITE,
                alpha_mode: AlphaMode::Blend,
                perceptual_roughness: 0.16,
                reflectance: 0.5,
                double_sided: true,
                cull_mode: None,
                ..default()
            },
            extension: WaterExtension {
                shallow: LinearRgba::from(Color::srgb(0.25, 0.52, 0.55)),
                deep: LinearRgba::from(Color::srgb(0.05, 0.19, 0.30)),
                params: Vec4::new(0.2, 0.55, 0.8, 0.0),
            },
        })),
        Transform::default(),
        NoFrustumCulling,
        NotShadowCaster,
    ));
}

/// Makes the lake ring triangles face up regardless of corner order.
fn fix_ring_winding(mesh: &mut Mesh) {
    let positions: Vec<[f32; 3]> = match mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
        Some(VertexAttributeValues::Float32x3(p)) => p.clone(),
        _ => return,
    };
    if let Some(Indices::U32(idx)) = mesh.indices_mut() {
        let start = idx.len() - 24;
        for tri in idx[start..].chunks_exact_mut(3) {
            let p = |k: u32| Vec3::from(positions[k as usize]);
            let n = (p(tri[1]) - p(tri[0])).cross(p(tri[2]) - p(tri[0]));
            if n.y < 0.0 {
                tri.swap(1, 2);
            }
        }
    }
}

fn update_water_mesh(
    mut sim: ResMut<WaterSim>,
    hm: Res<Heightmap>,
    surface: Query<&Mesh3d, With<WaterSurface>>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    if !sim.changed {
        return;
    }
    sim.changed = false;
    let Ok(handle) = surface.single() else {
        return;
    };
    if let Some(mut mesh) = meshes.get_mut(&handle.0) {
        write_surface(&mut mesh, &sim, &hm);
    }
}

/// Writes water surface heights, normals, depth (uv0.x) and flow velocity (uv1) into the mesh.
fn write_surface(mesh: &mut Mesh, sim: &WaterSim, hm: &Heightmap) {
    let n = SIDE;
    let surface = |i: usize, j: usize| {
        let idx = j * n + i;
        let d = sim.depth[idx];
        // Dry points sink under the ground so the surface fades out along the shore.
        if d > 0.01 { hm.height[idx] + d } else { hm.height[idx] - 0.4 }
    };

    if let Some(VertexAttributeValues::Float32x3(pos)) = mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION) {
        for j in 0..n {
            for i in 0..n {
                let p = vertex_pos(i, j);
                pos[j * n + i] = [p.x, surface(i, j), p.y];
            }
        }
        // The sea reaches the horizon (the camera sees up to 20 km).
        let far = 20_000.0;
        let ring = [
            [-HALF, -HALF], [HALF, -HALF], [HALF, HALF], [-HALF, HALF],
            [-far, -far], [far, -far], [far, far], [-far, far],
        ];
        for (k, c) in ring.iter().enumerate() {
            pos[n * n + k] = [c[0], WATER_LEVEL, c[1]];
        }
    }
    if let Some(VertexAttributeValues::Float32x3(nrm)) = mesh.attribute_mut(Mesh::ATTRIBUTE_NORMAL) {
        for j in 0..n {
            for i in 0..n {
                let (l, r) = (surface(i.saturating_sub(1), j), surface((i + 1).min(n - 1), j));
                let (t, b) = (surface(i, j.saturating_sub(1)), surface(i, (j + 1).min(n - 1)));
                let v = Vec3::new(l - r, 2.0 * CELL, t - b).normalize();
                nrm[j * n + i] = v.to_array();
            }
        }
    }
    if let Some(VertexAttributeValues::Float32x2(uv)) = mesh.attribute_mut(Mesh::ATTRIBUTE_UV_0) {
        for (k, d) in sim.depth.iter().enumerate() {
            uv[k] = [*d, 0.0];
        }
        for k in 0..RING_VERTS {
            uv[n * n + k] = [8.0, 0.0];
        }
    }
    if let Some(VertexAttributeValues::Float32x2(uv)) = mesh.attribute_mut(Mesh::ATTRIBUTE_UV_1) {
        for (k, v) in sim.velocity.iter().enumerate() {
            uv[k] = [v.x, v.y];
        }
    }
}
