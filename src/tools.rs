//! Player tools: road drawing and bulldozing. Turns mouse input into network edits.

use bevy::{prelude::*, window::PrimaryWindow};

use crate::economy::Budget;
use crate::road_route::Span;
use crate::roads::{
    RoadAssets, RoadNetwork, RoadPlan, RouteMode, SnapKind, SnapPoint, TerrainEdited, preview_height,
    preview_mesh, reshape_terrain, span_tint,
};
use crate::terrain::{DirtyChunks, Heightmap};
use crate::ui::{PointerOverUi, StatusLine};
use crate::water::WaterSim;

pub struct ToolsPlugin;

impl Plugin for ToolsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Tool>()
            .init_resource::<CursorGround>()
            .init_resource::<RoadDraft>()
            .add_systems(PostStartup, spawn_preview)
            .add_systems(Startup, gizmos_on_top)
            .add_systems(
                Update,
                (
                    tool_hotkeys,
                    update_cursor_ground,
                    (road_tool, bulldoze_tool),
                    update_preview,
                    draw_tool_gizmos,
                )
                    .chain()
                    .after(crate::camera::CameraSet),
            );
    }
}

#[derive(Resource, Default, Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tool {
    #[default]
    Inspect,
    Road,
    Bulldoze,
}

impl Tool {
    pub fn label(self) -> &'static str {
        match self {
            Tool::Inspect => "Обзор",
            Tool::Road => "Дорога",
            Tool::Bulldoze => "Снос",
        }
    }
}

/// Where the mouse cursor touches the ground, if anywhere.
#[derive(Resource, Default)]
pub struct CursorGround(pub Option<Vec3>);

/// In-progress road: the fixed start point and the current plan to the cursor.
#[derive(Resource, Default)]
pub struct RoadDraft {
    pub start: Option<SnapPoint>,
    pub plan: Option<RoadPlan>,
    pub snap: Option<SnapPoint>,
    pub hover_segment: Option<crate::roads::SegId>,
    /// Straight through obstacles (tunnels, bridges) or around them; Tab switches.
    pub mode: RouteMode,
    /// What the current plan was made for, so it is only re-planned when that changes.
    key: Option<(Vec2, Vec2, RouteMode)>,
}

#[derive(Component)]
struct RoadPreview;

/// Tool overlays draw over trees and terrain so the outline of a planned road is always visible.
fn gizmos_on_top(mut store: ResMut<GizmoConfigStore>) {
    let (config, _) = store.config_mut::<DefaultGizmoConfigGroup>();
    config.depth_bias = -1.0;
    config.line.width = 2.5;
}

fn spawn_preview(mut commands: Commands, mut meshes: ResMut<Assets<Mesh>>, assets: Res<RoadAssets>) {
    commands.spawn((
        Name::new("Road preview"),
        RoadPreview,
        Mesh3d(meshes.add(Mesh::from(Cuboid::new(0.0, 0.0, 0.0)))),
        MeshMaterial3d(assets.preview_ok.clone()),
        Transform::default(),
        Visibility::Hidden,
        bevy::light::NotShadowCaster,
    ));
}

fn tool_hotkeys(
    keys: Res<ButtonInput<KeyCode>>,
    mut tool: ResMut<Tool>,
    mut draft: ResMut<RoadDraft>,
) {
    if keys.just_pressed(KeyCode::Digit1) || keys.just_pressed(KeyCode::KeyR) {
        *tool = Tool::Road;
    }
    if keys.just_pressed(KeyCode::Digit2) || keys.just_pressed(KeyCode::KeyB) {
        *tool = Tool::Bulldoze;
    }
    if keys.just_pressed(KeyCode::Tab) && *tool == Tool::Road {
        draft.mode = match draft.mode {
            RouteMode::Direct => RouteMode::Detour,
            RouteMode::Detour => RouteMode::Direct,
        };
    }
    if keys.just_pressed(KeyCode::Escape) {
        // First Esc drops the road being drawn, second leaves the tool.
        if draft.start.is_some() {
            draft.start = None;
        } else {
            *tool = Tool::Inspect;
        }
    }
    if tool.is_changed() && *tool != Tool::Road {
        draft.start = None;
    }
}

fn update_cursor_ground(
    window: Single<&Window, With<PrimaryWindow>>,
    camera: Single<(&Camera, &GlobalTransform)>,
    heightmap: Res<Heightmap>,
    pointer: Res<PointerOverUi>,
    mut cursor: ResMut<CursorGround>,
) {
    cursor.0 = None;
    if pointer.0 {
        return;
    }
    let (camera, cam_tf) = *camera;
    let Some(pos) = window.cursor_position() else {
        return;
    };
    let Ok(ray) = camera.viewport_to_world(cam_tf, pos) else {
        return;
    };
    cursor.0 = heightmap.raycast(ray);
}

#[allow(clippy::too_many_arguments)]
fn road_tool(
    tool: Res<Tool>,
    mouse: Res<ButtonInput<MouseButton>>,
    cursor: Res<CursorGround>,
    mut draft: ResMut<RoadDraft>,
    mut net: ResMut<RoadNetwork>,
    mut heightmap: ResMut<Heightmap>,
    mut dirty: ResMut<DirtyChunks>,
    mut budget: ResMut<Budget>,
    mut edited: MessageWriter<TerrainEdited>,
    mut status: ResMut<StatusLine>,
    water: Res<WaterSim>,
) {
    if *tool != Tool::Road {
        draft.plan = None;
        draft.snap = None;
        return;
    }
    if mouse.just_pressed(MouseButton::Right) {
        draft.start = None;
    }
    let Some(ground) = cursor.0 else {
        draft.plan = None;
        draft.snap = None;
        return;
    };
    let mut snap = net.snap(ground.xz(), &heightmap);
    // A free end point moves in steps: planning a long road takes a few milliseconds, the
    // detour search more, so it is not redone for every pixel the mouse moves.
    if snap.kind == SnapKind::Free {
        let q = if draft.mode == RouteMode::Detour { 4.0 } else { 1.0 };
        snap.pos = (snap.pos / q).round() * q;
        snap.height = heightmap.height_at(snap.pos);
    }
    draft.snap = Some(snap);
    match draft.start {
        Some(start) => {
            let key = (start.pos, snap.pos, draft.mode);
            if draft.key != Some(key) || draft.plan.is_none() {
                draft.plan = Some(net.plan_route(start, snap, draft.mode, &heightmap, &water, budget.money));
                draft.key = Some(key);
            }
        }
        None => {
            draft.plan = None;
            draft.key = None;
        }
    }

    if !mouse.just_pressed(MouseButton::Left) {
        return;
    }
    match (draft.start, draft.plan.clone()) {
        (None, _) => {
            if Heightmap::in_bounds(snap.pos, 12.0) {
                draft.start = Some(snap);
            }
        }
        (Some(_), Some(plan)) => {
            if let Some(err) = &plan.error {
                status.error(err.clone());
                return;
            }
            let end = build_road(&mut net, &mut heightmap, &mut dirty, &mut budget, &mut edited, &plan);
            status.info(format!("Построено: {}", plan.summary()));
            // Keep drawing from where this piece ended.
            let n = &net.nodes[&end];
            draft.start = Some(SnapPoint { pos: n.pos, height: n.height, kind: SnapKind::Node(end) });
            draft.plan = None;
            draft.key = None;
        }
        _ => {}
    }
}

/// Builds a validated plan, pays for it and reshapes the ground. Shared with the demo script.
pub fn build_road(
    net: &mut RoadNetwork,
    heightmap: &mut Heightmap,
    dirty: &mut DirtyChunks,
    budget: &mut Budget,
    edited: &mut MessageWriter<TerrainEdited>,
    plan: &RoadPlan,
) -> crate::roads::NodeId {
    let end = net.build(plan);
    budget.money -= plan.cost;
    let (min, max) = plan
        .path
        .iter()
        .fold((Vec2::MAX, Vec2::MIN), |(lo, hi), p| (lo.min(p.xz()), hi.max(p.xz())));
    reshape_terrain(net, heightmap, dirty, min, max);
    edited.write(TerrainEdited { min, max });
    end
}

#[allow(clippy::too_many_arguments)]
fn bulldoze_tool(
    tool: Res<Tool>,
    mouse: Res<ButtonInput<MouseButton>>,
    cursor: Res<CursorGround>,
    mut draft: ResMut<RoadDraft>,
    mut net: ResMut<RoadNetwork>,
    mut heightmap: ResMut<Heightmap>,
    mut dirty: ResMut<DirtyChunks>,
    mut budget: ResMut<Budget>,
    mut status: ResMut<StatusLine>,
) {
    draft.hover_segment = None;
    if *tool != Tool::Bulldoze {
        return;
    }
    let Some(ground) = cursor.0 else {
        return;
    };
    let Some(seg) = net.segment_near(ground.xz(), crate::roads::HALF_WIDTH + 1.5) else {
        return;
    };
    draft.hover_segment = Some(seg);
    if mouse.just_pressed(MouseButton::Left)
        && let Some((len, refund)) = demolish_road(&mut net, &mut heightmap, &mut dirty, &mut budget, seg)
    {
        status.info(format!("Снесено {:.0} м дороги, возврат {}", len, crate::ui::fmt_money(refund)));
        draft.hover_segment = None;
    }
}

/// Removes a road segment, refunds half its cost and restores the ground.
/// Returns (length, refund). Shared with the demo script.
pub fn demolish_road(
    net: &mut RoadNetwork,
    heightmap: &mut Heightmap,
    dirty: &mut DirtyChunks,
    budget: &mut Budget,
    seg: crate::roads::SegId,
) -> Option<(f32, i64)> {
    let removed = net.remove_segment(seg)?;
    let refund = removed.cost / 2;
    budget.money += refund;
    let (min, max) = removed.bounds();
    reshape_terrain(net, heightmap, dirty, min, max);
    Some((removed.length(), refund))
}

fn update_preview(
    draft: Res<RoadDraft>,
    heightmap: Res<Heightmap>,
    assets: Res<RoadAssets>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut preview: Query<
        (&Mesh3d, &mut MeshMaterial3d<StandardMaterial>, &mut Visibility),
        With<RoadPreview>,
    >,
) {
    let Ok((mesh, mut material, mut vis)) = preview.single_mut() else {
        return;
    };
    match &draft.plan {
        Some(plan) if draft.start.is_some() => {
            if draft.is_changed() {
                let _ = meshes.insert(mesh.id(), preview_mesh(plan, &heightmap));
            }
            let wanted = if plan.is_valid() { &assets.preview_ok } else { &assets.preview_bad };
            if material.0 != *wanted {
                material.0 = wanted.clone();
            }
            vis.set_if_neq(Visibility::Visible);
        }
        _ => {
            vis.set_if_neq(Visibility::Hidden);
        }
    }
}

fn draw_tool_gizmos(
    tool: Res<Tool>,
    draft: Res<RoadDraft>,
    net: Res<RoadNetwork>,
    heightmap: Res<Heightmap>,
    mut gizmos: Gizmos,
) {
    // Both edges of a road along its centreline.
    let outline = |g: &mut Gizmos, pts: &[Vec3], color: &dyn Fn(usize) -> Color| {
        for (i, w) in pts.windows(2).enumerate() {
            let dir = (w[1] - w[0]).normalize_or_zero();
            let side = Vec3::new(-dir.z, 0.0, dir.x).normalize_or_zero() * crate::roads::HALF_WIDTH;
            let up = Vec3::Y * 0.6;
            g.line(w[0] + side + up, w[1] + side + up, color(i));
            g.line(w[0] - side + up, w[1] - side + up, color(i));
        }
    };
    let circle = |g: &mut Gizmos, p: Vec3, r: f32, c: Color| {
        g.circle(
            Isometry3d::new(p + Vec3::Y * 0.6, Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
            r,
            c,
        );
    };
    match *tool {
        Tool::Road => {
            if let Some(s) = draft.snap {
                let color = match s.kind {
                    SnapKind::Node(_) => Color::srgb(0.3, 1.0, 0.5),
                    SnapKind::Segment(..) => Color::srgb(1.0, 0.85, 0.3),
                    SnapKind::Free => Color::WHITE,
                };
                circle(&mut gizmos, s.world(), 3.0, color);
            }
            if let Some(s) = draft.start {
                circle(&mut gizmos, s.world(), 4.0, Color::srgb(0.3, 0.7, 1.0));
            }
            if let Some(plan) = &draft.plan {
                let base = if plan.is_valid() { [0.35, 0.75, 1.0] } else { [1.0, 0.35, 0.3] };
                let pts: Vec<Vec3> =
                    (0..plan.path.len()).map(|i| plan.path[i].with_y(preview_height(plan, i, &heightmap))).collect();
                let color = |i: usize| {
                    let t = span_tint(plan.spans.get(i).copied().unwrap_or(Span::Ground));
                    Color::srgb(base[0] * t[0], base[1] * t[1], base[2] * t[2])
                };
                outline(&mut gizmos, &pts, &color);
                for &(i, _) in plan.points.iter().skip(1).take(plan.points.len().saturating_sub(2)) {
                    circle(&mut gizmos, plan.path[i], 3.5, Color::srgb(1.0, 0.85, 0.3));
                }
            }
        }
        Tool::Bulldoze => {
            if let Some(seg) = draft.hover_segment
                && net.segments.contains_key(&seg)
            {
                let s = &net.segments[&seg];
                let red = Color::srgb(1.0, 0.25, 0.2);
                outline(&mut gizmos, &s.path, &|_| red);
            }
        }
        Tool::Inspect => {}
    }
}
