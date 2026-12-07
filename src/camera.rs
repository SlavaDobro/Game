//! RTS-style camera: pan (WASD / arrows / edge-free), zoom (wheel), rotate (Q/E, middle mouse).

use bevy::{
    anti_alias::taa::TemporalAntiAliasing,
    camera::Exposure,
    core_pipeline::tonemapping::Tonemapping,
    light::AtmosphereEnvironmentMapLight,
    pbr::{AtmosphereSettings, ContactShadows, ScreenSpaceAmbientOcclusion},
    post_process::bloom::Bloom,
    input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll, MouseScrollUnit},
    prelude::*,
};

use crate::terrain::{HALF, Heightmap};

pub struct CameraPlugin;

impl Plugin for CameraPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, spawn_camera)
            .add_systems(Update, (camera_input, camera_apply).chain().in_set(CameraSet));
    }
}

/// Camera update systems; tools run after them.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct CameraSet;

#[derive(Component)]
pub struct RtsCamera {
    /// Point on the ground the camera orbits around.
    pub focus: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    target_focus: Vec3,
    target_yaw: f32,
    target_pitch: f32,
    target_distance: f32,
}

impl RtsCamera {
    pub const MIN_DIST: f32 = 18.0;
    pub const MAX_DIST: f32 = 1100.0;

    pub fn new(focus: Vec3, yaw: f32, pitch: f32, distance: f32) -> Self {
        Self {
            focus,
            yaw,
            pitch,
            distance,
            target_focus: focus,
            target_yaw: yaw,
            target_pitch: pitch,
            target_distance: distance,
        }
    }

    /// Jumps the camera immediately (used by scripted screenshots).
    pub fn snap_to(&mut self, focus: Vec3, yaw: f32, pitch: f32, distance: f32) {
        *self = Self::new(focus, yaw, pitch, distance);
    }
}

fn spawn_camera(mut commands: Commands, heightmap: Res<Heightmap>) {
    let focus = Vec3::new(-40.0, heightmap.height_at(Vec2::new(-40.0, 60.0)), 60.0);
    commands.spawn((
        Name::new("Main camera"),
        Camera3d::default(),
        Projection::Perspective(PerspectiveProjection { far: 20_000.0, ..default() }),
        RtsCamera::new(focus, 0.6, 0.85, 320.0),
        Transform::default(),
        // Physically based look: a real sky (the atmosphere also hazes distant terrain),
        // sunlight in lux with a matching camera exposure, filmic tone mapping.
        AtmosphereSettings::default(),
        AtmosphereEnvironmentMapLight::default(),
        Exposure::SUNLIGHT,
        Tonemapping::AgX,
        Bloom::NATURAL,
        // Soft contact darkening in creases, under trees and along road edges.
        ScreenSpaceAmbientOcclusion {
            radius: 1.6,
            ..default()
        },
        ContactShadows::default(),
        // TAA replaces MSAA: it smooths edges and foliage shimmer when the camera moves.
        Msaa::Off,
        TemporalAntiAliasing::default(),
    ));
}

fn camera_input(
    mut cams: Query<&mut RtsCamera>,
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    scroll: Res<AccumulatedMouseScroll>,
    time: Res<Time>,
    heightmap: Res<Heightmap>,
    pointer: Res<crate::ui::PointerOverUi>,
) {
    let Ok(mut cam) = cams.single_mut() else {
        return;
    };
    let dt = time.delta_secs();

    // Pan relative to the current heading. Speed scales with zoom so it feels constant on screen.
    let mut pan = Vec2::ZERO;
    if keys.any_pressed([KeyCode::KeyW, KeyCode::ArrowUp]) {
        pan.y += 1.0;
    }
    if keys.any_pressed([KeyCode::KeyS, KeyCode::ArrowDown]) {
        pan.y -= 1.0;
    }
    if keys.any_pressed([KeyCode::KeyA, KeyCode::ArrowLeft]) {
        pan.x -= 1.0;
    }
    if keys.any_pressed([KeyCode::KeyD, KeyCode::ArrowRight]) {
        pan.x += 1.0;
    }
    let fast = if keys.pressed(KeyCode::ShiftLeft) { 2.5 } else { 1.0 };
    if pan != Vec2::ZERO {
        let speed = (cam.target_distance * 1.1 + 40.0) * fast * dt;
        let forward = Vec3::new(-cam.target_yaw.sin(), 0.0, -cam.target_yaw.cos());
        let right = Vec3::new(cam.target_yaw.cos(), 0.0, -cam.target_yaw.sin());
        let delta = (forward * pan.y + right * pan.x).normalize() * speed;
        cam.target_focus += delta;
    }

    // Rotate with Q/E.
    let mut rot = 0.0;
    if keys.pressed(KeyCode::KeyQ) {
        rot += 1.0;
    }
    if keys.pressed(KeyCode::KeyE) {
        rot -= 1.0;
    }
    cam.target_yaw += rot * 1.6 * dt;

    // Middle mouse drag: yaw and pitch.
    if mouse.pressed(MouseButton::Middle) {
        cam.target_yaw -= motion.delta.x * 0.005;
        cam.target_pitch = (cam.target_pitch + motion.delta.y * 0.004).clamp(0.25, 1.45);
    }
    // Page Up / Down tilt for keyboard users.
    if keys.pressed(KeyCode::PageUp) {
        cam.target_pitch = (cam.target_pitch + dt).min(1.45);
    }
    if keys.pressed(KeyCode::PageDown) {
        cam.target_pitch = (cam.target_pitch - dt).max(0.25);
    }

    // Zoom: exponential so each notch feels the same at any height.
    if !pointer.0 {
        let lines = match scroll.unit {
            MouseScrollUnit::Line => scroll.delta.y,
            MouseScrollUnit::Pixel => scroll.delta.y / 40.0,
        };
        if lines != 0.0 {
            cam.target_distance = (cam.target_distance * 0.86f32.powf(lines))
                .clamp(RtsCamera::MIN_DIST, RtsCamera::MAX_DIST);
        }
    }
    if keys.pressed(KeyCode::Equal) || keys.pressed(KeyCode::NumpadAdd) {
        cam.target_distance = (cam.target_distance * (1.0 - 1.5 * dt)).max(RtsCamera::MIN_DIST);
    }
    if keys.pressed(KeyCode::Minus) || keys.pressed(KeyCode::NumpadSubtract) {
        cam.target_distance = (cam.target_distance * (1.0 + 1.5 * dt)).min(RtsCamera::MAX_DIST);
    }

    // Keep focus on the map and on the ground.
    let limit = HALF - 20.0;
    cam.target_focus.x = cam.target_focus.x.clamp(-limit, limit);
    cam.target_focus.z = cam.target_focus.z.clamp(-limit, limit);
    cam.target_focus.y = heightmap
        .height_at(Vec2::new(cam.target_focus.x, cam.target_focus.z))
        .max(crate::terrain::WATER_LEVEL);
}

fn camera_apply(
    mut cams: Query<(&mut RtsCamera, &mut Transform)>,
    time: Res<Time>,
    heightmap: Res<Heightmap>,
) {
    let Ok((mut cam, mut transform)) = cams.single_mut() else {
        return;
    };
    // Frame-rate independent smoothing.
    let k = 1.0 - (-14.0 * time.delta_secs()).exp();
    let kf = 1.0 - (-6.0 * time.delta_secs()).exp();
    // Smooth the vertical focus more softly so hills don't jolt the view.
    let y = cam.focus.y + (cam.target_focus.y - cam.focus.y) * kf;
    cam.focus = cam.focus.lerp(cam.target_focus, k);
    cam.focus.y = y;
    cam.yaw += (cam.target_yaw - cam.yaw) * k;
    cam.pitch += (cam.target_pitch - cam.pitch) * k;
    cam.distance += (cam.target_distance - cam.distance) * k;

    let offset = Vec3::new(
        cam.yaw.sin() * cam.pitch.cos(),
        cam.pitch.sin(),
        cam.yaw.cos() * cam.pitch.cos(),
    ) * cam.distance;
    let mut eye = cam.focus + offset;
    // Never dip below the terrain.
    let ground = heightmap.height_at(Vec2::new(eye.x, eye.z)).max(0.0);
    eye.y = eye.y.max(ground + 4.0);
    *transform = Transform::from_translation(eye).looking_at(cam.focus, Vec3::Y);
}
