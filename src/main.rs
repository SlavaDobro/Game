//! «Долина» — a city builder in a quiet river valley.

mod camera;
mod debug;
mod economy;
mod environment;
mod road_route;
mod people;
mod traffic;
mod roads;
mod terrain;
mod terrain_material;
mod tools;
mod ui;
mod water;

use bevy::{prelude::*, window::PresentMode};

fn main() {
    App::new()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Долина".into(),
                resolution: (1600u32, 900u32).into(),
                present_mode: PresentMode::AutoVsync,
                ..default()
            }),
            ..default()
        }))
        .add_plugins((
            terrain::TerrainPlugin,
            water::WaterPlugin,
            environment::EnvironmentPlugin,
            camera::CameraPlugin,
            economy::EconomyPlugin,
            roads::RoadsPlugin,
            people::PeoplePlugin,
            traffic::TrafficPlugin,
            tools::ToolsPlugin,
            ui::UiPlugin,
            debug::DebugPlugin,
        ))
        .run();
}
