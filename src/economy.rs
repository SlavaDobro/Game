//! City budget. For now only roads cost money; taxes come with zoning.

use bevy::prelude::*;

pub const START_MONEY: i64 = 150_000;

pub struct EconomyPlugin;

impl Plugin for EconomyPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(Budget { money: START_MONEY });
    }
}

#[derive(Resource)]
pub struct Budget {
    pub money: i64,
}
