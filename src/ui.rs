//! HUD: city stats, tool bar, status line and controls help.

use bevy::{
    diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin},
    picking::hover::Hovered,
    prelude::*,
    ui::Pressed,
    ui_widgets::{Activate, Button},
};

use crate::economy::Budget;
use crate::roads::RoadNetwork;
use crate::tools::Tool;

pub struct UiPlugin;

impl Plugin for UiPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(FrameTimeDiagnosticsPlugin::default())
            .init_resource::<PointerOverUi>()
            .init_resource::<StatusLine>()
            .add_systems(Startup, spawn_hud)
            .add_systems(
                PreUpdate,
                track_pointer_over_ui.after(bevy::picking::PickingSystems::Hover),
            )
            .add_systems(Update, (update_stats, update_tool_buttons, update_status));
    }
}

/// True while the mouse is over a HUD panel, so world tools ignore clicks there.
#[derive(Resource, Default)]
pub struct PointerOverUi(pub bool);

/// One-line message above the tool bar (results, errors, hints).
#[derive(Resource, Default)]
pub struct StatusLine {
    text: String,
    error: bool,
    ttl: f32,
}

impl StatusLine {
    pub fn info(&mut self, text: impl Into<String>) {
        self.text = text.into();
        self.error = false;
        self.ttl = 4.0;
    }
    pub fn error(&mut self, text: impl Into<String>) {
        self.text = text.into();
        self.error = true;
        self.ttl = 4.0;
    }
}

pub fn fmt_money(v: i64) -> String {
    let s = v.abs().to_string();
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push('\u{202F}');
        }
        out.push(ch);
    }
    format!("{}{} ¤", if v < 0 { "−" } else { "" }, out)
}

const PANEL: Color = Color::srgba(0.09, 0.11, 0.14, 0.86);
const TEXT: Color = Color::srgb(0.93, 0.94, 0.96);
const MUTED: Color = Color::srgb(0.66, 0.70, 0.76);
const ACCENT: Color = Color::srgb(0.36, 0.72, 1.0);
const BTN: Color = Color::srgba(1.0, 1.0, 1.0, 0.06);
const BTN_HOVER: Color = Color::srgba(1.0, 1.0, 1.0, 0.14);
const BTN_ACTIVE: Color = Color::srgb(0.20, 0.45, 0.72);
const ERROR: Color = Color::srgb(1.0, 0.55, 0.50);

fn font(size: f32) -> TextFont {
    TextFont {
        font: FontSource::families("Segoe UI, Arial, sans-serif"),
        font_size: FontSize::Px(size),
        ..default()
    }
}

#[derive(Component)]
struct UiPanel;
#[derive(Component)]
struct MoneyText;
#[derive(Component)]
struct RoadsText;
#[derive(Component)]
struct FpsText;
#[derive(Component)]
struct StatusText;
#[derive(Component)]
struct ToolButton(Tool);

fn panel_node() -> Node {
    Node {
        padding: UiRect::axes(px(14), px(10)),
        border_radius: BorderRadius::all(px(10)),
        ..default()
    }
}

fn spawn_hud(mut commands: Commands) {
    // Stats, top-left.
    commands.spawn((
        UiPanel,
        Hovered::default(),
        Node {
            position_type: PositionType::Absolute,
            top: px(12),
            left: px(12),
            flex_direction: FlexDirection::Column,
            row_gap: px(4),
            ..panel_node()
        },
        BackgroundColor(PANEL),
        children![
            (Text::new("Долина"), font(22.0), TextColor(TEXT)),
            (Text::new(""), font(16.0), TextColor(TEXT), MoneyText),
            (Text::new(""), font(14.0), TextColor(MUTED), RoadsText),
            (Text::new(""), font(12.0), TextColor(MUTED), FpsText),
        ],
    ));

    // Controls help, top-right.
    commands.spawn((
        UiPanel,
        Hovered::default(),
        Node {
            position_type: PositionType::Absolute,
            top: px(12),
            right: px(12),
            flex_direction: FlexDirection::Column,
            row_gap: px(2),
            ..panel_node()
        },
        BackgroundColor(PANEL),
        children![
            (Text::new("Управление"), font(14.0), TextColor(TEXT)),
            (
                Text::new(
                    "WASD / стрелки — сдвиг (Shift — быстрее)\n\
                     Q / E — поворот, колесо — зум\n\
                     средняя кнопка мыши — поворот и наклон\n\
                     1 — дорога, 2 — снос, Esc — отмена\n\
                     ЛКМ — точка дороги, ПКМ — прервать\n\
                     Tab — дорога напрямую / в объезд\n\
                     F12 — скриншот"
                ),
                font(13.0),
                TextColor(MUTED),
            ),
        ],
    ));

    // Status line + tool bar, bottom-center.
    commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                bottom: px(16),
                left: px(0),
                right: px(0),
                flex_direction: FlexDirection::Column,
                align_items: AlignItems::Center,
                row_gap: px(8),
                ..default()
            },
            Pickable::IGNORE,
        ))
        .with_children(|root| {
            root.spawn((
                Node {
                    padding: UiRect::axes(px(12), px(5)),
                    border_radius: BorderRadius::all(px(8)),
                    ..default()
                },
                BackgroundColor(PANEL),
                Pickable::IGNORE,
                children![(Text::new(""), font(15.0), TextColor(TEXT), StatusText, Pickable::IGNORE)],
            ));
            root.spawn((
                UiPanel,
                Hovered::default(),
                Node {
                    column_gap: px(6),
                    padding: UiRect::all(px(6)),
                    ..panel_node()
                },
                BackgroundColor(PANEL),
            ))
            .with_children(|bar| {
                for (tool, key) in [(Tool::Inspect, "Esc"), (Tool::Road, "1"), (Tool::Bulldoze, "2")] {
                    bar.spawn((
                        Button,
                        ToolButton(tool),
                        Hovered::default(),
                        Node {
                            padding: UiRect::axes(px(16), px(8)),
                            min_width: px(110),
                            flex_direction: FlexDirection::Column,
                            align_items: AlignItems::Center,
                            border_radius: BorderRadius::all(px(7)),
                            ..default()
                        },
                        BackgroundColor(BTN),
                        children![
                            (Text::new(tool.label()), font(16.0), TextColor(TEXT), Pickable::IGNORE),
                            (Text::new(key), font(11.0), TextColor(MUTED), Pickable::IGNORE),
                        ],
                    ))
                    .observe(move |_: On<Activate>, mut current: ResMut<Tool>| {
                        *current = tool;
                    });
                }
            });
        });
}

fn track_pointer_over_ui(panels: Query<&Hovered, With<UiPanel>>, mut over: ResMut<PointerOverUi>) {
    let any = panels.iter().any(|h| h.get());
    if over.0 != any {
        over.0 = any;
    }
}

fn update_stats(
    budget: Res<Budget>,
    net: Res<RoadNetwork>,
    diagnostics: Res<DiagnosticsStore>,
    mut money: Single<&mut Text, (With<MoneyText>, Without<RoadsText>, Without<FpsText>)>,
    mut roads: Single<&mut Text, (With<RoadsText>, Without<MoneyText>, Without<FpsText>)>,
    mut fps: Single<&mut Text, (With<FpsText>, Without<MoneyText>, Without<RoadsText>)>,
    mut timer: Local<f32>,
    time: Res<Time>,
) {
    if budget.is_changed() {
        money.0 = format!("Бюджет: {}", fmt_money(budget.money));
    }
    if net.is_changed() {
        roads.0 = format!(
            "Дороги: {:.2} км · перекрёстков: {}",
            net.total_length().abs() / 1000.0, // abs: an empty sum is -0.0
            net.nodes.values().filter(|n| n.segments.len() >= 3).count()
        );
    }
    *timer -= time.delta_secs();
    if *timer <= 0.0 {
        *timer = 0.5;
        if let Some(v) = diagnostics
            .get(&FrameTimeDiagnosticsPlugin::FPS)
            .and_then(|d| d.smoothed())
        {
            fps.0 = format!("{v:.0} FPS");
        }
    }
}

fn update_tool_buttons(
    tool: Res<Tool>,
    mut buttons: Query<(&ToolButton, &Hovered, Has<Pressed>, &mut BackgroundColor)>,
) {
    for (button, hovered, pressed, mut bg) in &mut buttons {
        let color = if button.0 == *tool || pressed {
            BTN_ACTIVE
        } else if hovered.get() {
            BTN_HOVER
        } else {
            BTN
        };
        if bg.0 != color {
            bg.0 = color;
        }
    }
}

fn update_status(
    mut status: ResMut<StatusLine>,
    tool: Res<Tool>,
    draft: Res<crate::tools::RoadDraft>,
    time: Res<Time>,
    mut text: Single<(&mut Text, &mut TextColor), With<StatusText>>,
) {
    let (text, color) = &mut *text;
    status.ttl -= time.delta_secs();
    let (msg, c) = if status.ttl > 0.0 {
        (status.text.clone(), if status.error { ERROR } else { ACCENT })
    } else {
        match *tool {
            Tool::Inspect => ("Выберите инструмент. Карту можно двигать и вращать".to_string(), MUTED),
            Tool::Road => match &draft.plan {
                Some(plan) if draft.start.is_some() => match &plan.error {
                    Some(e) => (e.clone(), ERROR),
                    None => {
                        let other = match draft.mode {
                            crate::roads::RouteMode::Direct => "Tab — в объезд",
                            crate::roads::RouteMode::Detour => "Tab — напрямую",
                        };
                        (format!("{} · ЛКМ — построить · {other}", plan.summary()), TEXT)
                    }
                },
                _ => ("Щёлкните, чтобы начать дорогу".to_string(), TEXT),
            },
            Tool::Bulldoze => ("Щёлкните по дороге, чтобы снести её (вернётся половина стоимости)".to_string(), TEXT),
        }
    };
    if text.0 != msg {
        text.0 = msg;
    }
    if color.0 != c {
        color.0 = c;
    }
}
