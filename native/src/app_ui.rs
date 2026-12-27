//! Windows 11 Fluent Dark themed `eframe` / `egui` control panel for Voice Isolator.
//!
//! Features:
//! - Windows 11 native font pair (Segoe UI + Yu Gothic UI) with aligned baselines
//! - DWM dark title bar on Windows 11 (`DWMWA_USE_IMMUTABLE_DARK_MODE`)
//! - Fluent Dark layered surfaces, rounded corners, and `#60CDFF` dark-mode accent
//! - Win11-style ToggleSwitch for ON / OFF and Segmented Control for delay modes
//! - Pixel-aligned rows (`horizontal_centered`, fixed label/value columns)
//! - Real-time lock-free input/output dB meters with peak hold and gate threshold marker
//! - Live inference telemetry tiles + latency / buffer-ahead trend graphs
//! - Close-to-tray behavior (X button hides window; tray icon restores it)

use crate::audio_wasapi::{list_devices, AudioDeviceInfo};
use crate::config::{is_autostart_enabled, set_autostart_enabled};
use crate::tray_ui::{
    color_for_kind, request_exit, restart_monitor, restart_stream, set_buffer_blocks, set_enabled,
    LatencyPoint, TrayShared, TrayStatusKind,
};
use crate::updater::{current_version, download_and_install, UpdateState};
use eframe::egui::{
    self, Align, Color32, CornerRadius, FontId, Layout, Pos2, Rect, RichText, Sense, Stroke,
    StrokeKind, Vec2,
};
use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const DB_MIN: f32 = -60.0;
const DB_MAX: f32 = 0.0;

// --- Windows 11 Fluent Dark palette ---
const BG_BASE: Color32 = Color32::from_rgb(32, 32, 32); // #202020
const BG_CARD: Color32 = Color32::from_rgb(43, 43, 43); // #2B2B2B
const BG_INSET: Color32 = Color32::from_rgb(28, 28, 28); // #1C1C1C
const BG_CTRL: Color32 = Color32::from_rgb(53, 53, 53); // #353535
const BG_CTRL_HOVER: Color32 = Color32::from_rgb(62, 62, 62); // #3E3E3E
const BG_CTRL_ACTIVE: Color32 = Color32::from_rgb(41, 41, 41); // #292929
const BORDER_CARD: Color32 = Color32::from_rgb(58, 58, 58); // #3A3A3A
const BORDER_CTRL: Color32 = Color32::from_rgb(72, 72, 72); // #484848
const ACCENT: Color32 = Color32::from_rgb(96, 205, 255); // #60CDFF Win11 Dark Accent
const ACCENT_HOVER: Color32 = Color32::from_rgb(120, 214, 255);
const TEXT_PRIMARY: Color32 = Color32::from_rgb(243, 243, 243); // #F3F3F3
const TEXT_SECONDARY: Color32 = Color32::from_rgb(176, 176, 176); // #B0B0B0
const TEXT_MUTED: Color32 = Color32::from_rgb(130, 130, 130); // #828282
const COL_OK: Color32 = Color32::from_rgb(108, 203, 95); // #6CCB5F
const COL_WARN: Color32 = Color32::from_rgb(242, 201, 76); // #F2C94C
const COL_ERR: Color32 = Color32::from_rgb(240, 100, 108); // #F0646C
const COL_FORCED: Color32 = Color32::from_rgb(245, 155, 66); // #F59B42

const LABEL_COL_W: f32 = 34.0;
const ROW_H: f32 = 24.0;

pub struct VoiceIsolatorApp {
    shared: Arc<Mutex<TrayShared>>,
    inputs: Vec<AudioDeviceInfo>,
    outputs: Vec<AudioDeviceInfo>,
    in_db_smooth: f32,
    out_db_smooth: f32,
    in_peak_hold: f32,
    out_peak_hold: f32,
    last_meter_tick: Instant,
    gain_db: f32,
    comp_enabled: bool,
    comp_threshold_db: f32,
    comp_ratio: f32,
    comp_gr_smooth: f32,
    gate_enabled: bool,
    gate_threshold_db: f32,
    autostart: bool,
    auto_update: bool,
    idle_sleep: bool,
    config_dirty: bool,
    last_config_save: Instant,
    dwm_dark_applied: bool,
    last_auto_fit_h: Option<f32>,
    hidden_in_tray: bool,
    was_minimized: bool,
}

impl VoiceIsolatorApp {
    pub fn new(cc: &eframe::CreationContext<'_>, shared: Arc<Mutex<TrayShared>>) -> Self {
        install_japanese_font(&cc.egui_ctx);
        apply_win11_dark_theme(&cc.egui_ctx);

        let (
            gain_db,
            comp_enabled,
            comp_threshold_db,
            comp_ratio,
            gate_enabled,
            gate_threshold_db,
            auto_update,
            idle_sleep,
        ) = {
            let mut st = shared.lock().unwrap();
            st.egui_ctx = Some(cc.egui_ctx.clone());
            (
                st.cfg.input_gain_db,
                st.cfg.comp_enabled,
                st.cfg.comp_threshold_db,
                st.cfg.comp_ratio,
                st.cfg.gate_enabled,
                st.cfg.gate_threshold_db,
                st.cfg.auto_update,
                st.cfg.idle_sleep,
            )
        };

        let inputs = list_devices(true).unwrap_or_default();
        let outputs = list_devices(false).unwrap_or_default();
        let autostart = is_autostart_enabled();

        let start_minimized = std::env::args().any(|a| a == "--minimized");
        Self {
            shared,
            inputs,
            outputs,
            in_db_smooth: DB_MIN,
            out_db_smooth: DB_MIN,
            in_peak_hold: DB_MIN,
            out_peak_hold: DB_MIN,
            last_meter_tick: Instant::now(),
            gain_db,
            comp_enabled,
            comp_threshold_db,
            comp_ratio,
            comp_gr_smooth: 0.0,
            gate_enabled,
            gate_threshold_db,
            autostart,
            auto_update,
            idle_sleep,
            config_dirty: false,
            last_config_save: Instant::now(),
            dwm_dark_applied: false,
            last_auto_fit_h: None,
            hidden_in_tray: start_minimized,
            was_minimized: false,
        }
    }

    fn refresh_devices(&mut self) {
        self.inputs = list_devices(true).unwrap_or_default();
        self.outputs = list_devices(false).unwrap_or_default();
    }

    fn update_meters(&mut self) {
        let dt = self.last_meter_tick.elapsed().as_secs_f32().clamp(0.001, 0.25);
        self.last_meter_tick = Instant::now();

        let (in_peak, out_peak, comp_gr_db) = {
            let st = self.shared.lock().unwrap();
            let (i, o) = st.params.take_peaks();
            (i, o, st.params.take_comp_gr_db())
        };

        let in_db = amp_to_db(in_peak);
        let out_db = amp_to_db(out_peak);

        let decay = 32.0 * dt;
        let hold_decay = 14.0 * dt;

        self.in_db_smooth = if in_db > self.in_db_smooth {
            in_db
        } else {
            (self.in_db_smooth - decay).max(DB_MIN)
        };
        self.out_db_smooth = if out_db > self.out_db_smooth {
            out_db
        } else {
            (self.out_db_smooth - decay).max(DB_MIN)
        };

        self.in_peak_hold = if in_db > self.in_peak_hold {
            in_db
        } else {
            (self.in_peak_hold - hold_decay).max(self.in_db_smooth)
        };
        self.out_peak_hold = if out_db > self.out_peak_hold {
            out_db
        } else {
            (self.out_peak_hold - hold_decay).max(self.out_db_smooth)
        };

        let gr_decay = 24.0 * dt;
        self.comp_gr_smooth = if comp_gr_db > self.comp_gr_smooth {
            comp_gr_db
        } else {
            (self.comp_gr_smooth - gr_decay).max(0.0)
        };
    }

    fn flush_config_if_dirty(&mut self) {
        if self.config_dirty && self.last_config_save.elapsed() >= Duration::from_millis(400) {
            let mut st = self.shared.lock().unwrap();
            st.cfg.input_gain_db = self.gain_db;
            st.cfg.comp_enabled = self.comp_enabled;
            st.cfg.comp_threshold_db = self.comp_threshold_db;
            st.cfg.comp_ratio = self.comp_ratio;
            st.cfg.gate_enabled = self.gate_enabled;
            st.cfg.gate_threshold_db = self.gate_threshold_db;
            let _ = st.cfg.save();
            self.config_dirty = false;
            self.last_config_save = Instant::now();
        }
    }
}

impl eframe::App for VoiceIsolatorApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if !self.dwm_dark_applied {
            apply_dwm_dark_titlebar();
            self.dwm_dark_applied = true;
        }

        // Sync hidden_in_tray with actual OS window visibility at frame start so restoring
        // via shortcut/taskbar/second-instance can never stay stuck in 1 FPS tray throttle.
        let is_minimized = ctx.input(|i| i.viewport().minimized == Some(true));
        if self.hidden_in_tray
            && !is_minimized
            && (ctx.input(|i| i.viewport().focused == Some(true) || i.pointer.has_pointer())
                || is_main_window_visible())
        {
            self.hidden_in_tray = false;
        }

        // Handle tray icon left-click restore request first so it always wins
        let show_req = self
            .shared
            .lock()
            .unwrap()
            .show_window_req
            .swap(false, Ordering::AcqRel);
        if show_req {
            self.hidden_in_tray = false;
            ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
            ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(false));
            ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
        } else {
            // Handle close-to-tray and minimize-to-tray vs explicit exit
            let close_req = ctx.input(|i| i.viewport().close_requested());
            if close_req {
                let exiting = self.shared.lock().unwrap().exit_req.load(Ordering::Acquire);
                if !exiting {
                    self.hidden_in_tray = true;
                    ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                    ctx.send_viewport_cmd(egui::ViewportCommand::Visible(false));
                }
            } else if is_minimized && !self.was_minimized && !self.hidden_in_tray {
                self.hidden_in_tray = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Visible(false));
            }
        }
        self.was_minimized = is_minimized;

        self.update_meters();
        self.flush_config_if_dirty();

        // Snapshot shared state quickly so audio/worker threads never wait on UI rendering
        let (enabled, cur_in, cur_out, cur_mon, mon_enabled, buf_blocks, gate_open, status, update_state) = {
            let st = self.shared.lock().unwrap();
            (
                st.cfg.enabled,
                st.cfg.input_device_name.clone(),
                st.cfg.output_device_name.clone(),
                st.cfg.monitor_device_name.clone(),
                st.cfg.monitor_enabled,
                st.cfg.buffer_blocks.clamp(2, 4),
                st.params.gate_open(),
                st.status.clone(),
                st.update_state.clone(),
            )
        };

        let (sr, sg, sb) = color_for_kind(status.kind);
        let status_color = Color32::from_rgb(sr, sg, sb);
        let status_label = match status.kind {
            TrayStatusKind::Loading => status.summary.as_str(),
            TrayStatusKind::Wet => "稼働中 (AIノイズ除去)",
            TrayStatusKind::Fallback => "フォールバック (生マイク)",
            TrayStatusKind::Bypass => "バイパス (OFF)",
            TrayStatusKind::Error => "エラー",
        };

        // Footer bar (left: update check status, right: autostart checkbox)
        let footer_resp = egui::TopBottomPanel::bottom("footer")
            .frame(
                egui::Frame::new()
                    .fill(BG_BASE)
                    .stroke(Stroke::new(1.0_f32, BORDER_CARD))
                    .inner_margin(egui::Margin::symmetric(14, 8)),
            )
            .show(ctx, |ui| {
                ui.allocate_ui_with_layout(
                    Vec2::new(ui.available_width(), 24.0),
                    Layout::left_to_right(Align::Center),
                    |ui| {
                        let (upd_text, upd_color) = match &update_state {
                            UpdateState::Checking => ("チェック中...".to_string(), TEXT_MUTED),
                            UpdateState::UpToDate => ("最新".to_string(), COL_OK),
                            UpdateState::Available(info) => {
                                (format!("更新あり (v{})", info.version), ACCENT)
                            }
                            UpdateState::Downloading(ver) => {
                                (format!("更新中 (v{})...", ver), ACCENT)
                            }
                            UpdateState::Failed(_) => ("更新失敗".to_string(), COL_ERR),
                            UpdateState::CheckFailed => ("チェック失敗".to_string(), COL_WARN),
                        };
                        ui.label(RichText::new(upd_text).size(11.5).color(upd_color));

                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 12.0;
                            if ui
                                .checkbox(
                                    &mut self.autostart,
                                    RichText::new("Windows 起動時に自動起動")
                                        .size(11.5)
                                        .color(TEXT_SECONDARY),
                                )
                                .changed()
                            {
                                if let Err(e) = set_autostart_enabled(self.autostart) {
                                    self.autostart = !self.autostart;
                                    let mut st = self.shared.lock().unwrap();
                                    st.status.last_error =
                                        Some(format!("自動起動設定エラー: {e}"));
                                }
                            }
                            if ui
                                .checkbox(
                                    &mut self.auto_update,
                                    RichText::new("自動更新")
                                        .size(11.5)
                                        .color(TEXT_SECONDARY),
                                )
                                .changed()
                            {
                                let mut st = self.shared.lock().unwrap();
                                st.cfg.auto_update = self.auto_update;
                                let _ = st.cfg.save();
                            }
                            if ui
                                .checkbox(
                                    &mut self.idle_sleep,
                                    RichText::new("無音時省電力")
                                        .size(11.5)
                                        .color(TEXT_SECONDARY),
                                )
                                .on_hover_text("喋っていない無音区間は GPU 推論を自動停止します（発話時に即復帰）")
                                .changed()
                            {
                                let mut st = self.shared.lock().unwrap();
                                st.cfg.idle_sleep = self.idle_sleep;
                                let _ = st.cfg.save();
                            }
                        });
                    },
                );
            });
        let footer_h = footer_resp.response.rect.height();

        // Main content (no ScrollArea so height auto-fits cleanly without scroll resize loops)
        let mut content_bottom = 0.0_f32;
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(BG_BASE)
                    .inner_margin(egui::Margin::symmetric(12, 10)),
            )
            .show(ctx, |ui| {
                {
                    let ui = ui;
                    {
                        // Header: Title + Status + Win11 ToggleSwitch
                        ui.allocate_ui_with_layout(
                            Vec2::new(ui.available_width(), 44.0),
                            Layout::left_to_right(Align::Center),
                            |ui| {
                                ui.vertical(|ui| {
                                    ui.spacing_mut().item_spacing.y = 2.0;
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 8.0;
                                        ui.label(
                                            RichText::new("Voice Isolator")
                                                .size(19.0)
                                                .strong()
                                                .color(TEXT_PRIMARY),
                                        );
                                        ui.label(
                                            RichText::new(format!("v{}", current_version()))
                                                .size(11.0)
                                                .color(TEXT_MUTED),
                                        );
                                    });
                                    ui.allocate_ui_with_layout(
                                        Vec2::new(ui.available_width() - 100.0, 16.0),
                                        Layout::left_to_right(Align::Center),
                                        |ui| {
                                            ui.spacing_mut().item_spacing.x = 6.0;
                                            let (dot_rect, _) = ui.allocate_exact_size(
                                                Vec2::splat(8.0),
                                                Sense::hover(),
                                            );
                                            ui.painter().circle_filled(
                                                dot_rect.center(),
                                                4.0,
                                                status_color,
                                            );
                                            ui.label(
                                                RichText::new(status_label)
                                                    .size(12.0)
                                                    .color(status_color),
                                            );
                                        },
                                    );
                                });

                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.spacing_mut().item_spacing.x = 8.0;
                                    if win11_toggle_switch(ui, enabled).clicked() {
                                        set_enabled(&self.shared, !enabled);
                                    }
                                    ui.label(
                                        RichText::new(if enabled { "ON" } else { "OFF" })
                                            .size(12.5)
                                            .strong()
                                            .color(if enabled { ACCENT } else { TEXT_MUTED }),
                                    );
                                });
                            },
                        );

                        // Subtle Win11 update banner when a newer exe release is available
                        match &update_state {
                            UpdateState::Available(info) => {
                                ui.add_space(6.0);
                                egui::Frame::new()
                                    .fill(Color32::from_rgb(26, 46, 62))
                                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(56, 128, 176)))
                                    .corner_radius(CornerRadius::same(8))
                                    .inner_margin(egui::Margin::symmetric(10, 6))
                                    .show(ui, |ui| {
                                        ui.allocate_ui_with_layout(
                                            Vec2::new(ui.available_width(), 24.0),
                                            Layout::left_to_right(Align::Center),
                                            |ui| {
                                                ui.label(
                                                    RichText::new(format!(
                                                        "新しいバージョン v{} が利用可能です（exe のみ高速更新）",
                                                        info.version
                                                    ))
                                                    .size(11.5)
                                                    .color(TEXT_PRIMARY),
                                                );
                                                ui.with_layout(
                                                    Layout::right_to_left(Align::Center),
                                                    |ui| {
                                                        let btn = egui::Button::new(
                                                            RichText::new("更新して再起動")
                                                                .size(11.5)
                                                                .strong()
                                                                .color(Color32::from_rgb(16, 16, 16)),
                                                        )
                                                        .fill(ACCENT)
                                                        .corner_radius(CornerRadius::same(5))
                                                        .min_size(Vec2::new(108.0, 22.0));
                                                        if ui.add(btn).clicked() {
                                                            let info_dl = info.clone();
                                                            let sh_dl = Arc::clone(&self.shared);
                                                            if let Ok(mut st) = sh_dl.lock() {
                                                                st.update_state =
                                                                    UpdateState::Downloading(
                                                                        info_dl.version.clone(),
                                                                    );
                                                            }
                                                            let _ = std::thread::Builder::new()
                                                                .name("exe-updater".to_string())
                                                                .spawn(move || {
                                                                    match download_and_install(
                                                                        &info_dl,
                                                                    ) {
                                                                        Ok(()) => {
                                                                            request_exit(&sh_dl);
                                                                        }
                                                                        Err(e) => {
                                                                            if let Ok(mut st) =
                                                                                sh_dl.lock()
                                                                            {
                                                                                st.update_state = UpdateState::Failed(format!(
                                                                                    "更新に失敗しました: {e:#}"
                                                                                ));
                                                                            }
                                                                        }
                                                                    }
                                                                });
                                                        }
                                                    },
                                                );
                                            },
                                        );
                                    });
                            }
                            UpdateState::Downloading(ver) => {
                                ui.add_space(6.0);
                                egui::Frame::new()
                                    .fill(Color32::from_rgb(26, 46, 62))
                                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(56, 128, 176)))
                                    .corner_radius(CornerRadius::same(8))
                                    .inner_margin(egui::Margin::symmetric(10, 6))
                                    .show(ui, |ui| {
                                        ui.set_width(ui.available_width());
                                        ui.label(
                                            RichText::new(format!(
                                                "v{} をダウンロード中... 完了後に自動再起動します",
                                                ver
                                            ))
                                            .size(11.5)
                                            .color(ACCENT),
                                        );
                                    });
                            }
                            UpdateState::Failed(msg) => {
                                ui.add_space(6.0);
                                egui::Frame::new()
                                    .fill(Color32::from_rgb(64, 34, 37))
                                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(160, 74, 82)))
                                    .corner_radius(CornerRadius::same(8))
                                    .inner_margin(egui::Margin::symmetric(10, 6))
                                    .show(ui, |ui| {
                                        ui.set_width(ui.available_width());
                                        ui.label(
                                            RichText::new(msg)
                                                .size(11.5)
                                                .color(Color32::from_rgb(255, 200, 204)),
                                        );
                                    });
                            }
                            UpdateState::Checking
                            | UpdateState::UpToDate
                            | UpdateState::CheckFailed => {}
                        }

                        if let Some(err) = &status.last_error {
                            ui.add_space(6.0);
                            egui::Frame::new()
                                .fill(Color32::from_rgb(64, 34, 37))
                                .stroke(Stroke::new(1.0_f32, Color32::from_rgb(160, 74, 82)))
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(egui::Margin::symmetric(10, 8))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.label(
                                        RichText::new(err)
                                            .size(11.5)
                                            .color(Color32::from_rgb(255, 200, 204)),
                                    );
                                });
                        }

                        ui.add_space(10.0);

                        // 2-column landscape layout: Left = Devices + Meters + Input, Right = Status/Graphs
                        let col_gap = 10.0;
                        let total_w = ui.available_width();
                        let left_w = ((total_w - col_gap) * 0.46).clamp(320.0, 420.0);
                        let right_w = (total_w - col_gap - left_w).max(320.0);

                        ui.horizontal_top(|ui| {
                            ui.spacing_mut().item_spacing.x = col_gap;

                            // Left column: Audio Devices + Level meters + Input adjustment
                            ui.allocate_ui_with_layout(
                                Vec2::new(left_w, 0.0),
                                Layout::top_down(Align::LEFT),
                                |ui| {
                                    ui.set_width(left_w);

                                    // Card 1: Audio Devices (top-left)
                                    card(ui, "オーディオデバイス", |ui| {
                                        let selected_in_label = cur_in
                                            .clone()
                                            .unwrap_or_else(|| "既定のマイク".to_string());
                                        let selected_out_label = cur_out
                                            .clone()
                                            .unwrap_or_else(|| "既定の出力".to_string());

                                        // Input device row
                                        ui.allocate_ui_with_layout(
                                            Vec2::new(ui.available_width(), 28.0),
                                            Layout::left_to_right(Align::Center),
                                            |ui| {
                                                fixed_label(ui, "入力", LABEL_COL_W, TEXT_SECONDARY);
                                                ui.spacing_mut().item_spacing.x = 6.0;
                                                let combo_w =
                                                    (ui.available_width() - 34.0).max(120.0);
                                                let mut changed_in: Option<String> = None;
                                                egui::ComboBox::from_id_salt("input_dev_combo")
                                                    .width(combo_w)
                                                    .height(260.0)
                                                    .selected_text(truncate(&selected_in_label, 36))
                                                    .show_ui(ui, |ui| {
                                                        for d in &self.inputs {
                                                            let is_sel = cur_in.as_deref()
                                                                == Some(d.name.as_str());
                                                            if ui
                                                                .selectable_label(is_sel, &d.name)
                                                                .clicked()
                                                                && !is_sel
                                                            {
                                                                changed_in = Some(d.name.clone());
                                                            }
                                                        }
                                                    });
                                                let ref_btn = egui::Button::new(
                                                    RichText::new("↻")
                                                        .size(14.0)
                                                        .color(TEXT_PRIMARY),
                                                )
                                                .fill(BG_CTRL)
                                                .stroke(Stroke::new(1.0_f32, BORDER_CTRL))
                                                .corner_radius(CornerRadius::same(5))
                                                .min_size(Vec2::new(28.0, 24.0));
                                                if ui
                                                    .add(ref_btn)
                                                    .on_hover_text("デバイス一覧を更新")
                                                    .clicked()
                                                {
                                                    self.refresh_devices();
                                                }
                                                if let Some(new_name) = changed_in {
                                                    {
                                                        let mut st = self.shared.lock().unwrap();
                                                        st.cfg.input_device_name = Some(new_name);
                                                        let _ = st.cfg.save();
                                                    }
                                                    restart_stream(&self.shared);
                                                }
                                            },
                                        );

                                        ui.add_space(6.0);

                                        // Output device row
                                        ui.allocate_ui_with_layout(
                                            Vec2::new(ui.available_width(), 28.0),
                                            Layout::left_to_right(Align::Center),
                                            |ui| {
                                                fixed_label(ui, "出力", LABEL_COL_W, TEXT_SECONDARY);
                                                ui.spacing_mut().item_spacing.x = 6.0;
                                                let combo_w = ui.available_width().max(120.0);
                                                let mut changed_out: Option<String> = None;
                                                egui::ComboBox::from_id_salt("output_dev_combo")
                                                    .width(combo_w)
                                                    .height(260.0)
                                                    .selected_text(truncate(
                                                        &selected_out_label,
                                                        42,
                                                    ))
                                                    .show_ui(ui, |ui| {
                                                        for d in &self.outputs {
                                                            let is_sel = cur_out.as_deref()
                                                                == Some(d.name.as_str());
                                                            if ui
                                                                .selectable_label(is_sel, &d.name)
                                                                .clicked()
                                                                && !is_sel
                                                            {
                                                                changed_out = Some(d.name.clone());
                                                            }
                                                        }
                                                    });
                                                if let Some(new_name) = changed_out {
                                                    {
                                                        let mut st = self.shared.lock().unwrap();
                                                        st.cfg.output_device_name = Some(new_name);
                                                        let _ = st.cfg.save();
                                                    }
                                                    restart_stream(&self.shared);
                                                }
                                            },
                                        );

                                        ui.add_space(8.0);
                                        draw_hairline(ui);
                                        ui.add_space(6.0);

                                        // Monitor section (without volume adjustment)
                                        let mut mon_en = mon_enabled;
                                        ui.allocate_ui_with_layout(
                                            Vec2::new(ui.available_width(), ROW_H),
                                            Layout::left_to_right(Align::Center),
                                            |ui| {
                                                if ui
                                                    .checkbox(
                                                        &mut mon_en,
                                                        RichText::new("モニター出力")
                                                            .size(12.5)
                                                            .color(TEXT_PRIMARY),
                                                    )
                                                    .changed()
                                                {
                                                    {
                                                        let mut st = self.shared.lock().unwrap();
                                                        st.cfg.monitor_enabled = mon_en;
                                                        let _ = st.cfg.save();
                                                    }
                                                    restart_monitor(&self.shared);
                                                }
                                            },
                                        );

                                        ui.add_space(4.0);
                                        ui.add_enabled_ui(mon_en, |ui| {
                                            let selected_mon_label = cur_mon
                                                .clone()
                                                .unwrap_or_else(|| {
                                                    "既定の再生デバイス".to_string()
                                                });
                                            ui.allocate_ui_with_layout(
                                                Vec2::new(ui.available_width(), 28.0),
                                                Layout::left_to_right(Align::Center),
                                                |ui| {
                                                    fixed_label(
                                                        ui,
                                                        "出力",
                                                        LABEL_COL_W,
                                                        TEXT_SECONDARY,
                                                    );
                                                    ui.spacing_mut().item_spacing.x = 6.0;
                                                    let combo_w = ui.available_width().max(120.0);
                                                    let mut changed_mon: Option<String> = None;
                                                    egui::ComboBox::from_id_salt(
                                                        "monitor_dev_combo",
                                                    )
                                                    .width(combo_w)
                                                    .height(260.0)
                                                    .selected_text(truncate(
                                                        &selected_mon_label,
                                                        42,
                                                    ))
                                                    .show_ui(ui, |ui| {
                                                        for d in &self.outputs {
                                                            let is_sel = cur_mon.as_deref()
                                                                == Some(d.name.as_str());
                                                            if ui
                                                                .selectable_label(is_sel, &d.name)
                                                                .clicked()
                                                                && !is_sel
                                                            {
                                                                changed_mon = Some(d.name.clone());
                                                            }
                                                        }
                                                    });
                                                    if let Some(new_name) = changed_mon {
                                                        {
                                                            let mut st =
                                                                self.shared.lock().unwrap();
                                                            st.cfg.monitor_device_name =
                                                                Some(new_name);
                                                            let _ = st.cfg.save();
                                                        }
                                                        restart_monitor(&self.shared);
                                                    }
                                                },
                                            );
                                        });

                                        ui.add_space(6.0);
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 4.0;
                                            ui.label(
                                                RichText::new("仮想マイク: VB-CABLE (donationware)")
                                                    .size(10.5)
                                                    .color(TEXT_MUTED),
                                            );
                                            ui.hyperlink_to(
                                                RichText::new("www.vb-cable.com")
                                                    .size(10.5)
                                                    .color(ACCENT),
                                                "https://www.vb-cable.com",
                                            );
                                        });
                                    });

                                    ui.add_space(8.0);

                                    // Card 2: Real-time dB level meters
                                    card(ui, "レベルメーター", |ui| {
                                        let gate_mark = if self.gate_enabled {
                                            Some(self.gate_threshold_db)
                                        } else {
                                            None
                                        };
                                        draw_meter_row(
                                            ui,
                                            "入力",
                                            self.in_db_smooth,
                                            self.in_peak_hold,
                                            gate_mark,
                                        );
                                        ui.add_space(8.0);
                                        draw_meter_row(
                                            ui,
                                            "出力",
                                            self.out_db_smooth,
                                            self.out_peak_hold,
                                            None,
                                        );
                                    });

                                    ui.add_space(8.0);

                                    // Card 3: Compressor (with Input Gain folded inside) & Simple Noise Gate
                                    card(ui, "コンプレッサー", |ui| {
                                        // Compressor toggle + live GR indicator
                                        ui.allocate_ui_with_layout(
                                            Vec2::new(ui.available_width(), ROW_H),
                                            Layout::left_to_right(Align::Center),
                                            |ui| {
                                                ui.spacing_mut().item_spacing.x = 6.0;
                                                if ui
                                                    .checkbox(
                                                        &mut self.comp_enabled,
                                                        RichText::new("コンプレッサー有効")
                                                            .size(12.5)
                                                            .color(TEXT_PRIMARY),
                                                    )
                                                    .changed()
                                                {
                                                    self.shared
                                                        .lock()
                                                        .unwrap()
                                                        .params
                                                        .set_comp_enabled(self.comp_enabled);
                                                    self.config_dirty = true;
                                                }
                                                ui.with_layout(
                                                    Layout::right_to_left(Align::Center),
                                                    |ui| {
                                                        let gr_txt = if self.comp_enabled {
                                                            format!("GR -{:.1} dB", self.comp_gr_smooth)
                                                        } else {
                                                            "GR --".to_string()
                                                        };
                                                        let gr_col = if self.comp_enabled && self.comp_gr_smooth > 0.3 {
                                                            COL_WARN
                                                        } else {
                                                            TEXT_MUTED
                                                        };
                                                        ui.label(
                                                            RichText::new(gr_txt)
                                                                .size(11.5)
                                                                .monospace()
                                                                .color(gr_col),
                                                        );
                                                    },
                                                );
                                            },
                                        );

                                        // Thin GR reduction bar
                                        let (gr_rect, _) = ui.allocate_exact_size(
                                            Vec2::new(ui.available_width(), 5.0),
                                            Sense::hover(),
                                        );
                                        let gp = ui.painter();
                                        gp.rect_filled(gr_rect, CornerRadius::same(2), BG_INSET);
                                        if self.comp_enabled && self.comp_gr_smooth > 0.05 {
                                            let frac = (self.comp_gr_smooth / 24.0).clamp(0.0, 1.0);
                                            let fw = gr_rect.width() * frac;
                                            let bar = Rect::from_min_size(
                                                Pos2::new(gr_rect.right() - fw, gr_rect.top()),
                                                Vec2::new(fw, gr_rect.height()),
                                            );
                                            gp.rect_filled(bar, CornerRadius::same(2), COL_WARN);
                                        }

                                        ui.add_space(6.0);

                                        // Input Gain (folded inside Compressor section)
                                        ui.allocate_ui_with_layout(
                                            Vec2::new(ui.available_width(), ROW_H),
                                            Layout::left_to_right(Align::Center),
                                            |ui| {
                                                ui.label(
                                                    RichText::new("ゲイン")
                                                        .size(12.5)
                                                        .color(TEXT_PRIMARY),
                                                );
                                                ui.with_layout(
                                                    Layout::right_to_left(Align::Center),
                                                    |ui| {
                                                        ui.spacing_mut().item_spacing.x = 8.0;
                                                        let rst = egui::Button::new(
                                                            RichText::new("0 dB")
                                                                .size(11.0)
                                                                .color(TEXT_SECONDARY),
                                                        )
                                                        .fill(BG_CTRL)
                                                        .stroke(Stroke::new(1.0_f32, BORDER_CTRL))
                                                        .corner_radius(CornerRadius::same(4))
                                                        .min_size(Vec2::new(42.0, 20.0));
                                                        if ui.add(rst).clicked() {
                                                            self.gain_db = 0.0;
                                                            self.shared
                                                                .lock()
                                                                .unwrap()
                                                                .params
                                                                .set_input_gain_db(0.0);
                                                            self.config_dirty = true;
                                                        }
                                                        ui.label(
                                                            RichText::new(format!(
                                                                "{:+.1} dB",
                                                                self.gain_db
                                                            ))
                                                            .size(12.0)
                                                            .monospace()
                                                            .color(TEXT_SECONDARY),
                                                        );
                                                    },
                                                );
                                            },
                                        );
                                        ui.add_space(2.0);
                                        let full_w = ui.available_width();
                                        ui.spacing_mut().slider_width = full_w - 6.0;
                                        if ui
                                            .add(
                                                egui::Slider::new(&mut self.gain_db, -18.0..=18.0)
                                                    .show_value(false)
                                                    .step_by(0.5),
                                            )
                                            .changed()
                                        {
                                            self.shared
                                                .lock()
                                                .unwrap()
                                                .params
                                                .set_input_gain_db(self.gain_db);
                                            self.config_dirty = true;
                                        }

                                        ui.add_space(6.0);
                                        ui.add_enabled_ui(self.comp_enabled, |ui| {
                                            ui.allocate_ui_with_layout(
                                                Vec2::new(ui.available_width(), ROW_H),
                                                Layout::left_to_right(Align::Center),
                                                |ui| {
                                                    ui.label(
                                                        RichText::new("しきい値")
                                                            .size(12.0)
                                                            .color(TEXT_SECONDARY),
                                                    );
                                                    ui.with_layout(
                                                        Layout::right_to_left(Align::Center),
                                                        |ui| {
                                                            ui.label(
                                                                RichText::new(format!(
                                                                    "{:.0} dB",
                                                                    self.comp_threshold_db
                                                                ))
                                                                .size(12.0)
                                                                .monospace()
                                                                .color(TEXT_SECONDARY),
                                                            );
                                                        },
                                                    );
                                                },
                                            );
                                            let full_w = ui.available_width();
                                            ui.spacing_mut().slider_width = full_w - 6.0;
                                            if ui
                                                .add(
                                                    egui::Slider::new(
                                                        &mut self.comp_threshold_db,
                                                        -40.0..=-3.0,
                                                    )
                                                    .show_value(false)
                                                    .step_by(1.0),
                                                )
                                                .changed()
                                            {
                                                self.shared
                                                    .lock()
                                                    .unwrap()
                                                    .params
                                                    .set_comp_threshold_db(self.comp_threshold_db);
                                                self.config_dirty = true;
                                            }

                                            ui.add_space(4.0);
                                            ui.allocate_ui_with_layout(
                                                Vec2::new(ui.available_width(), ROW_H),
                                                Layout::left_to_right(Align::Center),
                                                |ui| {
                                                    ui.label(
                                                        RichText::new("圧縮比")
                                                            .size(12.0)
                                                            .color(TEXT_SECONDARY),
                                                    );
                                                    ui.with_layout(
                                                        Layout::right_to_left(Align::Center),
                                                        |ui| {
                                                            ui.label(
                                                                RichText::new(format!(
                                                                    "{:.1} : 1",
                                                                    self.comp_ratio
                                                                ))
                                                                .size(12.0)
                                                                .monospace()
                                                                .color(TEXT_SECONDARY),
                                                            );
                                                        },
                                                    );
                                                },
                                            );
                                            let full_w = ui.available_width();
                                            ui.spacing_mut().slider_width = full_w - 6.0;
                                            if ui
                                                .add(
                                                    egui::Slider::new(
                                                        &mut self.comp_ratio,
                                                        1.5..=10.0,
                                                    )
                                                    .show_value(false)
                                                    .step_by(0.5),
                                                )
                                                .changed()
                                            {
                                                self.shared
                                                    .lock()
                                                    .unwrap()
                                                    .params
                                                    .set_comp_ratio(self.comp_ratio);
                                                self.config_dirty = true;
                                            }
                                        });

                                        ui.add_space(8.0);
                                        draw_hairline(ui);
                                        ui.add_space(6.0);
                                        ui.allocate_ui_with_layout(
                                            Vec2::new(ui.available_width(), ROW_H),
                                            Layout::left_to_right(Align::Center),
                                            |ui| {
                                                ui.spacing_mut().item_spacing.x = 6.0;
                                                if ui
                                                    .checkbox(
                                                        &mut self.gate_enabled,
                                                        RichText::new("簡易ノイズゲート")
                                                            .size(12.5)
                                                            .color(TEXT_PRIMARY),
                                                    )
                                                    .changed()
                                                {
                                                    self.shared
                                                        .lock()
                                                        .unwrap()
                                                        .params
                                                        .set_gate_enabled(self.gate_enabled);
                                                    self.config_dirty = true;
                                                }
                                                if self.gate_enabled {
                                                    ui.add_space(2.0);
                                                    let (dot_rect, _) = ui.allocate_exact_size(
                                                        Vec2::splat(8.0),
                                                        Sense::hover(),
                                                    );
                                                    let c = if gate_open {
                                                        COL_OK
                                                    } else {
                                                        TEXT_MUTED
                                                    };
                                                    ui.painter().circle_filled(
                                                        dot_rect.center(),
                                                        3.8,
                                                        c,
                                                    );
                                                    ui.label(
                                                        RichText::new(if gate_open {
                                                            "開"
                                                        } else {
                                                            "閉"
                                                        })
                                                        .size(11.5)
                                                        .color(c),
                                                    );
                                                }
                                                ui.with_layout(
                                                    Layout::right_to_left(Align::Center),
                                                    |ui| {
                                                        ui.label(
                                                            RichText::new(format!(
                                                                "{:.0} dB",
                                                                self.gate_threshold_db
                                                            ))
                                                            .size(12.0)
                                                            .monospace()
                                                            .color(TEXT_SECONDARY),
                                                        );
                                                    },
                                                );
                                            },
                                        );
                                        ui.add_space(2.0);
                                        ui.add_enabled_ui(self.gate_enabled, |ui| {
                                            let full_w = ui.available_width();
                                            ui.spacing_mut().slider_width = full_w - 6.0;
                                            if ui
                                                .add(
                                                    egui::Slider::new(
                                                        &mut self.gate_threshold_db,
                                                        -60.0..=-12.0,
                                                    )
                                                    .show_value(false)
                                                    .step_by(1.0),
                                                )
                                                .changed()
                                            {
                                                self.shared
                                                    .lock()
                                                    .unwrap()
                                                    .params
                                                    .set_gate_threshold_db(self.gate_threshold_db);
                                                self.config_dirty = true;
                                            }
                                        });
                                    });
                                },
                            );

                            // Right column: Inference Status & Graphs
                            ui.allocate_ui_with_layout(
                                Vec2::new(right_w, 0.0),
                                Layout::top_down(Align::LEFT),
                                |ui| {
                                    ui.set_width(right_w);

                                    // Card 4: Telemetry & Delay Mode
                                    card(ui, "推論ステータス・遅延モード", |ui| {
                                        // Win11 segmented control for delay modes
                                        let modes = [
                                            (2usize, "低遅延 (223ms)"),
                                            (3usize, "標準 (303ms)"),
                                            (4usize, "安定 (383ms)"),
                                        ];
                                        if let Some(next_blocks) =
                                            segmented_control(ui, &modes, buf_blocks)
                                        {
                                            set_buffer_blocks(&self.shared, next_blocks);
                                        }

                                        ui.add_space(8.0);
                                        let s1 = status
                                            .avg_1l_ms
                                            .map(|v| format!("{v:.1}ms"))
                                            .unwrap_or_else(|| "-".to_string());
                                        let kv_s = format!("{:.1}s / 8.0s", status.kv_age_sec);
                                        let ahead_s = format!("{:.0}ms", status.ahead_ms);
                                        let ahead_color = if status.ahead_ms < status.budget_ms {
                                            COL_WARN
                                        } else {
                                            COL_OK
                                        };
                                        let fb_s = format!("{:.1}%", status.fallback_pct);
                                        let fb_color = if status.fallback_pct >= 5.0 {
                                            COL_ERR
                                        } else if status.fallback_pct > 0.0 {
                                            COL_WARN
                                        } else {
                                            COL_OK
                                        };

                                        ui.columns(4, |cols| {
                                            metric_tile(&mut cols[0], "推論時間", &s1, ACCENT);
                                            metric_tile(
                                                &mut cols[1],
                                                "バッファ余裕",
                                                &ahead_s,
                                                ahead_color,
                                            );
                                            metric_tile(
                                                &mut cols[2],
                                                "フォールバック",
                                                &fb_s,
                                                fb_color,
                                            );
                                            metric_tile(
                                                &mut cols[3],
                                                "KV 経過",
                                                &kv_s,
                                                TEXT_PRIMARY,
                                            );
                                        });

                                        ui.add_space(8.0);
                                        ui.label(
                                            RichText::new("推論時間 (ms)")
                                                .size(11.0)
                                                .color(TEXT_SECONDARY),
                                        );
                                        ui.add_space(3.0);
                                        draw_latency_graph(
                                            ui,
                                            &status.latency_history,
                                            status.budget_ms as f32,
                                        );

                                        ui.add_space(8.0);
                                        ui.label(
                                            RichText::new("バッファ余裕 (ms)")
                                                .size(11.0)
                                                .color(TEXT_SECONDARY),
                                        );
                                        ui.add_space(3.0);
                                        draw_ahead_graph(
                                            ui,
                                            &status.latency_history,
                                            status.budget_ms as f32,
                                        );

                                        ui.add_space(8.0);
                                        ui.horizontal_wrapped(|ui| {
                                            ui.spacing_mut().item_spacing = Vec2::new(4.0, 2.0);
                                            ui.label(
                                                RichText::new(format!(
                                                    "上限 {:.0}ms  |  遅延破棄 {}  |  入力破棄 {}  |  mix {:.2}  |  リセット:",
                                                    status.budget_ms,
                                                    status.dropped_late,
                                                    status.dropped_in,
                                                    status.wet_mix
                                                ))
                                                .size(10.5)
                                                .color(TEXT_MUTED),
                                            );
                                            ui.label(
                                                RichText::new(format!(
                                                    "無音 {}",
                                                    status.silence_resets
                                                ))
                                                .size(10.5)
                                                .color(COL_OK),
                                            );
                                            ui.label(
                                                RichText::new("/").size(10.5).color(TEXT_MUTED),
                                            );
                                            ui.label(
                                                RichText::new(format!(
                                                    "強制 {}",
                                                    status.forced_resets
                                                ))
                                                .size(10.5)
                                                .color(COL_FORCED),
                                            );
                                        });
                                    });
                                },
                            );
                        });
                    }
                    content_bottom = ui.min_rect().bottom();
                }
            });

        // Auto-fit window height to the exact laid-out content + bottom margin + footer
        let target_h = (content_bottom + 10.0 + footer_h).ceil().clamp(360.0, 900.0);
        let need_resize = self
            .last_auto_fit_h
            .map(|prev| (prev - target_h).abs() > 2.0)
            .unwrap_or(true);
        if need_resize {
            self.last_auto_fit_h = Some(target_h);
            ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(Vec2::new(
                860.0, target_h,
            )));
        }

        // Throttle repaints heavily while hidden in tray to minimize background OpenGL usage
        // (reduces exposure to NVIDIA OpenGL Driver Error 10 during GPU resets/updates),
        // and throttle during GPU warmup so OpenGL doesn't contend with CUDA compilation.
        let repaint_ms = if self.hidden_in_tray {
            1000
        } else if status.kind == TrayStatusKind::Loading {
            200
        } else {
            16
        };
        ctx.request_repaint_after(Duration::from_millis(repaint_ms));
    }
}

/// Windows 11-style pill toggle switch (44 x 22).
fn win11_toggle_switch(ui: &mut egui::Ui, on: bool) -> egui::Response {
    let size = Vec2::new(44.0, 22.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let hovered = response.hovered();
    let p = ui.painter();

    let (track_fill, track_stroke, thumb_fill) = if on {
        (
            if hovered { ACCENT_HOVER } else { ACCENT },
            Stroke::NONE,
            Color32::from_rgb(16, 16, 16),
        )
    } else {
        (
            if hovered {
                Color32::from_rgb(56, 56, 56)
            } else {
                Color32::from_rgb(38, 38, 38)
            },
            Stroke::new(1.0_f32, Color32::from_rgb(154, 154, 154)),
            Color32::from_rgb(208, 208, 208),
        )
    };

    p.rect_filled(rect, CornerRadius::same(11), track_fill);
    if track_stroke != Stroke::NONE {
        p.rect_stroke(rect, CornerRadius::same(11), track_stroke, StrokeKind::Inside);
    }

    let t = ui
        .ctx()
        .animate_bool_responsive(response.id.with("win11_sw"), on);
    let pad = 4.0;
    let r = if hovered { 7.0 } else { 6.0 };
    let cx = egui::lerp((rect.left() + pad + 6.5)..=(rect.right() - pad - 6.5), t);
    p.circle_filled(Pos2::new(cx, rect.center().y), r, thumb_fill);

    response
}

/// Windows 11-style 3-way segmented control with subtle bottom accent indicator.
fn segmented_control(ui: &mut egui::Ui, modes: &[(usize, &str)], active: usize) -> Option<usize> {
    let mut clicked_mode = None;
    egui::Frame::new()
        .fill(BG_INSET)
        .stroke(Stroke::new(1.0_f32, BORDER_CARD))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::same(3))
        .show(ui, |ui| {
            let total_w = ui.available_width();
            let gap = 3.0;
            let count = modes.len() as f32;
            let seg_w = ((total_w - gap * (count - 1.0)) / count).max(60.0);
            let seg_h = 28.0;

            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for &(blocks, label) in modes {
                    let is_active = active == blocks;
                    let (rect, resp) =
                        ui.allocate_exact_size(Vec2::new(seg_w, seg_h), Sense::click());
                    let p = ui.painter();

                    if is_active {
                        p.rect_filled(
                            rect,
                            CornerRadius::same(4),
                            Color32::from_rgb(56, 56, 56),
                        );
                        // Win11 bottom accent indicator pill
                        let bar_w = (rect.width() * 0.42).clamp(24.0, 44.0);
                        let bar = Rect::from_center_size(
                            Pos2::new(rect.center().x, rect.bottom() - 2.0),
                            Vec2::new(bar_w, 2.5),
                        );
                        p.rect_filled(bar, CornerRadius::same(2), ACCENT);
                    } else if resp.hovered() {
                        p.rect_filled(
                            rect,
                            CornerRadius::same(4),
                            Color32::from_rgb(44, 44, 44),
                        );
                    }

                    let text_col = if is_active {
                        TEXT_PRIMARY
                    } else if resp.hovered() {
                        Color32::from_rgb(220, 220, 220)
                    } else {
                        TEXT_SECONDARY
                    };
                    p.text(
                        Pos2::new(rect.center().x, rect.center().y - if is_active { 1.0 } else { 0.0 }),
                        egui::Align2::CENTER_CENTER,
                        label,
                        FontId::proportional(11.5),
                        text_col,
                    );

                    if resp.clicked() && !is_active {
                        clicked_mode = Some(blocks);
                    }
                }
            });
        });
    clicked_mode
}

fn fixed_label(ui: &mut egui::Ui, text: &str, width: f32, color: Color32) {
    ui.allocate_ui_with_layout(
        Vec2::new(width, 20.0),
        Layout::left_to_right(Align::Center),
        |ui| {
            ui.label(RichText::new(text).size(12.0).color(color));
        },
    );
}

fn draw_hairline(ui: &mut egui::Ui) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), Sense::hover());
    ui.painter().rect_filled(rect, CornerRadius::ZERO, BORDER_CARD);
}

fn card(ui: &mut egui::Ui, title: &str, add_contents: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new()
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0_f32, BORDER_CARD))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(egui::Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                RichText::new(title)
                    .size(12.0)
                    .strong()
                    .color(TEXT_SECONDARY),
            );
            ui.add_space(6.0);
            add_contents(ui);
        });
}

fn metric_tile(ui: &mut egui::Ui, label: &str, value: &str, color: Color32) {
    egui::Frame::new()
        .fill(BG_INSET)
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(48, 48, 48)))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::symmetric(6, 7))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.vertical_centered(|ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                ui.label(RichText::new(label).size(10.5).color(TEXT_MUTED));
                ui.label(RichText::new(value).size(13.5).strong().color(color));
            });
        });
}

fn draw_meter_row(
    ui: &mut egui::Ui,
    label: &str,
    db: f32,
    peak_hold_db: f32,
    gate_thresh_db: Option<f32>,
) {
    ui.allocate_ui_with_layout(
        Vec2::new(ui.available_width(), 20.0),
        Layout::left_to_right(Align::Center),
        |ui| {
            fixed_label(ui, label, LABEL_COL_W, TEXT_SECONDARY);
            ui.spacing_mut().item_spacing.x = 8.0;

            let readout_w = 42.0;
            let bar_w = (ui.available_width() - readout_w - 8.0).max(80.0);
            let (rect, _) = ui.allocate_exact_size(Vec2::new(bar_w, 8.0), Sense::hover());
            let p = ui.painter();

            p.rect_filled(rect, CornerRadius::same(4), BG_INSET);
            p.rect_stroke(
                rect,
                CornerRadius::same(4),
                Stroke::new(1.0_f32, Color32::from_rgb(52, 52, 52)),
                StrokeKind::Inside,
            );

            let frac = ((db - DB_MIN) / (DB_MAX - DB_MIN)).clamp(0.0, 1.0);
            if frac > 0.001 {
                let fill_w = rect.width() * frac;
                let fill_color = if db > -3.0 {
                    COL_ERR
                } else if db > -12.0 {
                    COL_WARN
                } else {
                    COL_OK
                };
                let fill_rect = Rect::from_min_size(rect.min, Vec2::new(fill_w, rect.height()));
                p.rect_filled(fill_rect, CornerRadius::same(4), fill_color);
            }

            // Peak hold marker
            let peak_frac = ((peak_hold_db - DB_MIN) / (DB_MAX - DB_MIN)).clamp(0.0, 1.0);
            if peak_frac > 0.01 {
                let x = rect.left() + rect.width() * peak_frac;
                p.line_segment(
                    [Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())],
                    Stroke::new(2.0_f32, TEXT_PRIMARY),
                );
            }

            // Optional gate threshold marker
            if let Some(gt) = gate_thresh_db {
                let gf = ((gt - DB_MIN) / (DB_MAX - DB_MIN)).clamp(0.0, 1.0);
                let x = rect.left() + rect.width() * gf;
                p.line_segment(
                    [
                        Pos2::new(x, rect.top() - 3.0),
                        Pos2::new(x, rect.bottom() + 3.0),
                    ],
                    Stroke::new(1.5_f32, ACCENT),
                );
            }

            ui.allocate_ui_with_layout(
                Vec2::new(readout_w, 20.0),
                Layout::right_to_left(Align::Center),
                |ui| {
                    let txt = if db <= DB_MIN + 0.5 {
                        "-∞".to_string()
                    } else {
                        format!("{db:.0}dB")
                    };
                    ui.label(
                        RichText::new(txt)
                            .size(11.5)
                            .monospace()
                            .color(TEXT_SECONDARY),
                    );
                },
            );
        },
    );
}

fn draw_latency_graph(ui: &mut egui::Ui, history: &VecDeque<LatencyPoint>, budget_ms: f32) {
    let desired = Vec2::new(ui.available_width(), 72.0);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let p = ui.painter();

    p.rect_filled(rect, CornerRadius::same(6), BG_INSET);
    p.rect_stroke(
        rect,
        CornerRadius::same(6),
        Stroke::new(1.0_f32, Color32::from_rgb(50, 50, 50)),
        StrokeKind::Inside,
    );

    let max_ms = (budget_ms * 1.25).max(100.0);
    let inner = rect.shrink2(Vec2::new(8.0, 8.0));

    // Budget dashed reference line
    let by = inner.bottom() - (budget_ms / max_ms).clamp(0.0, 1.0) * inner.height();
    let dash_color = Color32::from_rgba_unmultiplied(240, 100, 108, 175);
    let mut x = inner.left();
    while x < inner.right() {
        let x2 = (x + 6.0).min(inner.right());
        p.line_segment(
            [Pos2::new(x, by), Pos2::new(x2, by)],
            Stroke::new(1.0_f32, dash_color),
        );
        x += 10.0;
    }
    p.text(
        Pos2::new(inner.left() + 2.0, by - 2.0),
        egui::Align2::LEFT_BOTTOM,
        format!("{budget_ms:.0}ms"),
        FontId::proportional(9.5),
        dash_color,
    );

    if history.is_empty() {
        p.text(
            inner.center(),
            egui::Align2::CENTER_CENTER,
            "データ待機中...",
            FontId::proportional(11.5),
            TEXT_MUTED,
        );
        return;
    }

    let n = history.len();
    let step_x = if n > 1 {
        inner.width() / (n - 1).max(1) as f32
    } else {
        0.0
    };

    let c1 = ACCENT;
    let c2 = COL_WARN;
    let c_rst_silence = Color32::from_rgba_unmultiplied(108, 203, 95, 170);
    let c_rst_forced = Color32::from_rgba_unmultiplied(245, 155, 66, 220);
    let mut prev: Option<Pos2> = None;

    for (i, pt) in history.iter().enumerate() {
        let px = inner.left() + i as f32 * step_x;
        let py = inner.bottom() - (pt.ms / max_ms).clamp(0.0, 1.0) * inner.height();
        let pos = Pos2::new(px, py);

        // Draw vertical reset markers behind the curve
        if pt.reset_kind == 1 {
            let mut ry = inner.top();
            while ry < inner.bottom() {
                let ry2 = (ry + 4.0).min(inner.bottom());
                p.line_segment(
                    [Pos2::new(px, ry), Pos2::new(px, ry2)],
                    Stroke::new(1.2_f32, c_rst_silence),
                );
                ry += 7.0;
            }
        } else if pt.reset_kind == 2 {
            p.line_segment(
                [Pos2::new(px, inner.top()), Pos2::new(px, inner.bottom())],
                Stroke::new(1.8_f32, c_rst_forced),
            );
        }

        let col = if pt.is_two_lane { c2 } else { c1 };
        if let Some(prev_pos) = prev {
            p.line_segment([prev_pos, pos], Stroke::new(1.6_f32, col));
        }
        if i + 1 == n || pt.is_two_lane || pt.reset_kind != 0 {
            let dot_col = match pt.reset_kind {
                1 => COL_OK,
                2 => COL_FORCED,
                _ => col,
            };
            p.circle_filled(
                pos,
                if i + 1 == n || pt.reset_kind == 2 {
                    3.0
                } else {
                    2.0
                },
                dot_col,
            );
        }
        prev = Some(pos);
    }
}

fn draw_ahead_graph(ui: &mut egui::Ui, history: &VecDeque<LatencyPoint>, budget_ms: f32) {
    let desired = Vec2::new(ui.available_width(), 56.0);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let p = ui.painter();

    p.rect_filled(rect, CornerRadius::same(6), BG_INSET);
    p.rect_stroke(
        rect,
        CornerRadius::same(6),
        Stroke::new(1.0_f32, Color32::from_rgb(50, 50, 50)),
        StrokeKind::Inside,
    );

    let max_ahead = (budget_ms * 2.5).max(200.0);
    let inner = rect.shrink2(Vec2::new(8.0, 6.0));
    let warn_hi = budget_ms; // 80ms for f8
    let danger_hi = (budget_ms * 0.5).max(10.0); // 40ms for f8

    // Shaded bands: 80~40ms = yellow, 0~40ms = red (no dashed lines or text)
    let y_warn = inner.bottom() - (warn_hi / max_ahead).clamp(0.0, 1.0) * inner.height();
    let y_danger = inner.bottom() - (danger_hi / max_ahead).clamp(0.0, 1.0) * inner.height();

    let yellow_rect =
        Rect::from_min_max(Pos2::new(inner.left(), y_warn), Pos2::new(inner.right(), y_danger));
    p.rect_filled(
        yellow_rect,
        CornerRadius::ZERO,
        Color32::from_rgba_unmultiplied(250, 204, 21, 19),
    );

    let red_rect = Rect::from_min_max(Pos2::new(inner.left(), y_danger), inner.max);
    p.rect_filled(
        red_rect,
        CornerRadius::ZERO,
        Color32::from_rgba_unmultiplied(239, 68, 68, 24),
    );

    if history.is_empty() {
        return;
    }

    let n = history.len();
    let step_x = if n > 1 {
        inner.width() / (n - 1).max(1) as f32
    } else {
        0.0
    };

    let mut prev: Option<Pos2> = None;

    for (i, pt) in history.iter().enumerate() {
        let px = inner.left() + i as f32 * step_x;
        let py = inner.bottom() - (pt.ahead_ms / max_ahead).clamp(0.0, 1.0) * inner.height();
        let pos = Pos2::new(px, py);
        let col = if pt.in_fallback {
            COL_ERR
        } else if pt.ahead_ms < warn_hi {
            COL_WARN
        } else {
            COL_OK
        };
        if let Some(prev_pos) = prev {
            p.line_segment([prev_pos, pos], Stroke::new(1.6_f32, col));
        }
        if i + 1 == n || pt.in_fallback {
            p.circle_filled(pos, if i + 1 == n { 2.8 } else { 2.2 }, col);
        }
        prev = Some(pos);
    }
}

#[inline]
fn amp_to_db(amp: f32) -> f32 {
    if amp <= 1e-6 {
        DB_MIN
    } else {
        (20.0 * amp.log10()).clamp(DB_MIN, DB_MAX)
    }
}

fn truncate(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let head: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{head}…")
    }
}

fn install_japanese_font(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();

    // Primary Latin UI font: Windows 11 Segoe UI (crisp numbers/units/English)
    if let Ok(bytes) = std::fs::read(r"C:\Windows\Fonts\segoeui.ttf") {
        fonts.font_data.insert(
            "win_ui".to_owned(),
            Arc::new(egui::FontData::from_owned(bytes)),
        );
        fonts
            .families
            .entry(egui::FontFamily::Proportional)
            .or_default()
            .insert(0, "win_ui".to_owned());
    }

    // Japanese UI fallback: Yu Gothic UI (face index 1 inside YuGothM.ttc / YuGothR.ttc)
    let jp_candidates = [
        (r"C:\Windows\Fonts\YuGothM.ttc", 1u32),
        (r"C:\Windows\Fonts\YuGothR.ttc", 1u32),
        (r"C:\Windows\Fonts\meiryo.ttc", 1u32),
        (r"C:\Windows\Fonts\msgothic.ttc", 0u32),
    ];
    for (path, index) in jp_candidates {
        if let Ok(bytes) = std::fs::read(path) {
            let mut data = egui::FontData::from_owned(bytes);
            data.index = index;
            data.tweak.y_offset_factor = -0.02;
            fonts.font_data.insert("jp_ui".to_owned(), Arc::new(data));
            let prop = fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default();
            let pos = if prop.first().map(|s| s.as_str()) == Some("win_ui") {
                1
            } else {
                0
            };
            prop.insert(pos, "jp_ui".to_owned());
            fonts
                .families
                .entry(egui::FontFamily::Monospace)
                .or_default()
                .push("jp_ui".to_owned());
            break;
        }
    }
    ctx.set_fonts(fonts);
}

fn apply_win11_dark_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = BG_BASE;
    visuals.window_fill = BG_CARD;
    visuals.extreme_bg_color = BG_INSET;
    visuals.faint_bg_color = BG_CARD;
    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.selection.bg_fill = ACCENT;
    visuals.selection.stroke = Stroke::new(1.0_f32, ACCENT);
    visuals.slider_trailing_fill = true;

    visuals.popup_shadow = egui::Shadow {
        offset: [0, 4],
        blur: 14,
        spread: 0,
        color: Color32::from_rgba_unmultiplied(0, 0, 0, 120),
    };
    visuals.window_stroke = Stroke::new(1.0_f32, BORDER_CTRL);
    visuals.window_corner_radius = CornerRadius::same(8);

    // Noninteractive (labels, separators)
    visuals.widgets.noninteractive.bg_fill = BG_BASE;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER_CARD);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_SECONDARY);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(5);

    // Inactive controls (buttons, combobox, checkbox box, slider track)
    visuals.widgets.inactive.bg_fill = BG_CTRL;
    visuals.widgets.inactive.weak_bg_fill = BG_CTRL;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER_CTRL);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(5);

    // Hovered controls
    visuals.widgets.hovered.bg_fill = BG_CTRL_HOVER;
    visuals.widgets.hovered.weak_bg_fill = BG_CTRL_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, Color32::from_rgb(96, 96, 96));
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(5);
    visuals.widgets.hovered.expansion = 0.0;

    // Active / pressed controls
    visuals.widgets.active.bg_fill = BG_CTRL_ACTIVE;
    visuals.widgets.active.weak_bg_fill = BG_CTRL_ACTIVE;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, ACCENT);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0_f32, ACCENT);
    visuals.widgets.active.corner_radius = CornerRadius::same(5);
    visuals.widgets.active.expansion = 0.0;

    // Open dropdown
    visuals.widgets.open.bg_fill = BG_CTRL_HOVER;
    visuals.widgets.open.weak_bg_fill = BG_CTRL_HOVER;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0_f32, ACCENT);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.open.corner_radius = CornerRadius::same(5);

    ctx.set_visuals(visuals);

    let mut style = (*ctx.style()).clone();
    style.spacing.button_padding = Vec2::new(8.0, 4.0);
    style.spacing.item_spacing = Vec2::new(8.0, 6.0);
    style.spacing.interact_size = Vec2::new(36.0, 22.0);
    style.spacing.icon_width = 16.0;
    style.spacing.icon_spacing = 6.0;
    style.spacing.combo_height = 260.0;
    ctx.set_style(style);
}

#[cfg(windows)]
fn apply_dwm_dark_titlebar() {
    use windows::core::w;
    use windows::Win32::Foundation::HWND;
    use windows::Win32::UI::WindowsAndMessaging::FindWindowW;

    #[link(name = "dwmapi")]
    extern "system" {
        fn DwmSetWindowAttribute(
            hwnd: HWND,
            dw_attribute: u32,
            pv_attribute: *const std::ffi::c_void,
            cb_attribute: u32,
        ) -> i32;
    }

    const DWMWA_USE_IMMUTABLE_DARK_MODE: u32 = 20;
    const DWMWA_CAPTION_COLOR: u32 = 35;

    unsafe {
        if let Ok(hwnd) = FindWindowW(None, w!("Voice Isolator")) {
            if !hwnd.0.is_null() {
                let dark: i32 = 1;
                let _ = DwmSetWindowAttribute(
                    hwnd,
                    DWMWA_USE_IMMUTABLE_DARK_MODE,
                    &dark as *const i32 as *const std::ffi::c_void,
                    std::mem::size_of::<i32>() as u32,
                );
                // COLORREF is 0x00BBGGRR -> #202020
                let caption_color: u32 = 0x0020_2020;
                let _ = DwmSetWindowAttribute(
                    hwnd,
                    DWMWA_CAPTION_COLOR,
                    &caption_color as *const u32 as *const std::ffi::c_void,
                    std::mem::size_of::<u32>() as u32,
                );
            }
        }
    }
}

#[cfg(not(windows))]
fn apply_dwm_dark_titlebar() {}

#[cfg(windows)]
fn is_main_window_visible() -> bool {
    use windows::core::w;
    use windows::Win32::UI::WindowsAndMessaging::{FindWindowW, IsIconic, IsWindowVisible};
    unsafe {
        if let Ok(hwnd) = FindWindowW(None, w!("Voice Isolator")) {
            if !hwnd.0.is_null() {
                return IsWindowVisible(hwnd).as_bool() && !IsIconic(hwnd).as_bool();
            }
        }
    }
    true
}

#[cfg(not(windows))]
fn is_main_window_visible() -> bool {
    true
}
