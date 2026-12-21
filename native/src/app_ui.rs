//! Modern dark-themed `eframe` / `egui` control panel for Voice Isolator.
//!
//! Features:
//! - Crisp Japanese font loaded from Windows system fonts (Meiryo / Yu Gothic / MS Gothic)
//! - Big ON / Bypass toggle & color-coded status badge (Loading / Wet / Fallback / Bypass / Error)
//! - Real-time lock-free input/output dB meters with peak hold and gate threshold marker
//! - Input gain slider (-18..=+18 dB) and simple noise gate with threshold & open indicator
//! - WASAPI input/output device dropdowns with refresh button (saved to config.json)
//! - Live inference telemetry cards + custom Painter latency trend graph (1L vs 2L vs budget)
//! - Close-to-tray behavior (X button hides window; tray icon restores it)

use crate::audio_wasapi::{list_devices, AudioDeviceInfo};
use crate::config::{is_autostart_enabled, set_autostart_enabled};
use crate::tray_ui::{
    color_for_kind, request_exit, restart_monitor, restart_stream, set_buffer_blocks, set_enabled,
    LatencyPoint, TrayShared, TrayStatusKind,
};
use eframe::egui::{self, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Stroke, Vec2};
use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const DB_MIN: f32 = -60.0;
const DB_MAX: f32 = 0.0;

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
    gate_enabled: bool,
    gate_threshold_db: f32,
    monitor_vol: f32,
    autostart: bool,
    config_dirty: bool,
    last_config_save: Instant,
}

impl VoiceIsolatorApp {
    pub fn new(cc: &eframe::CreationContext<'_>, shared: Arc<Mutex<TrayShared>>) -> Self {
        install_japanese_font(&cc.egui_ctx);
        apply_dark_theme(&cc.egui_ctx);

        let (gain_db, gate_enabled, gate_threshold_db, monitor_vol) = {
            let mut st = shared.lock().unwrap();
            st.egui_ctx = Some(cc.egui_ctx.clone());
            (
                st.cfg.input_gain_db,
                st.cfg.gate_enabled,
                st.cfg.gate_threshold_db,
                st.cfg.monitor_volume,
            )
        };

        let inputs = list_devices(true).unwrap_or_default();
        let outputs = list_devices(false).unwrap_or_default();
        let autostart = is_autostart_enabled();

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
            gate_enabled,
            gate_threshold_db,
            monitor_vol,
            autostart,
            config_dirty: false,
            last_config_save: Instant::now(),
        }
    }

    fn refresh_devices(&mut self) {
        self.inputs = list_devices(true).unwrap_or_default();
        self.outputs = list_devices(false).unwrap_or_default();
    }

    fn update_meters(&mut self) {
        let dt = self.last_meter_tick.elapsed().as_secs_f32().clamp(0.001, 0.25);
        self.last_meter_tick = Instant::now();

        let (in_peak, out_peak) = {
            let st = self.shared.lock().unwrap();
            st.params.take_peaks()
        };

        let in_db = amp_to_db(in_peak);
        let out_db = amp_to_db(out_peak);

        let decay = 32.0 * dt; // dB/s smooth falloff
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
    }

    fn flush_config_if_dirty(&mut self) {
        if self.config_dirty && self.last_config_save.elapsed() >= Duration::from_millis(400) {
            let mut st = self.shared.lock().unwrap();
            st.cfg.input_gain_db = self.gain_db;
            st.cfg.gate_enabled = self.gate_enabled;
            st.cfg.gate_threshold_db = self.gate_threshold_db;
            st.cfg.monitor_volume = self.monitor_vol;
            let _ = st.cfg.save();
            self.config_dirty = false;
            self.last_config_save = Instant::now();
        }
    }
}

impl eframe::App for VoiceIsolatorApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Handle close-to-tray vs explicit exit
        if ctx.input(|i| i.viewport().close_requested()) {
            let exiting = self.shared.lock().unwrap().exit_req.load(Ordering::Acquire);
            if !exiting {
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                ctx.send_viewport_cmd(egui::ViewportCommand::Visible(false));
            }
        }

        // Handle tray icon left-click restore request
        let show_req = self
            .shared
            .lock()
            .unwrap()
            .show_window_req
            .swap(false, Ordering::AcqRel);
        if show_req {
            ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
            ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(false));
            ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
        }

        self.update_meters();
        self.flush_config_if_dirty();

        // Snapshot shared state quickly so audio/worker threads never wait on UI rendering
        let (enabled, cur_in, cur_out, cur_mon, mon_enabled, buf_blocks, gate_open, status) = {
            let st = self.shared.lock().unwrap();
            (
                st.cfg.enabled,
                st.cfg.input_device_name.clone(),
                st.cfg.output_device_name.clone(),
                st.cfg.monitor_device_name.clone(),
                st.cfg.monitor_enabled,
                st.cfg.buffer_blocks.clamp(1, 3),
                st.params.gate_open(),
                st.status.clone(),
            )
        };

        let (sr, sg, sb) = color_for_kind(status.kind);
        let status_color = Color32::from_rgb(sr, sg, sb);
        let status_label = match status.kind {
            TrayStatusKind::Loading => "モデル読込中...",
            TrayStatusKind::Wet => "稼働中 (AIノイズ除去)",
            TrayStatusKind::Fallback => "フォールバック (生マイク)",
            TrayStatusKind::Bypass => "バイパス (OFF)",
            TrayStatusKind::Error => "エラー",
        };

        egui::TopBottomPanel::bottom("footer")
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(13, 17, 26))
                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(30, 41, 59)))
                    .inner_margin(egui::Margin::symmetric(14, 8)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if ui
                        .checkbox(
                            &mut self.autostart,
                            RichText::new("Windows 起動時に自動起動（トレイ格納）").size(11.0),
                        )
                        .changed()
                    {
                        if let Err(e) = set_autostart_enabled(self.autostart) {
                            self.autostart = !self.autostart;
                            let mut st = self.shared.lock().unwrap();
                            st.status.last_error = Some(format!("自動起動設定エラー: {e}"));
                        }
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("完全終了")
                                        .size(11.5)
                                        .color(Color32::from_rgb(248, 113, 113)),
                                )
                                .fill(Color32::from_rgb(30, 41, 59)),
                            )
                            .clicked()
                        {
                            request_exit(&self.shared);
                        }
                    });
                });
            });

        egui::CentralPanel::default()
            .frame(egui::Frame::central_panel(&ctx.style()).inner_margin(14.0))
            .show(ctx, |ui| {
                // Header: Title + Status pill + Big ON/Bypass toggle
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.label(
                            RichText::new("Voice Isolator")
                                .size(20.0)
                                .strong()
                                .color(Color32::from_rgb(241, 245, 249)),
                        );
                        ui.horizontal(|ui| {
                            let (dot_rect, _) =
                                ui.allocate_exact_size(Vec2::splat(10.0), egui::Sense::hover());
                            ui.painter().circle_filled(dot_rect.center(), 4.5, status_color);
                            ui.label(
                                RichText::new(status_label)
                                    .size(12.5)
                                    .color(status_color)
                                    .strong(),
                            );
                        });
                    });

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let btn_text = if enabled { "ON" } else { "OFF" };
                        let btn_fill = if enabled {
                            Color32::from_rgb(34, 197, 94)
                        } else {
                            Color32::from_rgb(71, 85, 105)
                        };
                        let btn = egui::Button::new(
                            RichText::new(btn_text)
                                .size(15.0)
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(btn_fill)
                        .min_size(Vec2::new(78.0, 36.0))
                        .corner_radius(CornerRadius::same(18));
                        if ui.add(btn).clicked() {
                            set_enabled(&self.shared, !enabled);
                        }
                    });
                });

                if let Some(err) = &status.last_error {
                    ui.add_space(6.0);
                    egui::Frame::new()
                        .fill(Color32::from_rgb(69, 26, 26))
                        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(239, 68, 68)))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(8.0)
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(err)
                                    .size(11.5)
                                    .color(Color32::from_rgb(254, 202, 202)),
                            );
                        });
                }

                ui.add_space(10.0);

                // Card 1: Real-time dB level meters
                card(ui, "レベルメーター", |ui| {
                    let gate_mark = if self.gate_enabled {
                        Some(self.gate_threshold_db)
                    } else {
                        None
                    };
                    draw_meter_row(ui, "入力", self.in_db_smooth, self.in_peak_hold, gate_mark);
                    ui.add_space(6.0);
                    draw_meter_row(ui, "出力", self.out_db_smooth, self.out_peak_hold, None);
                });

                ui.add_space(8.0);

                // Card 2: Input Gain & Simple Noise Gate
                card(ui, "入力調整", |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("入力ゲイン").size(12.5));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("0 dB").clicked() {
                                self.gain_db = 0.0;
                                self.shared.lock().unwrap().params.set_input_gain_db(0.0);
                                self.config_dirty = true;
                            }
                            ui.label(
                                RichText::new(format!("{:+.1} dB", self.gain_db))
                                    .size(12.5)
                                    .monospace()
                                    .color(Color32::from_rgb(148, 163, 184)),
                            );
                        });
                    });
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
                    ui.horizontal(|ui| {
                        if ui
                            .checkbox(&mut self.gate_enabled, "簡易ノイズゲート")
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
                            let (dot_rect, _) =
                                ui.allocate_exact_size(Vec2::splat(10.0), egui::Sense::hover());
                            let c = if gate_open {
                                Color32::from_rgb(34, 197, 94)
                            } else {
                                Color32::from_rgb(100, 116, 139)
                            };
                            ui.painter().circle_filled(dot_rect.center(), 4.0, c);
                            ui.label(
                                RichText::new(if gate_open { "開" } else { "閉" })
                                    .size(11.5)
                                    .color(c),
                            );
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(
                                RichText::new(format!("{:.0} dB", self.gate_threshold_db))
                                    .size(12.5)
                                    .monospace()
                                    .color(Color32::from_rgb(148, 163, 184)),
                            );
                        });
                    });
                    ui.add_enabled_ui(self.gate_enabled, |ui| {
                        if ui
                            .add(
                                egui::Slider::new(&mut self.gate_threshold_db, -60.0..=-12.0)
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

                ui.add_space(8.0);

                // Card 3: Audio Devices
                card(ui, "オーディオデバイス", |ui| {
                    let selected_in_label = cur_in
                        .clone()
                        .unwrap_or_else(|| "既定のマイク".to_string());
                    let selected_out_label = cur_out
                        .clone()
                        .unwrap_or_else(|| "既定の出力".to_string());

                    ui.horizontal(|ui| {
                        ui.label(RichText::new("入力").size(12.5));
                        ui.add_space(6.0);
                        let mut changed_in: Option<String> = None;
                        egui::ComboBox::from_id_salt("input_dev_combo")
                            .width(ui.available_width() - 34.0)
                            .selected_text(truncate(&selected_in_label, 38))
                            .show_ui(ui, |ui| {
                                for d in &self.inputs {
                                    let is_sel = cur_in.as_deref() == Some(d.name.as_str());
                                    if ui.selectable_label(is_sel, &d.name).clicked() && !is_sel {
                                        changed_in = Some(d.name.clone());
                                    }
                                }
                            });
                        if ui.button("↻").on_hover_text("デバイス一覧を更新").clicked() {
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
                    });

                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("出力").size(12.5));
                        ui.add_space(6.0);
                        let mut changed_out: Option<String> = None;
                        egui::ComboBox::from_id_salt("output_dev_combo")
                            .width(ui.available_width())
                            .selected_text(truncate(&selected_out_label, 42))
                            .show_ui(ui, |ui| {
                                for d in &self.outputs {
                                    let is_sel = cur_out.as_deref() == Some(d.name.as_str());
                                    if ui.selectable_label(is_sel, &d.name).clicked() && !is_sel {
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
                    });

                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(4.0);

                    let mut mon_en = mon_enabled;
                    ui.horizontal(|ui| {
                        if ui
                            .checkbox(&mut mon_en, "モニター出力（ループバック確認）")
                            .changed()
                        {
                            {
                                let mut st = self.shared.lock().unwrap();
                                st.cfg.monitor_enabled = mon_en;
                                let _ = st.cfg.save();
                            }
                            restart_monitor(&self.shared);
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(
                                RichText::new(format!("{:.0}%", self.monitor_vol * 100.0))
                                    .size(11.5)
                                    .monospace()
                                    .color(Color32::from_rgb(148, 163, 184)),
                            );
                        });
                    });

                    ui.add_enabled_ui(mon_en, |ui| {
                        let selected_mon_label = cur_mon
                            .clone()
                            .unwrap_or_else(|| "既定の再生デバイス".to_string());
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("出力").size(12.0));
                            ui.add_space(4.0);
                            let mut changed_mon: Option<String> = None;
                            egui::ComboBox::from_id_salt("monitor_dev_combo")
                                .width((ui.available_width() - 110.0).max(140.0))
                                .selected_text(truncate(&selected_mon_label, 24))
                                .show_ui(ui, |ui| {
                                    for d in &self.outputs {
                                        let is_sel = cur_mon.as_deref() == Some(d.name.as_str());
                                        if ui.selectable_label(is_sel, &d.name).clicked() && !is_sel
                                        {
                                            changed_mon = Some(d.name.clone());
                                        }
                                    }
                                });
                            if ui
                                .add(
                                    egui::Slider::new(&mut self.monitor_vol, 0.0..=1.5)
                                        .show_value(false),
                                )
                                .changed()
                            {
                                self.shared
                                    .lock()
                                    .unwrap()
                                    .params
                                    .set_monitor_volume(self.monitor_vol);
                                self.config_dirty = true;
                            }
                            if let Some(new_name) = changed_mon {
                                {
                                    let mut st = self.shared.lock().unwrap();
                                    st.cfg.monitor_device_name = Some(new_name);
                                    let _ = st.cfg.save();
                                }
                                restart_monitor(&self.shared);
                            }
                        });
                    });
                });

                ui.add_space(8.0);

                // Card 4: Telemetry & Latency Graph
                card(ui, "推論ステータス・遅延モード", |ui| {
                    ui.horizontal(|ui| {
                        let modes = [
                            (1usize, "超低遅延 (143ms)"),
                            (2usize, "低遅延 (223ms)"),
                            (3usize, "安全 (303ms)"),
                        ];
                        for (blocks, label) in modes {
                            let active = buf_blocks == blocks;
                            let btn = egui::Button::new(
                                RichText::new(label).size(11.5).color(if active {
                                    Color32::from_rgb(13, 17, 26)
                                } else {
                                    Color32::from_rgb(203, 213, 225)
                                }),
                            )
                            .fill(if active {
                                Color32::from_rgb(56, 189, 248)
                            } else {
                                Color32::from_rgb(30, 41, 59)
                            })
                            .corner_radius(CornerRadius::same(6));
                            if ui.add(btn).clicked() && !active {
                                set_buffer_blocks(&self.shared, blocks);
                            }
                        }
                    });
                    ui.add_space(6.0);
                    let s1 = status
                        .avg_1l_ms
                        .map(|v| format!("{v:.1}ms"))
                        .unwrap_or_else(|| "-".to_string());
                    let s2 = status
                        .avg_2l_ms
                        .map(|v| format!("{v:.1}ms"))
                        .unwrap_or_else(|| "-".to_string());
                    let ahead_s = format!("{:.0}ms", status.ahead_ms);
                    let fb_s = format!("{:.1}%", status.fallback_pct);
                    let fb_color = if status.fallback_pct >= 5.0 {
                        Color32::from_rgb(234, 179, 8)
                    } else {
                        Color32::from_rgb(34, 197, 94)
                    };

                    ui.columns(4, |cols| {
                        metric_tile(&mut cols[0], "1レーン", &s1, Color32::from_rgb(56, 189, 248));
                        metric_tile(&mut cols[1], "2レーン", &s2, Color32::from_rgb(251, 191, 36));
                        metric_tile(
                            &mut cols[2],
                            "バッファ余裕",
                            &ahead_s,
                            Color32::from_rgb(226, 232, 240),
                        );
                        metric_tile(&mut cols[3], "フォールバック", &fb_s, fb_color);
                    });

                    ui.add_space(8.0);
                    draw_latency_graph(ui, &status.latency_history, status.budget_ms as f32);

                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "上限 {:.0}ms  |  遅延破棄 {}  |  入力破棄 {}  |  mix {:.2}",
                                status.budget_ms,
                                status.dropped_late,
                                status.dropped_in,
                                status.wet_mix
                            ))
                            .size(11.0)
                            .color(Color32::from_rgb(148, 163, 184)),
                        );
                    });
                });
            });

        // Smooth ~30 FPS refresh for responsive level meters & graph without wasting CPU/GPU
        ctx.request_repaint_after(Duration::from_millis(33));
    }
}

fn card(ui: &mut egui::Ui, title: &str, add_contents: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new()
        .fill(Color32::from_rgb(23, 29, 41))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(38, 49, 68)))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(10.0)
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                RichText::new(title)
                    .size(12.0)
                    .strong()
                    .color(Color32::from_rgb(148, 163, 184)),
            );
            ui.add_space(4.0);
            add_contents(ui);
        });
}

fn metric_tile(ui: &mut egui::Ui, label: &str, value: &str, color: Color32) {
    egui::Frame::new()
        .fill(Color32::from_rgb(15, 20, 30))
        .corner_radius(CornerRadius::same(7))
        .inner_margin(egui::Margin::symmetric(6, 6))
        .show(ui, |ui| {
            ui.vertical_centered(|ui| {
                ui.label(
                    RichText::new(label)
                        .size(10.5)
                        .color(Color32::from_rgb(148, 163, 184)),
                );
                ui.label(RichText::new(value).size(14.0).strong().color(color));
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
    ui.horizontal(|ui| {
        ui.allocate_ui(Vec2::new(34.0, 16.0), |ui| {
            ui.label(RichText::new(label).size(12.0));
        });

        let bar_w = (ui.available_width() - 58.0).max(80.0);
        let (rect, _) = ui.allocate_exact_size(Vec2::new(bar_w, 12.0), egui::Sense::hover());
        let p = ui.painter();

        p.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(15, 20, 30));

        let frac = ((db - DB_MIN) / (DB_MAX - DB_MIN)).clamp(0.0, 1.0);
        if frac > 0.001 {
            let fill_w = rect.width() * frac;
            let fill_color = if db > -3.0 {
                Color32::from_rgb(239, 68, 68) // red
            } else if db > -12.0 {
                Color32::from_rgb(234, 179, 8) // amber
            } else {
                Color32::from_rgb(34, 197, 94) // green
            };
            let fill_rect = Rect::from_min_size(rect.min, Vec2::new(fill_w, rect.height()));
            p.rect_filled(fill_rect, CornerRadius::same(4), fill_color);
        }

        // Peak hold marker
        let peak_frac = ((peak_hold_db - DB_MIN) / (DB_MAX - DB_MIN)).clamp(0.0, 1.0);
        if peak_frac > 0.01 {
            let x = rect.left() + rect.width() * peak_frac;
            p.line_segment(
                [Pos2::new(x, rect.top() + 1.0), Pos2::new(x, rect.bottom() - 1.0)],
                Stroke::new(2.0_f32, Color32::from_rgb(241, 245, 249)),
            );
        }

        // Optional gate threshold marker
        if let Some(gt) = gate_thresh_db {
            let gf = ((gt - DB_MIN) / (DB_MAX - DB_MIN)).clamp(0.0, 1.0);
            let x = rect.left() + rect.width() * gf;
            p.line_segment(
                [Pos2::new(x, rect.top() - 2.0), Pos2::new(x, rect.bottom() + 2.0)],
                Stroke::new(1.5_f32, Color32::from_rgb(56, 189, 248)),
            );
        }

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let txt = if db <= DB_MIN + 0.5 {
                "-∞".to_string()
            } else {
                format!("{db:.0}dB")
            };
            ui.label(
                RichText::new(txt)
                    .size(11.5)
                    .monospace()
                    .color(Color32::from_rgb(203, 213, 225)),
            );
        });
    });
}

fn draw_latency_graph(ui: &mut egui::Ui, history: &VecDeque<LatencyPoint>, budget_ms: f32) {
    let desired = Vec2::new(ui.available_width(), 82.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let p = ui.painter();

    p.rect_filled(rect, CornerRadius::same(6), Color32::from_rgb(15, 20, 30));
    p.rect_stroke(
        rect,
        CornerRadius::same(6),
        Stroke::new(1.0_f32, Color32::from_rgb(30, 41, 59)),
        egui::StrokeKind::Inside,
    );

    let max_ms = (budget_ms * 1.25).max(100.0);
    let inner = rect.shrink2(Vec2::new(8.0, 8.0));

    // Budget dashed reference line
    let by = inner.bottom() - (budget_ms / max_ms).clamp(0.0, 1.0) * inner.height();
    let dash_color = Color32::from_rgba_unmultiplied(248, 113, 113, 180);
    let mut x = inner.left();
    while x < inner.right() {
        let x2 = (x + 6.0).min(inner.right());
        p.line_segment([Pos2::new(x, by), Pos2::new(x2, by)], Stroke::new(1.0_f32, dash_color));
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
            Color32::from_rgb(100, 116, 139),
        );
        return;
    }

    let n = history.len();
    let step_x = if n > 1 {
        inner.width() / (n - 1).max(1) as f32
    } else {
        0.0
    };

    let c1 = Color32::from_rgb(56, 189, 248); // cyan (1L)
    let c2 = Color32::from_rgb(251, 191, 36); // amber (2L)
    let mut prev: Option<Pos2> = None;

    for (i, pt) in history.iter().enumerate() {
        let px = inner.left() + i as f32 * step_x;
        let py = inner.bottom() - (pt.ms / max_ms).clamp(0.0, 1.0) * inner.height();
        let pos = Pos2::new(px, py);
        let col = if pt.is_two_lane { c2 } else { c1 };
        if let Some(prev_pos) = prev {
            p.line_segment([prev_pos, pos], Stroke::new(1.6_f32, col));
        }
        if i + 1 == n || pt.is_two_lane {
            p.circle_filled(pos, if i + 1 == n { 2.8 } else { 1.8 }, col);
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
    let candidates = [
        r"C:\Windows\Fonts\YuGothM.ttc",
        r"C:\Windows\Fonts\meiryo.ttc",
        r"C:\Windows\Fonts\msgothic.ttc",
    ];
    let mut fonts = egui::FontDefinitions::default();
    for path in candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts.font_data.insert(
                "jp_sys".to_owned(),
                Arc::new(egui::FontData::from_owned(bytes)),
            );
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .insert(0, "jp_sys".to_owned());
            fonts
                .families
                .entry(egui::FontFamily::Monospace)
                .or_default()
                .push("jp_sys".to_owned());
            break;
        }
    }
    ctx.set_fonts(fonts);
}

fn apply_dark_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = Color32::from_rgb(13, 17, 26);
    visuals.window_fill = Color32::from_rgb(13, 17, 26);
    visuals.override_text_color = Some(Color32::from_rgb(226, 232, 240));
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(30, 41, 59);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(45, 59, 82);
    visuals.widgets.active.bg_fill = Color32::from_rgb(56, 189, 248);
    ctx.set_visuals(visuals);
}
