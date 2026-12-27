//! Lightweight Win32 system tray UI (Shell_NotifyIconW) for Voice Isolator.
//!
//! Features:
//! - Custom waveform app icon with status dot (Green=Wet, Yellow=Fallback, Gray=Bypass, Blue=Loading, Red=Error)
//! - Live tooltip showing 1L/2L latency and fallback %
//! - Left-click / double-click restores the main egui window
//! - Right-click menu: Status, Open Window, ON/Bypass toggle, Input/Output device switchers, Exit

use crate::audio_wasapi::{
    list_devices, AudioDeviceInfo, MonitorSink, MonitorStream, WasapiDuplexStream,
};
use crate::config::{AppConfig, AudioParams};
use crate::fallback_bridge::{DryFallbackBridge, HOP, N_FFT};
use crate::updater::UpdateState;
use anyhow::Result;
use eframe::egui;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use windows::core::{w, PCWSTR};
use windows::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, POINT, WPARAM};
use windows::Win32::Graphics::Gdi::{
    CreateBitmap, CreateDIBSection, DeleteObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB,
    DIB_RGB_COLORS, HBITMAP,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Shell::{
    Shell_NotifyIconW, NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NIM_MODIFY,
    NOTIFYICONDATAW,
};
use windows::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, CreateIconIndirect, CreatePopupMenu, CreateWindowExW, DefWindowProcW,
    DestroyIcon, DestroyMenu, DestroyWindow, DispatchMessageW, GetCursorPos, GetMessageW,
    PostQuitMessage, RegisterClassW, SetForegroundWindow, SetTimer, TrackPopupMenu,
    TranslateMessage, HICON, ICONINFO, MF_CHECKED, MF_GRAYED, MF_POPUP, MF_SEPARATOR,
    MF_STRING, MF_UNCHECKED, MSG, TPM_BOTTOMALIGN, TPM_LEFTALIGN, WM_APP, WM_COMMAND,
    WM_DESTROY, WM_LBUTTONDBLCLK, WM_LBUTTONUP, WM_RBUTTONUP, WM_TIMER, WNDCLASSW,
};

const WM_TRAYICON: u32 = WM_APP + 1;
const TIMER_UPDATE_ID: usize = 1;
const TRAY_UID: u32 = 1;

const ID_OPEN_WINDOW: usize = 1000;
const ID_TOGGLE_ENABLE: usize = 1001;
const ID_EXIT: usize = 1002;
const ID_OPEN_LOGS: usize = 1003;
const ID_INPUT_BASE: usize = 2000;
const ID_OUTPUT_BASE: usize = 3000;

pub const MAX_LATENCY_HISTORY: usize = 120;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayStatusKind {
    Loading,
    Wet,
    Fallback,
    Bypass,
    Error,
}

#[derive(Debug, Clone, Copy)]
pub struct LatencyPoint {
    pub ms: f32,
    pub is_two_lane: bool,
    /// 0 = none, 1 = silence reset, 2 = forced 8s reset
    pub reset_kind: u8,
    pub ahead_ms: f32,
    pub in_fallback: bool,
}

#[derive(Debug, Clone)]
pub struct UiStatus {
    pub kind: TrayStatusKind,
    pub summary: String,
    pub tooltip: String,
    pub budget_ms: f64,
    pub avg_1l_ms: Option<f64>,
    pub avg_2l_ms: Option<f64>,
    pub ahead_ms: f64,
    pub fallback_pct: f64,
    pub wet_mix: f32,
    pub dropped_late: u64,
    pub dropped_in: u64,
    pub kv_age_sec: f32,
    pub silence_resets: u64,
    pub forced_resets: u64,
    pub gpu_sleeping: bool,
    pub last_error: Option<String>,
    pub latency_history: VecDeque<LatencyPoint>,
}

impl Default for UiStatus {
    fn default() -> Self {
        Self {
            kind: TrayStatusKind::Loading,
            summary: "モデル読込中...".to_string(),
            tooltip: "Voice Isolator: モデル読込中...".to_string(),
            budget_ms: 80.0,
            avg_1l_ms: None,
            avg_2l_ms: None,
            ahead_ms: 0.0,
            fallback_pct: 0.0,
            wet_mix: 0.0,
            dropped_late: 0,
            dropped_in: 0,
            kv_age_sec: 0.0,
            silence_resets: 0,
            forced_resets: 0,
            gpu_sleeping: false,
            last_error: None,
            latency_history: VecDeque::with_capacity(MAX_LATENCY_HISTORY),
        }
    }
}

pub struct TrayShared {
    pub cfg: AppConfig,
    pub params: Arc<AudioParams>,
    pub bridge: Arc<Mutex<DryFallbackBridge>>,
    pub monitor_sink: Arc<MonitorSink>,
    pub stream: Option<WasapiDuplexStream>,
    pub monitor_stream: Option<MonitorStream>,
    pub stop: Arc<AtomicBool>,
    pub show_window_req: Arc<AtomicBool>,
    pub exit_req: Arc<AtomicBool>,
    pub egui_ctx: Option<egui::Context>,
    pub status: UiStatus,
    pub update_state: UpdateState,
}

static TRAY_STATE: Mutex<Option<Arc<Mutex<TrayShared>>>> = Mutex::new(None);
static TRAY_ICON_KIND: Mutex<Option<TrayStatusKind>> = Mutex::new(None);
static LAST_INPUTS: Mutex<Vec<AudioDeviceInfo>> = Mutex::new(Vec::new());
static LAST_OUTPUTS: Mutex<Vec<AudioDeviceInfo>> = Mutex::new(Vec::new());
static CURRENT_HICON: Mutex<Option<isize>> = Mutex::new(None);

const APP_ICON_RGBA: &[u8] = include_bytes!("../assets/icon.rgba");
const APP_ICON_SRC_SIZE: usize = 64;

fn create_tray_icon(r: u8, g: u8, b: u8) -> Result<HICON> {
    const SIZE: i32 = 32;
    const SCALE: usize = APP_ICON_SRC_SIZE / SIZE as usize; // 2x box filter
    unsafe {
        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: SIZE,
                biHeight: -SIZE, // top-down
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut bits: *mut std::ffi::c_void = std::ptr::null_mut();
        let color_bmp: HBITMAP = CreateDIBSection(None, &bmi, DIB_RGB_COLORS, &mut bits, None, 0)?;
        if !bits.is_null() && APP_ICON_RGBA.len() == APP_ICON_SRC_SIZE * APP_ICON_SRC_SIZE * 4 {
            let pixels = std::slice::from_raw_parts_mut(bits as *mut u32, (SIZE * SIZE) as usize);
            let dot_cx = 25.0_f32;
            let dot_cy = 25.0_f32;
            let dot_r = 4.6_f32;
            let ring_r = 6.2_f32;

            for y in 0..SIZE as usize {
                for x in 0..SIZE as usize {
                    // 2x2 premultiplied-alpha box downsample from 64x64 RGBA
                    let mut sum_a = 0.0_f32;
                    let mut sum_r = 0.0_f32;
                    let mut sum_g = 0.0_f32;
                    let mut sum_b = 0.0_f32;
                    for sy in 0..SCALE {
                        for sx in 0..SCALE {
                            let off = ((y * SCALE + sy) * APP_ICON_SRC_SIZE + (x * SCALE + sx)) * 4;
                            let a = APP_ICON_RGBA[off + 3] as f32 / 255.0;
                            sum_r += APP_ICON_RGBA[off] as f32 * a;
                            sum_g += APP_ICON_RGBA[off + 1] as f32 * a;
                            sum_b += APP_ICON_RGBA[off + 2] as f32 * a;
                            sum_a += a;
                        }
                    }
                    let count = (SCALE * SCALE) as f32;
                    let mut out_a = (sum_a / count).clamp(0.0, 1.0);
                    let (mut out_r, mut out_g, mut out_b) = if sum_a > 1e-4 {
                        (sum_r / sum_a, sum_g / sum_a, sum_b / sum_a)
                    } else {
                        (0.0, 0.0, 0.0)
                    };

                    // Status indicator badge (bottom-right) with dark outline ring
                    let dx = x as f32 + 0.5 - dot_cx;
                    let dy = y as f32 + 0.5 - dot_cy;
                    let dist = (dx * dx + dy * dy).sqrt();
                    if dist <= ring_r {
                        let (sr, sg, sb, sa) = if dist <= dot_r {
                            let edge = (dot_r - dist + 0.5).clamp(0.0, 1.0);
                            // Inside badge: blend status color over dark ring
                            (
                                r as f32 * edge + 0x0F as f32 * (1.0 - edge),
                                g as f32 * edge + 0x17 as f32 * (1.0 - edge),
                                b as f32 * edge + 0x2A as f32 * (1.0 - edge),
                                1.0_f32,
                            )
                        } else {
                            let edge = (ring_r - dist + 0.5).clamp(0.0, 1.0);
                            (0x0F as f32, 0x17 as f32, 0x2A as f32, edge)
                        };
                        let inv = 1.0 - sa;
                        let na = sa + out_a * inv;
                        if na > 1e-4 {
                            out_r = (sr * sa + out_r * out_a * inv) / na;
                            out_g = (sg * sa + out_g * out_a * inv) / na;
                            out_b = (sb * sa + out_b * out_a * inv) / na;
                        }
                        out_a = na;
                    }

                    let a_u = (out_a * 255.0).round().clamp(0.0, 255.0) as u32;
                    let r_u = out_r.round().clamp(0.0, 255.0) as u32;
                    let g_u = out_g.round().clamp(0.0, 255.0) as u32;
                    let b_u = out_b.round().clamp(0.0, 255.0) as u32;
                    // BGRA
                    pixels[y * SIZE as usize + x] = (a_u << 24) | (r_u << 16) | (g_u << 8) | b_u;
                }
            }
        }
        let _ = COLORREF(0);
        let mask_bmp: HBITMAP = CreateBitmap(SIZE, SIZE, 1, 1, None);
        let ii = ICONINFO {
            fIcon: true.into(),
            xHotspot: 0,
            yHotspot: 0,
            hbmMask: mask_bmp,
            hbmColor: color_bmp,
        };
        let hicon = CreateIconIndirect(&ii)?;
        let _ = DeleteObject(color_bmp);
        let _ = DeleteObject(mask_bmp);
        Ok(hicon)
    }
}

pub fn color_for_kind(kind: TrayStatusKind) -> (u8, u8, u8) {
    match kind {
        TrayStatusKind::Loading => (0x3B, 0x82, 0xF6),  // blue
        TrayStatusKind::Wet => (0x22, 0xC5, 0x5E),      // green
        TrayStatusKind::Fallback => (0xEA, 0xB3, 0x08), // amber
        TrayStatusKind::Bypass => (0x94, 0xA3, 0xB8),   // gray
        TrayStatusKind::Error => (0xEF, 0x44, 0x44),    // red
    }
}

fn set_tip(nid: &mut NOTIFYICONDATAW, text: &str) {
    nid.szTip.fill(0);
    let encoded: Vec<u16> = text.encode_utf16().collect();
    let max_len = nid.szTip.len().saturating_sub(1);
    let n = encoded.len().min(max_len);
    nid.szTip[..n].copy_from_slice(&encoded[..n]);
}

unsafe fn update_tray_icon(hwnd: HWND, is_add: bool) {
    let shared_opt = TRAY_STATE.lock().ok().and_then(|g| g.clone());
    let (kind, tooltip) = if let Some(shared) = shared_opt {
        let st = shared.lock().unwrap();
        (st.status.kind, st.status.tooltip.clone())
    } else {
        (TrayStatusKind::Wet, "Voice Isolator".to_string())
    };

    let need_new_icon = {
        let prev = TRAY_ICON_KIND.lock().unwrap();
        *prev != Some(kind) || is_add
    };

    let hicon = if need_new_icon {
        let (r, g, b) = color_for_kind(kind);
        if let Ok(new_icon) = create_tray_icon(r, g, b) {
            let mut cur = CURRENT_HICON.lock().unwrap();
            if let Some(old_raw) = cur.replace(new_icon.0 as isize) {
                let _ = DestroyIcon(HICON(old_raw as *mut _));
            }
            *TRAY_ICON_KIND.lock().unwrap() = Some(kind);
            new_icon
        } else {
            return;
        }
    } else if let Some(raw) = *CURRENT_HICON.lock().unwrap() {
        HICON(raw as *mut _)
    } else {
        return;
    };

    let mut nid = NOTIFYICONDATAW {
        cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
        hWnd: hwnd,
        uID: TRAY_UID,
        uFlags: NIF_ICON | NIF_MESSAGE | NIF_TIP,
        uCallbackMessage: WM_TRAYICON,
        hIcon: hicon,
        ..Default::default()
    };
    set_tip(&mut nid, &tooltip);
    let _ = Shell_NotifyIconW(if is_add { NIM_ADD } else { NIM_MODIFY }, &nid);
}

fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

pub fn request_show_window(shared: &Arc<Mutex<TrayShared>>) {
    let st = shared.lock().unwrap();
    st.show_window_req.store(true, Ordering::Release);
    if let Some(ctx) = &st.egui_ctx {
        ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
        ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(false));
        ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
        ctx.request_repaint();
    }
    drop(st);

    // Win32 fallback: eframe/winit stops invoking App::update() while the viewport is hidden,
    // so show & restore the HWND directly so the window immediately reappears and repaints.
    #[cfg(windows)]
    unsafe {
        use windows::Win32::UI::WindowsAndMessaging::{
            FindWindowW, SetForegroundWindow, ShowWindow, SW_RESTORE, SW_SHOW,
        };
        if let Ok(hwnd) = FindWindowW(None, w!("Voice Isolator")) {
            if !hwnd.0.is_null() {
                let _ = ShowWindow(hwnd, SW_SHOW);
                let _ = ShowWindow(hwnd, SW_RESTORE);
                let _ = SetForegroundWindow(hwnd);
            }
        }
    }
}

pub fn request_exit(shared: &Arc<Mutex<TrayShared>>) {
    let st = shared.lock().unwrap();
    st.exit_req.store(true, Ordering::Release);
    st.stop.store(true, Ordering::SeqCst);
    if let Some(ctx) = &st.egui_ctx {
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        ctx.request_repaint();
    }
}

pub fn set_enabled(shared: &Arc<Mutex<TrayShared>>, enabled: bool) {
    let mut st = shared.lock().unwrap();
    st.cfg.enabled = enabled;
    if let Ok(mut br) = st.bridge.lock() {
        br.dry_mode = !enabled;
    }
    if !enabled {
        st.status.kind = TrayStatusKind::Bypass;
    } else if st.status.kind == TrayStatusKind::Bypass {
        st.status.kind = TrayStatusKind::Wet;
    }
    let _ = st.cfg.save();
}

pub fn set_buffer_blocks(shared: &Arc<Mutex<TrayShared>>, buffer_blocks: usize) {
    let blocks = buffer_blocks.clamp(2, 4);
    let mut st = shared.lock().unwrap();
    st.cfg.buffer_blocks = blocks;
    let block_samples = st.cfg.block_frames * HOP;
    let delay_samples = N_FFT + HOP * st.cfg.lookahead_frames + block_samples * blocks;
    if let Ok(mut br) = st.bridge.lock() {
        br.set_delay_samples(delay_samples, blocks);
    }
    let _ = st.cfg.save();
}

pub fn restart_monitor(shared: &Arc<Mutex<TrayShared>>) {
    let (enabled, sink, params, dev_name) = {
        let mut st = shared.lock().unwrap();
        if let Some(mut old) = st.monitor_stream.take() {
            old.stop();
        }
        (
            st.cfg.monitor_enabled,
            Arc::clone(&st.monitor_sink),
            Arc::clone(&st.params),
            st.cfg.monitor_device_name.clone(),
        )
    };
    if !enabled {
        sink.set_active(false);
        return;
    }
    match MonitorStream::start(sink, params, dev_name) {
        Ok(ms) => {
            let mut st = shared.lock().unwrap();
            st.monitor_stream = Some(ms);
            if st
                .status
                .last_error
                .as_deref()
                .map(|s| s.starts_with("モニター"))
                .unwrap_or(false)
            {
                st.status.last_error = None;
            }
        }
        Err(e) => {
            eprintln!("[monitor] Failed to start monitor stream: {e:#}");
            let mut st = shared.lock().unwrap();
            st.status.last_error = Some(format!("モニター出力エラー: {e:#}"));
        }
    }
}

pub fn restart_stream(shared: &Arc<Mutex<TrayShared>>) {
    let (bridge, params, monitor_sink, in_name, out_name) = {
        let mut st = shared.lock().unwrap();
        if let Some(mut old) = st.stream.take() {
            old.stop();
        }
        (
            Arc::clone(&st.bridge),
            Arc::clone(&st.params),
            Arc::clone(&st.monitor_sink),
            st.cfg.input_device_name.clone(),
            st.cfg.output_device_name.clone(),
        )
    };
    match WasapiDuplexStream::start(bridge, params, monitor_sink, in_name, out_name) {
        Ok(new_stream) => {
            let mut st = shared.lock().unwrap();
            st.stream = Some(new_stream);
            st.status.last_error = None;
        }
        Err(e) => {
            eprintln!("[tray] Failed to restart audio stream: {e:#}");
            let mut st = shared.lock().unwrap();
            st.status.kind = TrayStatusKind::Error;
            st.status.summary = "オーディオデバイスエラー".to_string();
            st.status.tooltip = "Voice Isolator: Audio error".to_string();
            st.status.last_error = Some(format!("{e:#}"));
        }
    }
}

unsafe fn show_context_menu(hwnd: HWND) {
    let shared_opt = TRAY_STATE.lock().ok().and_then(|g| g.clone());
    let Some(shared) = shared_opt else { return };

    let (summary, enabled, cur_in, cur_out) = {
        let st = shared.lock().unwrap();
        (
            st.status.summary.clone(),
            st.cfg.enabled,
            st.cfg.input_device_name.clone(),
            st.cfg.output_device_name.clone(),
        )
    };

    let inputs = list_devices(true).unwrap_or_default();
    let outputs = list_devices(false).unwrap_or_default();
    *LAST_INPUTS.lock().unwrap() = inputs.clone();
    *LAST_OUTPUTS.lock().unwrap() = outputs.clone();

    let Ok(menu) = CreatePopupMenu() else { return };
    let Ok(in_menu) = CreatePopupMenu() else {
        let _ = DestroyMenu(menu);
        return;
    };
    let Ok(out_menu) = CreatePopupMenu() else {
        let _ = DestroyMenu(in_menu);
        let _ = DestroyMenu(menu);
        return;
    };

    let status_w = to_wide(&summary);
    let _ = AppendMenuW(menu, MF_STRING | MF_GRAYED, 0, PCWSTR(status_w.as_ptr()));
    let _ = AppendMenuW(menu, MF_SEPARATOR, 0, None);

    let _ = AppendMenuW(menu, MF_STRING, ID_OPEN_WINDOW, w!("ウィンドウを開く"));
    let toggle_flags = MF_STRING | if enabled { MF_CHECKED } else { MF_UNCHECKED };
    let _ = AppendMenuW(menu, toggle_flags, ID_TOGGLE_ENABLE, w!("AIノイズ除去を有効"));

    for (idx, d) in inputs.iter().enumerate() {
        let matched = cur_in
            .as_deref()
            .map(|c| d.name.to_lowercase().contains(&c.to_lowercase()))
            .unwrap_or(false);
        let flags = MF_STRING | if matched { MF_CHECKED } else { MF_UNCHECKED };
        let label = to_wide(&d.name);
        let _ = AppendMenuW(in_menu, flags, ID_INPUT_BASE + idx, PCWSTR(label.as_ptr()));
    }
    let _ = AppendMenuW(menu, MF_POPUP, in_menu.0 as usize, w!("入力デバイス"));

    for (idx, d) in outputs.iter().enumerate() {
        let matched = cur_out
            .as_deref()
            .map(|c| d.name.to_lowercase().contains(&c.to_lowercase()))
            .unwrap_or(false);
        let flags = MF_STRING | if matched { MF_CHECKED } else { MF_UNCHECKED };
        let label = to_wide(&d.name);
        let _ = AppendMenuW(out_menu, flags, ID_OUTPUT_BASE + idx, PCWSTR(label.as_ptr()));
    }
    let _ = AppendMenuW(menu, MF_POPUP, out_menu.0 as usize, w!("出力デバイス"));

    let _ = AppendMenuW(menu, MF_SEPARATOR, 0, None);
    let _ = AppendMenuW(menu, MF_STRING, ID_OPEN_LOGS, w!("診断ログフォルダを開く"));
    let _ = AppendMenuW(menu, MF_STRING, ID_EXIT, w!("完全終了"));

    let mut pt = POINT::default();
    let _ = GetCursorPos(&mut pt);
    let _ = SetForegroundWindow(hwnd);
    let _ = TrackPopupMenu(menu, TPM_LEFTALIGN | TPM_BOTTOMALIGN, pt.x, pt.y, 0, hwnd, None);
    let _ = DestroyMenu(menu);
}

unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match msg {
        WM_TRAYICON => {
            let evt = lparam.0 as u32;
            if evt == WM_RBUTTONUP {
                show_context_menu(hwnd);
            } else if evt == WM_LBUTTONUP || evt == WM_LBUTTONDBLCLK {
                if let Some(shared) = TRAY_STATE.lock().ok().and_then(|g| g.clone()) {
                    request_show_window(&shared);
                }
            }
            LRESULT(0)
        }
        WM_TIMER => {
            if let Some(shared) = TRAY_STATE.lock().ok().and_then(|g| g.clone()) {
                let should_stop = shared.lock().unwrap().stop.load(Ordering::Relaxed);
                if should_stop {
                    let _ = DestroyWindow(hwnd);
                    return LRESULT(0);
                }
            }
            update_tray_icon(hwnd, false);
            LRESULT(0)
        }
        WM_COMMAND => {
            let cmd = wparam.0 & 0xFFFF;
            let shared_opt = TRAY_STATE.lock().ok().and_then(|g| g.clone());
            if let Some(shared) = shared_opt {
                if cmd == ID_OPEN_WINDOW {
                    request_show_window(&shared);
                } else if cmd == ID_TOGGLE_ENABLE {
                    let next = !shared.lock().unwrap().cfg.enabled;
                    set_enabled(&shared, next);
                    update_tray_icon(hwnd, false);
                } else if cmd == ID_OPEN_LOGS {
                    let base = std::env::var_os("APPDATA")
                        .map(std::path::PathBuf::from)
                        .unwrap_or_else(|| std::path::PathBuf::from("."));
                    let dir = base.join("voice-isolator-win");
                    let _ = std::fs::create_dir_all(&dir);
                    let _ = std::process::Command::new("explorer.exe").arg(dir).spawn();
                } else if cmd == ID_EXIT {
                    request_exit(&shared);
                    let _ = DestroyWindow(hwnd);
                } else if (ID_INPUT_BASE..ID_OUTPUT_BASE).contains(&cmd) {
                    let idx = cmd - ID_INPUT_BASE;
                    if let Some(dev) = LAST_INPUTS.lock().unwrap().get(idx).cloned() {
                        {
                            let mut st = shared.lock().unwrap();
                            st.cfg.input_device_name = Some(dev.name.clone());
                            let _ = st.cfg.save();
                        }
                        restart_stream(&shared);
                    }
                } else if cmd >= ID_OUTPUT_BASE {
                    let idx = cmd - ID_OUTPUT_BASE;
                    if let Some(dev) = LAST_OUTPUTS.lock().unwrap().get(idx).cloned() {
                        {
                            let mut st = shared.lock().unwrap();
                            st.cfg.output_device_name = Some(dev.name.clone());
                            let _ = st.cfg.save();
                        }
                        restart_stream(&shared);
                    }
                }
            }
            LRESULT(0)
        }
        WM_DESTROY => {
            let nid = NOTIFYICONDATAW {
                cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
                hWnd: hwnd,
                uID: TRAY_UID,
                ..Default::default()
            };
            let _ = Shell_NotifyIconW(NIM_DELETE, &nid);
            if let Some(old_raw) = CURRENT_HICON.lock().unwrap().take() {
                let _ = DestroyIcon(HICON(old_raw as *mut _));
            }
            PostQuitMessage(0);
            LRESULT(0)
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

pub fn run_tray_loop(shared: Arc<Mutex<TrayShared>>) -> Result<()> {
    *TRAY_STATE.lock().unwrap() = Some(shared);
    unsafe {
        let hinst = GetModuleHandleW(None)?;
        let cls_name = w!("VoiceIsolatorWinTray");
        let wc = WNDCLASSW {
            lpfnWndProc: Some(wnd_proc),
            hInstance: hinst.into(),
            lpszClassName: cls_name,
            ..Default::default()
        };
        let _ = RegisterClassW(&wc);

        let hwnd = CreateWindowExW(
            Default::default(),
            cls_name,
            w!("VoiceIsolatorWinTrayMsg"),
            Default::default(),
            0,
            0,
            0,
            0,
            None,
            None,
            hinst,
            None,
        )?;

        update_tray_icon(hwnd, true);
        let _ = SetTimer(hwnd, TIMER_UPDATE_ID, 400, None);

        let mut msg = MSG::default();
        while GetMessageW(&mut msg, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
    Ok(())
}
