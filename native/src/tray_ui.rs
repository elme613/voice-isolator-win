//! Lightweight Win32 system tray UI (Shell_NotifyIconW) for Voice Isolator.
//!
//! Features:
//! - Colored circular status icon (Green=Wet, Yellow=Fallback, Gray=Bypass, Red=Error)
//! - Live tooltip showing 1L/2L latency and fallback %
//! - Right-click menu: Status, ON/Bypass toggle, Input/Output device switchers, Exit

use crate::audio_wasapi::{list_devices, AudioDeviceInfo, WasapiDuplexStream};
use crate::config::AppConfig;
use crate::fallback_bridge::DryFallbackBridge;
use anyhow::Result;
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
    WM_DESTROY, WM_RBUTTONUP, WM_TIMER, WNDCLASSW,
};

const WM_TRAYICON: u32 = WM_APP + 1;
const TIMER_UPDATE_ID: usize = 1;
const TRAY_UID: u32 = 1;

const ID_TOGGLE_ENABLE: usize = 1001;
const ID_EXIT: usize = 1002;
const ID_INPUT_BASE: usize = 2000;
const ID_OUTPUT_BASE: usize = 3000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayStatusKind {
    Wet,
    Fallback,
    Bypass,
    Error,
}

#[derive(Debug, Clone)]
pub struct UiStatus {
    pub kind: TrayStatusKind,
    pub summary: String,
    pub tooltip: String,
}

impl Default for UiStatus {
    fn default() -> Self {
        Self {
            kind: TrayStatusKind::Wet,
            summary: "Starting...".to_string(),
            tooltip: "Voice Isolator: Starting...".to_string(),
        }
    }
}

pub struct TrayShared {
    pub cfg: AppConfig,
    pub bridge: Arc<Mutex<DryFallbackBridge>>,
    pub stream: Option<WasapiDuplexStream>,
    pub stop: Arc<AtomicBool>,
    pub status: UiStatus,
}

static TRAY_STATE: Mutex<Option<Arc<Mutex<TrayShared>>>> = Mutex::new(None);
static TRAY_ICON_KIND: Mutex<Option<TrayStatusKind>> = Mutex::new(None);
static LAST_INPUTS: Mutex<Vec<AudioDeviceInfo>> = Mutex::new(Vec::new());
static LAST_OUTPUTS: Mutex<Vec<AudioDeviceInfo>> = Mutex::new(Vec::new());
static CURRENT_HICON: Mutex<Option<isize>> = Mutex::new(None);

fn create_circle_icon(r: u8, g: u8, b: u8) -> Result<HICON> {
    const SIZE: i32 = 16;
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
        if !bits.is_null() {
            let pixels = std::slice::from_raw_parts_mut(bits as *mut u32, (SIZE * SIZE) as usize);
            let center = (SIZE as f32 - 1.0) * 0.5;
            for y in 0..SIZE {
                for x in 0..SIZE {
                    let dx = x as f32 - center;
                    let dy = y as f32 - center;
                    let dist = (dx * dx + dy * dy).sqrt();
                    let idx = (y * SIZE + x) as usize;
                    if dist <= 6.2 {
                        // BGRA
                        pixels[idx] = 0xFF00_0000
                            | ((r as u32) << 16)
                            | ((g as u32) << 8)
                            | (b as u32);
                    } else if dist <= 7.2 {
                        // Dark border
                        pixels[idx] = 0xFF1F_2937;
                    } else {
                        pixels[idx] = 0x0000_0000;
                    }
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

fn color_for_kind(kind: TrayStatusKind) -> (u8, u8, u8) {
    match kind {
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
        if let Ok(new_icon) = create_circle_icon(r, g, b) {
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

    let toggle_flags = MF_STRING | if enabled { MF_CHECKED } else { MF_UNCHECKED };
    let _ = AppendMenuW(menu, toggle_flags, ID_TOGGLE_ENABLE, w!("Noise Cancel Enabled"));

    for (idx, d) in inputs.iter().enumerate() {
        let matched = cur_in
            .as_deref()
            .map(|c| d.name.to_lowercase().contains(&c.to_lowercase()))
            .unwrap_or(false);
        let flags = MF_STRING | if matched { MF_CHECKED } else { MF_UNCHECKED };
        let label = to_wide(&d.name);
        let _ = AppendMenuW(in_menu, flags, ID_INPUT_BASE + idx, PCWSTR(label.as_ptr()));
    }
    let _ = AppendMenuW(menu, MF_POPUP, in_menu.0 as usize, w!("Input Device"));

    for (idx, d) in outputs.iter().enumerate() {
        let matched = cur_out
            .as_deref()
            .map(|c| d.name.to_lowercase().contains(&c.to_lowercase()))
            .unwrap_or(false);
        let flags = MF_STRING | if matched { MF_CHECKED } else { MF_UNCHECKED };
        let label = to_wide(&d.name);
        let _ = AppendMenuW(out_menu, flags, ID_OUTPUT_BASE + idx, PCWSTR(label.as_ptr()));
    }
    let _ = AppendMenuW(menu, MF_POPUP, out_menu.0 as usize, w!("Output Device"));

    let _ = AppendMenuW(menu, MF_SEPARATOR, 0, None);
    let _ = AppendMenuW(menu, MF_STRING, ID_EXIT, w!("Exit"));

    let mut pt = POINT::default();
    let _ = GetCursorPos(&mut pt);
    let _ = SetForegroundWindow(hwnd);
    let _ = TrackPopupMenu(menu, TPM_LEFTALIGN | TPM_BOTTOMALIGN, pt.x, pt.y, 0, hwnd, None);
    let _ = DestroyMenu(menu);
}

fn restart_stream(shared: &Arc<Mutex<TrayShared>>) {
    let (bridge, in_name, out_name) = {
        let mut st = shared.lock().unwrap();
        if let Some(mut old) = st.stream.take() {
            old.stop();
        }
        (
            Arc::clone(&st.bridge),
            st.cfg.input_device_name.clone(),
            st.cfg.output_device_name.clone(),
        )
    };
    match WasapiDuplexStream::start(bridge, in_name, out_name) {
        Ok(new_stream) => {
            shared.lock().unwrap().stream = Some(new_stream);
        }
        Err(e) => {
            eprintln!("[tray] Failed to restart audio stream: {e:#}");
            let mut st = shared.lock().unwrap();
            st.status = UiStatus {
                kind: TrayStatusKind::Error,
                summary: "Audio device error".to_string(),
                tooltip: format!("Voice Isolator: Audio error"),
            };
        }
    }
}

unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match msg {
        WM_TRAYICON => {
            if lparam.0 as u32 == WM_RBUTTONUP {
                show_context_menu(hwnd);
            }
            LRESULT(0)
        }
        WM_TIMER => {
            update_tray_icon(hwnd, false);
            LRESULT(0)
        }
        WM_COMMAND => {
            let cmd = wparam.0 & 0xFFFF;
            let shared_opt = TRAY_STATE.lock().ok().and_then(|g| g.clone());
            if let Some(shared) = shared_opt {
                if cmd == ID_TOGGLE_ENABLE {
                    let enabled = {
                        let mut st = shared.lock().unwrap();
                        st.cfg.enabled = !st.cfg.enabled;
                        let en = st.cfg.enabled;
                        if let Ok(mut br) = st.bridge.lock() {
                            br.dry_mode = !en;
                        }
                        if !en {
                            st.status.kind = TrayStatusKind::Bypass;
                        }
                        let _ = st.cfg.save();
                        en
                    };
                    println!("[tray] Noise cancel enabled={enabled}");
                    update_tray_icon(hwnd, false);
                } else if cmd == ID_EXIT {
                    shared.lock().unwrap().stop.store(true, Ordering::SeqCst);
                    let _ = DestroyWindow(hwnd);
                } else if (ID_INPUT_BASE..ID_OUTPUT_BASE).contains(&cmd) {
                    let idx = cmd - ID_INPUT_BASE;
                    if let Some(dev) = LAST_INPUTS.lock().unwrap().get(idx).cloned() {
                        {
                            let mut st = shared.lock().unwrap();
                            st.cfg.input_device_name = Some(dev.name.clone());
                            let _ = st.cfg.save();
                        }
                        println!("[tray] Switched input -> {}", dev.name);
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
                        println!("[tray] Switched output -> {}", dev.name);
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
            w!("Voice Isolator"),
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
        let _ = SetTimer(hwnd, TIMER_UPDATE_ID, 1000, None);

        let mut msg = MSG::default();
        while GetMessageW(&mut msg, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
    Ok(())
}
