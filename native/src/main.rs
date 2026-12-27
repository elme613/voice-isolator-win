//! Native Windows voice isolator using Rust + ONNX Runtime (CUDA Graph + high-priority stream)
//! + WASAPI (Pro Audio MMCSS) + timestamped 30ms dry fallback + egui control panel + tray UI.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app_ui;
mod audio_wasapi;
mod config;
mod crash_report;
mod cuda_stream;
mod fallback_bridge;
mod ort_engine;
mod stft;
mod tray_ui;
mod updater;

use anyhow::Result;
use app_ui::VoiceIsolatorApp;
use audio_wasapi::{list_devices, MonitorSink, MonitorStream, WasapiDuplexStream};
use config::{AppConfig, AudioParams};
use eframe::egui;
use fallback_bridge::{DryFallbackBridge, HOP, N_FFT, SR};
use ort_engine::{ResetKind, StreamingIsolatorEngine};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use tray_ui::{run_tray_loop, LatencyPoint, TrayShared, TrayStatusKind, UiStatus, MAX_LATENCY_HISTORY};

fn main() -> Result<()> {
    updater::cleanup_old_exe();
    let args: Vec<String> = std::env::args().collect();
    let cli_mode = args.iter().any(|a| a == "--cli") || args.iter().any(|a| a == "--list-devices");
    crash_report::install_panic_hook(!cli_mode);

    if let Err(e) = run(&args) {
        let msg = format!("{e:#}");
        crash_report::log_error("FATAL", &msg);
        let report_path =
            crash_report::write_crash_report("FATAL", "main", "main.rs", &msg);
        if !cli_mode {
            if let Some(p) = &report_path {
                crash_report::show_error_dialog(&format!(
                    "Voice Isolator の起動・実行中に致命的なエラーが発生しました。\n\nクラッシュレポートを保存しました:\n{}\n\n{}",
                    p.display(),
                    msg
                ));
            }
        }
        return Err(e);
    }
    Ok(())
}

fn run(args: &[String]) -> Result<()> {
    if args.iter().any(|a| a == "--list-devices") {
        attach_parent_console_if_needed();
        println!("=== WASAPI Capture Devices ===");
        for (i, d) in list_devices(true)?.iter().enumerate() {
            println!("  [{i}] {}", d.name);
        }
        println!("=== WASAPI Render Devices ===");
        for (i, d) in list_devices(false)?.iter().enumerate() {
            println!("  [{i}] {}", d.name);
        }
        return Ok(());
    }

    let dry_only = args.iter().any(|a| a == "--dry-only");
    let cli_mode = args.iter().any(|a| a == "--cli");
    let start_minimized = args.iter().any(|a| a == "--minimized");
    if cli_mode {
        attach_parent_console_if_needed();
    }

    // Single-instance guard (prevents double-opening mic / RTX 3090 VRAM contention).
    // If an existing instance is hung (e.g. after NVIDIA driver reset), offer to restart it.
    let _instance_guard = match acquire_single_instance_mutex() {
        Some(g) => g,
        None => {
            if cli_mode {
                eprintln!("[app] Voice Isolator is already running.");
                return Ok(());
            }
            if handle_existing_instance() {
                return Ok(());
            }
            // Retry acquiring mutex after terminating the unresponsive process
            thread::sleep(Duration::from_millis(800));
            match acquire_single_instance_mutex() {
                Some(g) => g,
                None => return Ok(()),
            }
        }
    };

    let mut cfg = AppConfig::load();

    // Optional CLI overrides
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--in" if i + 1 < args.len() => {
                cfg.input_device_name = Some(args[i + 1].clone());
                i += 1;
            }
            "--out" if i + 1 < args.len() => {
                cfg.output_device_name = Some(args[i + 1].clone());
                i += 1;
            }
            "--model" if i + 1 < args.len() => {
                cfg.model_path = args[i + 1].clone();
                i += 1;
            }
            _ => {}
        }
        i += 1;
    }

    let block_samples = cfg.block_frames * HOP;
    let buf_blocks = cfg.buffer_blocks.clamp(2, 4);
    let delay_samples = N_FFT + HOP * cfg.lookahead_frames + block_samples * buf_blocks;
    let budget_ms = cfg.block_frames as f64 * 10.0;
    let params = Arc::new(AudioParams::from_config(&cfg));
    let monitor_sink = Arc::new(MonitorSink::new());
    let bridge = Arc::new(Mutex::new(DryFallbackBridge::new(
        block_samples,
        delay_samples,
        HOP * 3,
    )));
    if dry_only || !cfg.enabled {
        bridge.lock().unwrap().dry_mode = true;
    }

    let stop = Arc::new(AtomicBool::new(false));
    let show_window_req = Arc::new(AtomicBool::new(false));
    let exit_req = Arc::new(AtomicBool::new(false));

    let initial_stream = match WasapiDuplexStream::start(
        Arc::clone(&bridge),
        Arc::clone(&params),
        Arc::clone(&monitor_sink),
        cfg.input_device_name.clone(),
        cfg.output_device_name.clone(),
    ) {
        Ok(s) => Some(s),
        Err(e) => {
            let msg = format!("{e:#}");
            eprintln!("[app] Initial audio stream error: {msg}");
            crash_report::log_error("AUDIO_INIT", &msg);
            None
        }
    };

    let initial_monitor = if cfg.monitor_enabled {
        MonitorStream::start(
            Arc::clone(&monitor_sink),
            Arc::clone(&params),
            cfg.monitor_device_name.clone(),
        )
        .ok()
    } else {
        None
    };

    let mut init_status = UiStatus {
        budget_ms,
        ..UiStatus::default()
    };
    if dry_only {
        init_status.kind = TrayStatusKind::Bypass;
        init_status.summary = "バイパス (dry-only)".to_string();
        init_status.tooltip = "Voice Isolator: Bypass (dry-only)".to_string();
    } else if initial_stream.is_none() {
        init_status.kind = TrayStatusKind::Error;
        init_status.summary = "オーディオデバイスエラー".to_string();
        init_status.last_error = Some("オーディオデバイスを開けませんでした。設定を確認してください。".to_string());
    }

    let shared = Arc::new(Mutex::new(TrayShared {
        cfg: cfg.clone(),
        params: Arc::clone(&params),
        bridge: Arc::clone(&bridge),
        monitor_sink: Arc::clone(&monitor_sink),
        stream: initial_stream,
        monitor_stream: initial_monitor,
        stop: Arc::clone(&stop),
        show_window_req,
        exit_req,
        egui_ctx: None,
        status: init_status,
        update_state: updater::UpdateState::Checking,
    }));

    // Check GitHub Releases on startup and then once every hour in the background.
    // When `auto_update` is enabled, download & swap the exe automatically and relaunch.
    {
        let sh_upd = Arc::clone(&shared);
        let stop_upd = Arc::clone(&stop);
        let _ = thread::Builder::new()
            .name("update-check".to_string())
            .spawn(move || {
                const CHECK_INTERVAL_SECS: u64 = 3600; // 1 hour
                while !stop_upd.load(Ordering::Relaxed) {
                    if let Ok(mut st) = sh_upd.lock() {
                        st.update_state = updater::UpdateState::Checking;
                        if let Some(ctx) = &st.egui_ctx {
                            ctx.request_repaint();
                        }
                    }

                    let next_state = match updater::check_for_update() {
                        Ok(Some(info)) => {
                            let auto_on = sh_upd.lock().map(|st| st.cfg.auto_update).unwrap_or(true);
                            if auto_on {
                                append_startup_log(&format!(
                                    "auto-update: downloading v{}",
                                    info.version
                                ));
                                if let Ok(mut st) = sh_upd.lock() {
                                    st.update_state =
                                        updater::UpdateState::Downloading(info.version.clone());
                                    if let Some(ctx) = &st.egui_ctx {
                                        ctx.request_repaint();
                                    }
                                }
                                match updater::download_and_install(&info) {
                                    Ok(()) => {
                                        append_startup_log(&format!(
                                            "auto-update: installed v{}, relaunching",
                                            info.version
                                        ));
                                        tray_ui::request_exit(&sh_upd);
                                        return;
                                    }
                                    Err(e) => {
                                        let msg = format!("{e:#}");
                                        append_startup_log(&format!(
                                            "auto-update failed: {msg}"
                                        ));
                                        crash_report::log_error("AUTO_UPDATE", &msg);
                                        updater::UpdateState::Failed(msg)
                                    }
                                }
                            } else {
                                updater::UpdateState::Available(info)
                            }
                        }
                        Ok(None) => updater::UpdateState::UpToDate,
                        Err(e) => {
                            append_startup_log(&format!("update check failed: {e:#}"));
                            updater::UpdateState::CheckFailed
                        }
                    };
                    if let Ok(mut st) = sh_upd.lock() {
                        st.update_state = next_state;
                        if let Some(ctx) = &st.egui_ctx {
                            ctx.request_repaint();
                        }
                    }

                    // Sleep in 1s chunks so exiting the app never waits for the 1h timer.
                    for _ in 0..CHECK_INTERVAL_SECS {
                        if stop_upd.load(Ordering::Relaxed) {
                            return;
                        }
                        thread::sleep(Duration::from_secs(1));
                    }
                }
            });
    }

    // Spawn model loader + GPU worker in background so the GUI opens instantaneously!
    let mut worker_handle = None;
    if !dry_only {
        let br_w = Arc::clone(&bridge);
        let sh_w = Arc::clone(&shared);
        let stop_w = Arc::clone(&stop);
        let cfg_w = cfg.clone();

        worker_handle = Some(
            thread::Builder::new()
                .name("gpu-worker".to_string())
                .spawn(move || {
                    reset_startup_log();
                    let sh_panic = Arc::clone(&sh_w);
                    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                        let exe_str = std::env::current_exe()
                            .map(|p| p.display().to_string())
                            .unwrap_or_else(|_| "<unknown>".to_string());
                        append_startup_log(&format!("exe={exe_str}"));

                        let model_path = resolve_model_path(&cfg_w.model_path);
                        let dll_dirs = find_runtime_dll_dirs();
                        println!("[app] Model: {}", model_path.display());
                        append_startup_log(&format!(
                            "model={} exists={}",
                            model_path.display(),
                            model_path.is_file()
                        ));
                        append_startup_log(&format!("dll_dirs={dll_dirs:?}"));

                        let sh_prog = Arc::clone(&sh_w);
                        let mut on_progress = |msg: &str| {
                            append_startup_log(&format!("stage: {msg}"));
                            if let Ok(mut st) = sh_prog.lock() {
                                st.status.summary = msg.to_string();
                                st.status.tooltip = format!("Voice Isolator: {msg}");
                            }
                        };

                        // Respect config.json strictly: never persist false overwrites to config.json.
                        // If a previous launch crashed/hung mid-warmup, temporarily try without
                        // high_priority_cuda_stream for this launch only (keeping cuda_graph=true).
                        let use_cuda_graph = cfg_w.cuda_graph;
                        let mut use_hp_stream = cfg_w.high_priority_cuda_stream;
                        let sentinel = cuda_graph_sentinel_path();
                        if use_cuda_graph && sentinel.is_file() {
                            if use_hp_stream {
                                append_startup_log(
                                    "WARNING: previous launch did not finish CUDA Graph warmup; temporarily disabling high_priority_cuda_stream for this launch only (config.json unchanged, keeping cuda_graph=true)",
                                );
                                use_hp_stream = false;
                            } else {
                                append_startup_log(
                                    "WARNING: previous launch did not finish CUDA Graph warmup; keeping config.json settings",
                                );
                            }
                            let _ = std::fs::remove_file(&sentinel);
                        }
                        if use_cuda_graph {
                            if let Some(parent) = sentinel.parent() {
                                let _ = std::fs::create_dir_all(parent);
                            }
                            let _ = std::fs::write(&sentinel, "pending");
                        }
                        append_startup_log(&format!(
                            "mode: cuda_graph={use_cuda_graph} high_priority_stream={use_hp_stream}"
                        ));

                        let mut engine = match StreamingIsolatorEngine::new(
                            &model_path,
                            &dll_dirs,
                            cfg_w.block_frames,
                            cfg_w.lookahead_frames,
                            cfg_w.crossfade_frames,
                            use_hp_stream,
                            use_cuda_graph,
                            &mut on_progress,
                        ) {
                            Ok(e) => {
                                let _ = std::fs::remove_file(&sentinel);
                                append_startup_log("engine ready");
                                e
                            }
                            Err(e) => {
                                let err_msg = format!("モデル読込失敗: {e:#}");
                                eprintln!("[app] Failed to load ONNX engine: {e:#}");
                                append_startup_log(&format!("ERROR: {err_msg}"));
                                crash_report::log_error("MODEL_LOAD", &format!("{e:#}"));
                                let mut st = sh_w.lock().unwrap();
                                st.status.kind = TrayStatusKind::Error;
                                st.status.summary = "モデル読込エラー".to_string();
                                st.status.tooltip = "Voice Isolator: Model load error".to_string();
                                st.status.last_error = Some(format!(
                                    "{err_msg}\n(ログ: {})",
                                    startup_log_path().display()
                                ));
                                return;
                            }
                        };

                        {
                            let mut st = sh_w.lock().unwrap();
                            st.status.kind = if st.cfg.enabled {
                                TrayStatusKind::Wet
                            } else {
                                TrayStatusKind::Bypass
                            };
                            st.status.summary = "準備完了".to_string();
                            st.status.tooltip = "Voice Isolator: Ready".to_string();
                            st.status.avg_1l_ms = None;
                            st.status.avg_2l_ms = None;
                        }

                        let mut stream_offset = 0i64;
                        let mut expected_in_pos: Option<i64> = None;
                        let mut t1 = Vec::<f64>::new();
                        let mut t2 = Vec::<f64>::new();
                        let mut logged_blocks = 0usize;
                        let mut consecutive_errors = 0u32;
                        let mut gpu_recoveries = 0u32;
                        let mut last_ui_update = Instant::now();
                        let mut last_print = Instant::now();
                        let mut last_err: bool;

                        while !stop_w.load(Ordering::Relaxed) {
                        let block = match br_w.lock().ok().and_then(|b| b.pop_input_block()) {
                            Some(b) => b,
                            None => {
                                thread::sleep(Duration::from_millis(1));
                                continue;
                            }
                        };

                        if expected_in_pos.is_none() {
                            stream_offset = block.start_sample;
                        } else if Some(block.start_sample) != expected_in_pos {
                            stream_offset += block.start_sample - expected_in_pos.unwrap();
                        }
                        expected_in_pos = Some(block.start_sample + block.samples.len() as i64);

                        let (ai_enabled, allow_idle_sleep) = sh_w
                            .lock()
                            .map(|s| (s.cfg.enabled, s.cfg.idle_sleep))
                            .unwrap_or((true, true));
                        match engine.push_block(&block.samples, allow_idle_sleep, !ai_enabled) {
                            Ok(bo) => {
                                last_err = false;
                                consecutive_errors = 0;
                                gpu_recoveries = 0;
                                let (ahead_samples, in_fb) = if let Ok(br) = br_w.lock() {
                                    br.push_wet(bo.out_start_sample + stream_offset, &bo.samples);
                                    br.peek_ahead()
                                } else {
                                    (0, false)
                                };
                                let ahead_ms = ahead_samples as f32 / SR as f32 * 1000.0;
                                if bo.reset_kind != ResetKind::None && cli_mode {
                                    let kind_str = match bo.reset_kind {
                                        ResetKind::Silence => "silence",
                                        ResetKind::Forced => "FORCED",
                                        ResetKind::None => "none",
                                    };
                                    println!("[reset] {kind_str}");
                                }
                                if let Ok(mut st) = sh_w.lock() {
                                    st.status.kv_age_sec = bo.kv_age_sec;
                                    st.status.gpu_sleeping = bo.sleeping;
                                    match bo.reset_kind {
                                        ResetKind::Silence => st.status.silence_resets += 1,
                                        ResetKind::Forced => st.status.forced_resets += 1,
                                        ResetKind::None => {}
                                    }
                                    if bo.sleeping {
                                        let hist = &mut st.status.latency_history;
                                        if hist.len() >= MAX_LATENCY_HISTORY {
                                            hist.pop_front();
                                        }
                                        hist.push_back(LatencyPoint {
                                            ms: 0.0,
                                            is_two_lane: false,
                                            reset_kind: 0,
                                            ahead_ms,
                                            in_fallback: in_fb,
                                        });
                                    }
                                }
                                if bo.infer_ms > 0.0 {
                                    if logged_blocks < 3 {
                                        logged_blocks += 1;
                                        append_startup_log(&format!(
                                            "first-block #{logged_blocks}: {:.1}ms ({})",
                                            bo.infer_ms,
                                            if bo.is_two_lane { "2L" } else { "1L" }
                                        ));
                                    }
                                    if bo.is_two_lane {
                                        t2.push(bo.infer_ms);
                                    } else {
                                        t1.push(bo.infer_ms);
                                    }
                                    if let Ok(mut st) = sh_w.lock() {
                                        let hist = &mut st.status.latency_history;
                                        if hist.len() >= MAX_LATENCY_HISTORY {
                                            hist.pop_front();
                                        }
                                        hist.push_back(LatencyPoint {
                                            ms: bo.infer_ms as f32,
                                            is_two_lane: bo.is_two_lane,
                                            reset_kind: bo.reset_kind.as_u8(),
                                            ahead_ms,
                                            in_fallback: in_fb,
                                        });
                                    }
                                }
                            }
                            Err(e) => {
                                last_err = true;
                                consecutive_errors = consecutive_errors.saturating_add(1);
                                let err_str = format!("{e:#}");
                                eprintln!(
                                    "[worker] inference error #{consecutive_errors} (staying on dry fallback): {err_str}"
                                );
                                if consecutive_errors == 1 || consecutive_errors % 10 == 0 {
                                    crash_report::log_error("INFER", &err_str);
                                }
                                if let Ok(mut st) = sh_w.lock() {
                                    st.status.last_error = Some(format!("推論エラー: {err_str}"));
                                }

                                // Auto-recover engine after GPU disconnect / driver reset while keeping dry mic alive.
                                let gpu_lost = is_gpu_lost_error(&err_str);
                                if (gpu_lost || consecutive_errors >= 5) && gpu_recoveries < 3 {
                                    let wait_secs = [3u64, 5, 10][gpu_recoveries as usize];
                                    gpu_recoveries += 1;
                                    append_startup_log(&format!(
                                        "GPU_RECOVERY #{gpu_recoveries}: waiting {wait_secs}s before re-initializing engine (gpu_lost={gpu_lost}, err={err_str})"
                                    ));
                                    crash_report::log_error(
                                        "GPU_RECOVERY",
                                        &format!("attempt #{gpu_recoveries}: {err_str}"),
                                    );
                                    if let Ok(mut st) = sh_w.lock() {
                                        st.status.kind = TrayStatusKind::Loading;
                                        st.status.summary =
                                            format!("GPU再接続中 ({gpu_recoveries}/3)...");
                                        st.status.tooltip =
                                            format!("Voice Isolator: GPU再接続中 ({gpu_recoveries}/3)...");
                                    }
                                    for _ in 0..(wait_secs * 10) {
                                        if stop_w.load(Ordering::Relaxed) {
                                            return;
                                        }
                                        thread::sleep(Duration::from_millis(100));
                                    }
                                    let mut on_rec_prog = |msg: &str| {
                                        append_startup_log(&format!("recovery stage: {msg}"));
                                    };
                                    match StreamingIsolatorEngine::new(
                                        &model_path,
                                        &dll_dirs,
                                        cfg_w.block_frames,
                                        cfg_w.lookahead_frames,
                                        cfg_w.crossfade_frames,
                                        use_hp_stream,
                                        use_cuda_graph,
                                        &mut on_rec_prog,
                                    ) {
                                        Ok(new_engine) => {
                                            engine = new_engine;
                                            consecutive_errors = 0;
                                            expected_in_pos = None;
                                            append_startup_log("GPU_RECOVERY succeeded");
                                            if let Ok(mut st) = sh_w.lock() {
                                                st.status.kind = if st.cfg.enabled {
                                                    TrayStatusKind::Wet
                                                } else {
                                                    TrayStatusKind::Bypass
                                                };
                                                st.status.last_error = None;
                                                st.status.summary = "GPU復旧完了".to_string();
                                            }
                                        }
                                        Err(re) => {
                                            let rmsg = format!("{re:#}");
                                            append_startup_log(&format!(
                                                "GPU_RECOVERY failed: {rmsg}"
                                            ));
                                            crash_report::log_error("GPU_RECOVERY_FAIL", &rmsg);
                                        }
                                    }
                                }
                                thread::sleep(Duration::from_millis(20));
                            }
                        }

                        if last_ui_update.elapsed() >= Duration::from_millis(500) {
                            last_ui_update = Instant::now();
                            let stats = br_w.lock().unwrap().take_stats();
                            let in_db = 20.0 * stats.in_peak.max(1e-6).log10();
                            let out_db = 20.0 * stats.out_peak.max(1e-6).log10();
                            let fb_pct = if stats.total_samples > 0 {
                                stats.fallback_samples as f64 / stats.total_samples as f64 * 100.0
                            } else {
                                0.0
                            };
                            let avg_1 = avg_opt(&t1);
                            let avg_2 = avg_opt(&t2);
                            let m1 = avg_1.map(|v| format!("{v:.1}ms")).unwrap_or_else(|| "-".to_string());
                            let m2 = avg_2.map(|v| format!("{v:.1}ms")).unwrap_or_else(|| "-".to_string());
                            let ahead_ms = stats.ahead_samples as f64 / SR as f64 * 1000.0;
                            let summary = format!("1L {m1} | 2L {m2} | ahead {ahead_ms:.0}ms | fb {fb_pct:.1}%");

                            {
                                let mut st = sh_w.lock().unwrap();
                                let kind = if !st.cfg.enabled {
                                    TrayStatusKind::Bypass
                                } else if last_err {
                                    TrayStatusKind::Error
                                } else if fb_pct >= 5.0 || stats.in_fallback {
                                    TrayStatusKind::Fallback
                                } else {
                                    TrayStatusKind::Wet
                                };
                                let display_summary = if st.status.gpu_sleeping && st.cfg.enabled && !last_err {
                                    format!("省電力待機 (GPU 0%) | ahead {ahead_ms:.0}ms")
                                } else {
                                    summary.clone()
                                };
                                st.status.kind = kind;
                                st.status.summary = display_summary.clone();
                                st.status.tooltip = format!("Voice Isolator: {display_summary}");
                                if avg_1.is_some() {
                                    st.status.avg_1l_ms = avg_1;
                                }
                                if avg_2.is_some() {
                                    st.status.avg_2l_ms = avg_2;
                                }
                                st.status.ahead_ms = ahead_ms;
                                st.status.fallback_pct = fb_pct;
                                st.status.wet_mix = stats.wet_mix;
                                st.status.dropped_late = stats.dropped_late_samples;
                                st.status.dropped_in = stats.dropped_input_blocks;
                                if !last_err && st.status.last_error.as_deref().map(|s| s.starts_with("推論")).unwrap_or(false) {
                                    st.status.last_error = None;
                                }
                            }

                            if last_print.elapsed() >= Duration::from_secs(2) {
                                last_print = Instant::now();
                                println!(
                                    "[status] in={in_db:5.1}dB out={out_db:5.1}dB | 1L={m1} 2L={m2} (budget={budget_ms:.0}ms) | mix={:.2} ahead={ahead_ms:.0}ms | fb={fb_pct:.1}% late={} drop_in={}",
                                    stats.wet_mix,
                                    stats.dropped_late_samples,
                                    stats.dropped_input_blocks,
                                );
                                t1.clear();
                                t2.clear();
                            }
                        }
                    }
                    }));
                    if let Err(payload) = res {
                        let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                            (*s).to_string()
                        } else if let Some(s) = payload.downcast_ref::<String>() {
                            s.clone()
                        } else {
                            "unknown panic".to_string()
                        };
                        append_startup_log(&format!("PANIC: {msg}"));
                        if let Ok(mut st) = sh_panic.lock() {
                            st.status.kind = TrayStatusKind::Error;
                            st.status.summary = "内部エラー (panic)".to_string();
                            st.status.tooltip = "Voice Isolator: Internal error".to_string();
                            st.status.last_error = Some(format!(
                                "内部エラーが発生しました: {msg}\n(ログ: {})",
                                startup_log_path().display()
                            ));
                        }
                    }
                })?,
        );
    } else {
        println!("[app] dry-only bypass active");
    }

    println!(
        "[app] Running (SR={}Hz, F={}, delay={:.1}ms, mode={}).",
        SR,
        cfg.block_frames,
        delay_samples as f64 / SR as f64 * 1000.0,
        if cli_mode { "cli" } else { "gui" }
    );

    if cli_mode {
        while !stop.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(200));
            if dry_only {
                let stats = bridge.lock().unwrap().take_stats();
                let in_db = 20.0 * stats.in_peak.max(1e-6).log10();
                let out_db = 20.0 * stats.out_peak.max(1e-6).log10();
                println!("[dry] in={in_db:5.1}dB out={out_db:5.1}dB");
            }
        }
    } else {
        // Start Win32 system tray on a dedicated background thread
        let sh_tray = Arc::clone(&shared);
        let tray_handle = thread::Builder::new()
            .name("tray-ui".to_string())
            .spawn(move || {
                if let Err(e) = run_tray_loop(sh_tray) {
                    eprintln!("[tray] error: {e:#}");
                }
            })?;

        let icon_rgba = include_bytes!("../assets/icon.rgba").to_vec();
        let icon = egui::IconData {
            rgba: icon_rgba,
            width: 64,
            height: 64,
        };
        let options = eframe::NativeOptions {
            viewport: egui::ViewportBuilder::default()
                .with_title("Voice Isolator")
                .with_icon(Arc::new(icon))
                .with_inner_size([860.0, 560.0])
                .with_min_inner_size([720.0, 400.0])
                .with_resizable(false)
                .with_maximize_button(false)
                .with_visible(!start_minimized),
            ..Default::default()
        };
        let sh_gui = Arc::clone(&shared);
        let gui_res = eframe::run_native(
            "Voice Isolator",
            options,
            Box::new(move |cc| Ok(Box::new(VoiceIsolatorApp::new(cc, sh_gui)))),
        );
        stop.store(true, Ordering::SeqCst);
        let _ = tray_handle.join();
        if let Err(e) = gui_res {
            let msg = format!("{e}");
            eprintln!("[gui] error: {msg}");
            crash_report::log_error("GUI", &msg);
            let _ = crash_report::write_crash_report("GUI_ERROR", "main", "main.rs", &msg);
        }
    }

    if let Some(mut ms) = shared.lock().unwrap().monitor_stream.take() {
        ms.stop();
    }
    if let Some(mut s) = shared.lock().unwrap().stream.take() {
        s.stop();
    }
    if let Some(h) = worker_handle {
        let _ = h.join();
    }
    Ok(())
}

fn avg_opt(v: &[f64]) -> Option<f64> {
    if v.is_empty() {
        None
    } else {
        Some(v.iter().sum::<f64>() / v.len() as f64)
    }
}

fn startup_log_path() -> PathBuf {
    let base = std::env::var_os("APPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("voice-isolator-win").join("startup.log")
}

fn cuda_graph_sentinel_path() -> PathBuf {
    let base = std::env::var_os("APPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("voice-isolator-win").join("cuda_graph_pending")
}

static STARTUP_T0: Mutex<Option<Instant>> = Mutex::new(None);

fn reset_startup_log() {
    if let Ok(mut t0) = STARTUP_T0.lock() {
        *t0 = Some(Instant::now());
    }
    let path = startup_log_path();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let gpu_info = probe_gpu_info();
    let header = format!(
        "[startup] begin (v{}, os={}/{})\ngpu={gpu_info}\n",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    let _ = std::fs::write(&path, header);
}

fn probe_gpu_info() -> String {
    let mut cmd = std::process::Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader",
    ]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    match cmd.output() {
        Ok(out) if out.status.success() => {
            let s = String::from_utf8_lossy(&out.stdout).trim().replace('\n', " | ");
            if s.is_empty() {
                "<nvidia-smi empty>".to_string()
            } else {
                s
            }
        }
        Ok(out) => format!("<nvidia-smi exit {}>", out.status),
        Err(e) => format!("<nvidia-smi unavailable: {e}>"),
    }
}

fn append_startup_log(line: &str) {
    use std::io::Write;
    let path = startup_log_path();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let elapsed = STARTUP_T0
        .lock()
        .ok()
        .and_then(|g| *g)
        .map(|t| format!("[+{:.2}s] ", t.elapsed().as_secs_f64()))
        .unwrap_or_default();
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        let _ = writeln!(f, "{elapsed}{line}");
    }
}

fn resolve_model_path(configured: &str) -> PathBuf {
    // Prefer bundled standalone model next to the executable (dist/VoiceIsolator/model/)
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for rel in [
                "model/model_f8_kv16_native.onnx",
                "model/model_f8_fp32w.onnx",
                "model/model_f8.onnx",
            ] {
                let candidate = dir.join(rel);
                if candidate.is_file() {
                    return candidate;
                }
            }
        }
    }
    let p = PathBuf::from(configured);
    if p.is_file() {
        // Automatically prefer native fp16-KV or FP32-weight folded model if present alongside model_f8.onnx
        if p.file_name().and_then(|n| n.to_str()) == Some("model_f8.onnx") {
            let kv16 = p.with_file_name("model_f8_kv16_native.onnx");
            if kv16.is_file() {
                return kv16;
            }
            let fp32w = p.with_file_name("model_f8_fp32w.onnx");
            if fp32w.is_file() {
                return fp32w;
            }
        }
        return p;
    }
    for rel in [
        "model/unrolled/model_f8_kv16_native.onnx",
        "../model/unrolled/model_f8_kv16_native.onnx",
        "model/unrolled/model_f8_fp32w.onnx",
        "../model/unrolled/model_f8_fp32w.onnx",
        "model/unrolled/model_f8.onnx",
        "../model/unrolled/model_f8.onnx",
    ] {
        let alt = PathBuf::from(rel);
        if alt.is_file() {
            return alt;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..5 {
            if let Some(dir) = cur {
                for rel in [
                    "model/unrolled/model_f8_kv16_native.onnx",
                    "model/unrolled/model_f8_fp32w.onnx",
                    "model/unrolled/model_f8.onnx",
                ] {
                    let candidate = dir.join(rel);
                    if candidate.is_file() {
                        return candidate;
                    }
                }
                cur = dir.parent();
            } else {
                break;
            }
        }
    }
    p
}

fn find_runtime_dll_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    // Prefer bundled standalone runtime DLLs next to the executable (dist/VoiceIsolator/runtime/)
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let bundled = dir.join("runtime");
            if bundled.is_dir() {
                let resolved = if let Ok(abs) = std::fs::canonicalize(&bundled) {
                    let s = abs.to_string_lossy();
                    let clean = s.strip_prefix(r"\\?\").unwrap_or(&s);
                    PathBuf::from(clean)
                } else {
                    bundled
                };
                dirs.push(resolved);
            }
        }
    }
    let mut bases = vec![
        PathBuf::from(".venv\\Lib\\site-packages"),
        PathBuf::from("..\\.venv\\Lib\\site-packages"),
    ];
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..5 {
            if let Some(dir) = cur {
                bases.push(dir.join(".venv\\Lib\\site-packages"));
                cur = dir.parent();
            } else {
                break;
            }
        }
    }
    for base in bases {
        for rel in [
            "onnxruntime/capi",
            "nvidia/cu13/bin/x86_64",
            "nvidia/cudnn/bin",
        ] {
            let p = base.join(rel);
            if p.is_dir() {
                let resolved = if let Ok(abs) = std::fs::canonicalize(&p) {
                    let s = abs.to_string_lossy();
                    let clean = s.strip_prefix(r"\\?\").unwrap_or(&s);
                    PathBuf::from(clean)
                } else {
                    p
                };
                if !dirs.contains(&resolved) {
                    dirs.push(resolved);
                }
            }
        }
    }
    dirs
}

#[cfg(windows)]
fn acquire_single_instance_mutex() -> Option<isize> {
    use windows::core::w;
    use windows::Win32::Foundation::{GetLastError, ERROR_ALREADY_EXISTS};
    use windows::Win32::System::Threading::CreateMutexW;
    unsafe {
        let handle = CreateMutexW(None, false, w!("Local\\VoiceIsolatorWinSingleInstance")).ok()?;
        if GetLastError() == ERROR_ALREADY_EXISTS {
            let _ = windows::Win32::Foundation::CloseHandle(handle);
            return None;
        }
        Some(handle.0 as isize)
    }
}

fn is_gpu_lost_error(msg: &str) -> bool {
    let lower = msg.to_lowercase();
    lower.contains("cuda")
        || lower.contains("device")
        || lower.contains("reset")
        || lower.contains("disconnect")
        || lower.contains("launch failure")
        || lower.contains("illegal")
        || lower.contains("cudnn")
}

#[cfg(windows)]
fn handle_existing_instance() -> bool {
    use windows::core::w;
    use windows::Win32::UI::WindowsAndMessaging::{
        FindWindowW, MessageBoxW, SendMessageTimeoutW, SetForegroundWindow, ShowWindow,
        IDYES, MB_ICONWARNING, MB_YESNO, SMTO_ABORTIFHUNG, SW_RESTORE, SW_SHOW, WM_NULL,
    };
    unsafe {
        let main_hwnd = FindWindowW(None, w!("Voice Isolator")).ok();
        let tray_hwnd = FindWindowW(None, w!("VoiceIsolatorWinTrayMsg")).ok();

        let probe_hwnd = main_hwnd
            .filter(|h| !h.0.is_null())
            .or_else(|| tray_hwnd.filter(|h| !h.0.is_null()));

        if let Some(h) = probe_hwnd {
            let mut result: usize = 0;
            let alive = SendMessageTimeoutW(
                h,
                WM_NULL,
                windows::Win32::Foundation::WPARAM(0),
                windows::Win32::Foundation::LPARAM(0),
                SMTO_ABORTIFHUNG,
                1000,
                Some(&mut result),
            )
            .0 != 0;
            if alive {
                if let Some(mh) = main_hwnd.filter(|x| !x.0.is_null()) {
                    let _ = ShowWindow(mh, SW_SHOW);
                    let _ = ShowWindow(mh, SW_RESTORE);
                    let _ = SetForegroundWindow(mh);
                    return true;
                }
            }
        }

        // Existing process holds the mutex but has no responsive window (likely GPU driver reset).
        let choice = MessageBoxW(
            None,
            w!("Voice Isolator の既存プロセスが応答していません。\n（GPU ドライバーリセットや更新の影響の可能性があります）\n\n既存プロセスを終了して再起動しますか？"),
            w!("Voice Isolator"),
            MB_YESNO | MB_ICONWARNING,
        );
        if choice == IDYES {
            let self_pid = std::process::id();
            let mut cmd = std::process::Command::new("powershell.exe");
            cmd.args([
                "-NoProfile",
                "-WindowStyle",
                "Hidden",
                "-Command",
                &format!(
                    "Get-Process voice-isolator-win -ErrorAction SilentlyContinue | Where-Object {{ $_.Id -ne {self_pid} }} | Stop-Process -Force"
                ),
            ]);
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
            let _ = cmd.status();
            return false; // Tell caller to re-acquire mutex and start fresh
        }
        true
    }
}

#[cfg(not(windows))]
fn acquire_single_instance_mutex() -> Option<isize> {
    Some(1)
}

#[cfg(not(windows))]
fn handle_existing_instance() -> bool {
    true
}

#[cfg(windows)]
fn attach_parent_console_if_needed() {
    #[link(name = "kernel32")]
    extern "system" {
        fn AttachConsole(dwProcessId: u32) -> i32;
    }
    unsafe {
        let _ = AttachConsole(u32::MAX); // ATTACH_PARENT_PROCESS
    }
}

#[cfg(not(windows))]
fn attach_parent_console_if_needed() {}
