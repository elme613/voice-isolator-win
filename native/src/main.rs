//! Native Windows voice isolator using Rust + ONNX Runtime (CUDA Graph + high-priority stream)
//! + WASAPI (Pro Audio MMCSS) + timestamped 30ms dry fallback + Win32 tray UI.

mod audio_wasapi;
mod config;
mod cuda_stream;
mod fallback_bridge;
mod ort_engine;
mod stft;
mod tray_ui;

use anyhow::Result;
use audio_wasapi::{list_devices, WasapiDuplexStream};
use config::AppConfig;
use fallback_bridge::{DryFallbackBridge, HOP, N_FFT, SR};
use ort_engine::StreamingIsolatorEngine;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use tray_ui::{run_tray_loop, TrayShared, TrayStatusKind, UiStatus};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--list-devices") {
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
    let delay_samples = N_FFT + HOP * cfg.lookahead_frames + block_samples * 3;
    let bridge = Arc::new(Mutex::new(DryFallbackBridge::new(
        block_samples,
        delay_samples,
        HOP * 3,
    )));
    if dry_only || !cfg.enabled {
        bridge.lock().unwrap().dry_mode = true;
    }

    let stop = Arc::new(AtomicBool::new(false));
    let stream = WasapiDuplexStream::start(
        Arc::clone(&bridge),
        cfg.input_device_name.clone(),
        cfg.output_device_name.clone(),
    )?;

    let shared = Arc::new(Mutex::new(TrayShared {
        cfg: cfg.clone(),
        bridge: Arc::clone(&bridge),
        stream: Some(stream),
        stop: Arc::clone(&stop),
        status: UiStatus::default(),
    }));

    let mut worker_handle = None;
    if !dry_only {
        let model_path = resolve_model_path(&cfg.model_path);
        let dll_dirs = find_runtime_dll_dirs();
        println!("[app] Model: {}", model_path.display());

        let mut engine = StreamingIsolatorEngine::new(
            &model_path,
            &dll_dirs,
            cfg.block_frames,
            cfg.lookahead_frames,
            cfg.high_priority_cuda_stream,
        )?;

        let br_w = Arc::clone(&bridge);
        let sh_w = Arc::clone(&shared);
        let stop_w = Arc::clone(&stop);
        let budget_ms = cfg.block_frames as f64 * 10.0;
        worker_handle = Some(
            thread::Builder::new()
                .name("gpu-worker".to_string())
                .spawn(move || {
                    let mut stream_offset = 0i64;
                    let mut expected_in_pos: Option<i64> = None;
                    let mut t1 = Vec::<f64>::new();
                    let mut t2 = Vec::<f64>::new();
                    let mut last_print = Instant::now();
                    let mut last_err = false;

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

                        match engine.push_block(&block.samples) {
                            Ok((wet, out_start_local, is_two, dt_ms)) => {
                                last_err = false;
                                if let Ok(br) = br_w.lock() {
                                    br.push_wet(out_start_local + stream_offset, &wet);
                                }
                                if dt_ms > 0.0 {
                                    if is_two {
                                        t2.push(dt_ms);
                                    } else {
                                        t1.push(dt_ms);
                                    }
                                }
                            }
                            Err(e) => {
                                last_err = true;
                                eprintln!("[worker] inference error (staying on dry fallback): {e:#}");
                                thread::sleep(Duration::from_millis(20));
                            }
                        }

                        if last_print.elapsed() >= Duration::from_secs(2) {
                            last_print = Instant::now();
                            let stats = br_w.lock().unwrap().take_stats();
                            let in_db = 20.0 * stats.in_peak.max(1e-6).log10();
                            let out_db = 20.0 * stats.out_peak.max(1e-6).log10();
                            let fb_pct = if stats.total_samples > 0 {
                                stats.fallback_samples as f64 / stats.total_samples as f64 * 100.0
                            } else {
                                0.0
                            };
                            let m1 = avg_str(&t1);
                            let m2 = avg_str(&t2);
                            t1.clear();
                            t2.clear();
                            let summary = format!(
                                "1L {m1} | 2L {m2} | ahead {:.0}ms | fb {fb_pct:.1}%",
                                stats.ahead_samples as f64 / SR as f64 * 1000.0
                            );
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
                            st.status = UiStatus {
                                kind,
                                summary: summary.clone(),
                                tooltip: format!("Voice Isolator: {summary}"),
                            };
                            println!(
                                "[status] in={in_db:5.1}dB out={out_db:5.1}dB | 1L={m1} 2L={m2} (budget={budget_ms:.0}ms) | mix={:.2} ahead={:.0}ms | fb={fb_pct:.1}% late={} drop_in={}",
                                stats.wet_mix,
                                stats.ahead_samples as f64 / SR as f64 * 1000.0,
                                stats.dropped_late_samples,
                                stats.dropped_input_blocks,
                            );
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
        if cli_mode { "cli" } else { "tray" }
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
        run_tray_loop(Arc::clone(&shared))?;
        stop.store(true, Ordering::SeqCst);
    }

    if let Some(mut s) = shared.lock().unwrap().stream.take() {
        s.stop();
    }
    if let Some(h) = worker_handle {
        let _ = h.join();
    }
    Ok(())
}

fn avg_str(v: &[f64]) -> String {
    if v.is_empty() {
        "-".to_string()
    } else {
        let m: f64 = v.iter().sum::<f64>() / v.len() as f64;
        format!("{m:.1}ms")
    }
}

fn resolve_model_path(configured: &str) -> PathBuf {
    let p = PathBuf::from(configured);
    if p.is_file() {
        return p;
    }
    let alt = PathBuf::from("model/unrolled/model_f8.onnx");
    if alt.is_file() {
        return alt;
    }
    p
}

fn find_runtime_dll_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let bases = [
        PathBuf::from("..\\.venv\\Lib\\site-packages"),
        PathBuf::from(".venv\\Lib\\site-packages"),
    ];
    for base in bases {
        for rel in [
            "onnxruntime/capi",
            "nvidia/cu13/bin/x86_64",
            "nvidia/cudnn/bin",
        ] {
            let p = base.join(rel);
            if p.is_dir() {
                if let Ok(abs) = std::fs::canonicalize(&p) {
                    let s = abs.to_string_lossy();
                    let clean = s.strip_prefix(r"\\?\").unwrap_or(&s);
                    dirs.push(PathBuf::from(clean));
                } else {
                    dirs.push(p);
                }
            }
        }
    }
    dirs
}
