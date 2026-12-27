//! Persistent configuration stored in %APPDATA%\voice-isolator-win\config.json
//! plus lock-free atomic audio parameters shared with the WASAPI thread and GUI.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

fn default_gate_threshold_db() -> f32 {
    -45.0
}

fn default_buffer_blocks() -> usize {
    3
}

fn default_monitor_volume() -> f32 {
    0.8
}

fn default_true() -> bool {
    true
}

fn default_comp_threshold_db() -> f32 {
    -18.0
}

fn default_comp_ratio() -> f32 {
    4.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    pub input_device_name: Option<String>,
    pub output_device_name: Option<String>,
    pub model_path: String,
    pub block_frames: usize,
    pub lookahead_frames: usize,
    pub enabled: bool,
    pub high_priority_cuda_stream: bool,
    #[serde(default)]
    pub input_gain_db: f32,
    #[serde(default)]
    pub comp_enabled: bool,
    #[serde(default = "default_comp_threshold_db")]
    pub comp_threshold_db: f32,
    #[serde(default = "default_comp_ratio")]
    pub comp_ratio: f32,
    #[serde(default)]
    pub gate_enabled: bool,
    #[serde(default = "default_gate_threshold_db")]
    pub gate_threshold_db: f32,
    #[serde(default = "default_buffer_blocks")]
    pub buffer_blocks: usize,
    #[serde(default)]
    pub monitor_enabled: bool,
    #[serde(default)]
    pub monitor_device_name: Option<String>,
    #[serde(default = "default_monitor_volume")]
    pub monitor_volume: f32,
    /// Crossfade overlap frames at KV reset: 0 = 1-lane (low VRAM), 40 = 2-lane 0.4s, 80 = 2-lane 0.8s.
    #[serde(default)]
    pub crossfade_frames: usize,
    /// Enable CUDA Graph capture (auto-disabled if a previous launch hangs during warmup).
    #[serde(default = "default_true")]
    pub cuda_graph: bool,
    /// Automatically check GitHub Releases every hour and install updates when available.
    #[serde(default = "default_true")]
    pub auto_update: bool,
    /// Skip GPU inference during verified silence / non-speech to drop idle GPU usage to ~0%.
    #[serde(default = "default_true")]
    pub idle_sleep: bool,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            input_device_name: Some("Line (AG06/AG03)".to_string()),
            output_device_name: None,
            model_path: "../model/unrolled/model_f8.onnx".to_string(),
            block_frames: 8,
            lookahead_frames: 2,
            enabled: true,
            high_priority_cuda_stream: true,
            input_gain_db: 0.0,
            comp_enabled: false,
            comp_threshold_db: default_comp_threshold_db(),
            comp_ratio: default_comp_ratio(),
            gate_enabled: false,
            gate_threshold_db: default_gate_threshold_db(),
            buffer_blocks: default_buffer_blocks(),
            monitor_enabled: false,
            monitor_device_name: None,
            monitor_volume: default_monitor_volume(),
            crossfade_frames: 0,
            cuda_graph: true,
            auto_update: true,
            idle_sleep: true,
        }
    }
}

/// Lock-free parameters & live peak meters shared between the audio thread and UI.
pub struct AudioParams {
    input_gain_db_bits: AtomicU32,
    comp_enabled: AtomicBool,
    comp_threshold_db_bits: AtomicU32,
    comp_ratio_bits: AtomicU32,
    live_comp_gr_db_bits: AtomicU32,
    gate_enabled: AtomicBool,
    gate_threshold_db_bits: AtomicU32,
    live_in_peak_bits: AtomicU32,
    live_out_peak_bits: AtomicU32,
    gate_open: AtomicBool,
    monitor_volume_bits: AtomicU32,
}

impl AudioParams {
    pub fn from_config(cfg: &AppConfig) -> Self {
        Self {
            input_gain_db_bits: AtomicU32::new(cfg.input_gain_db.clamp(-18.0, 18.0).to_bits()),
            comp_enabled: AtomicBool::new(cfg.comp_enabled),
            comp_threshold_db_bits: AtomicU32::new(
                cfg.comp_threshold_db.clamp(-40.0, -3.0).to_bits(),
            ),
            comp_ratio_bits: AtomicU32::new(cfg.comp_ratio.clamp(1.5, 10.0).to_bits()),
            live_comp_gr_db_bits: AtomicU32::new(0.0_f32.to_bits()),
            gate_enabled: AtomicBool::new(cfg.gate_enabled),
            gate_threshold_db_bits: AtomicU32::new(
                cfg.gate_threshold_db.clamp(-60.0, -12.0).to_bits(),
            ),
            live_in_peak_bits: AtomicU32::new(0.0_f32.to_bits()),
            live_out_peak_bits: AtomicU32::new(0.0_f32.to_bits()),
            gate_open: AtomicBool::new(true),
            monitor_volume_bits: AtomicU32::new(cfg.monitor_volume.clamp(0.0, 1.5).to_bits()),
        }
    }

    #[inline]
    pub fn comp_enabled(&self) -> bool {
        self.comp_enabled.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn set_comp_enabled(&self, enabled: bool) {
        self.comp_enabled.store(enabled, Ordering::Relaxed);
    }

    #[inline]
    pub fn comp_threshold_db(&self) -> f32 {
        f32::from_bits(self.comp_threshold_db_bits.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn set_comp_threshold_db(&self, db: f32) {
        self.comp_threshold_db_bits
            .store(db.clamp(-40.0, -3.0).to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub fn comp_ratio(&self) -> f32 {
        f32::from_bits(self.comp_ratio_bits.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn set_comp_ratio(&self, ratio: f32) {
        self.comp_ratio_bits
            .store(ratio.clamp(1.5, 10.0).to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub fn update_comp_gr_db(&self, gr_db: f32) {
        atomic_max_f32(&self.live_comp_gr_db_bits, gr_db);
    }

    #[inline]
    pub fn take_comp_gr_db(&self) -> f32 {
        f32::from_bits(
            self.live_comp_gr_db_bits
                .swap(0.0_f32.to_bits(), Ordering::Relaxed),
        )
    }

    #[inline]
    pub fn monitor_volume(&self) -> f32 {
        f32::from_bits(self.monitor_volume_bits.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn set_monitor_volume(&self, vol: f32) {
        self.monitor_volume_bits
            .store(vol.clamp(0.0, 1.5).to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub fn input_gain_db(&self) -> f32 {
        f32::from_bits(self.input_gain_db_bits.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn set_input_gain_db(&self, db: f32) {
        self.input_gain_db_bits
            .store(db.clamp(-18.0, 18.0).to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub fn gate_enabled(&self) -> bool {
        self.gate_enabled.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn set_gate_enabled(&self, enabled: bool) {
        self.gate_enabled.store(enabled, Ordering::Relaxed);
    }

    #[inline]
    pub fn gate_threshold_db(&self) -> f32 {
        f32::from_bits(self.gate_threshold_db_bits.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn set_gate_threshold_db(&self, db: f32) {
        self.gate_threshold_db_bits
            .store(db.clamp(-60.0, -12.0).to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub fn gate_open(&self) -> bool {
        self.gate_open.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn set_gate_open(&self, open: bool) {
        self.gate_open.store(open, Ordering::Relaxed);
    }

    #[inline]
    pub fn update_in_peak(&self, peak: f32) {
        atomic_max_f32(&self.live_in_peak_bits, peak);
    }

    #[inline]
    pub fn update_out_peak(&self, peak: f32) {
        atomic_max_f32(&self.live_out_peak_bits, peak);
    }

    #[inline]
    pub fn take_peaks(&self) -> (f32, f32) {
        let i = f32::from_bits(self.live_in_peak_bits.swap(0.0_f32.to_bits(), Ordering::Relaxed));
        let o = f32::from_bits(
            self.live_out_peak_bits
                .swap(0.0_f32.to_bits(), Ordering::Relaxed),
        );
        (i, o)
    }
}

#[inline]
fn atomic_max_f32(target: &AtomicU32, val: f32) {
    let mut cur_bits = target.load(Ordering::Relaxed);
    loop {
        let cur = f32::from_bits(cur_bits);
        if val <= cur {
            return;
        }
        match target.compare_exchange_weak(
            cur_bits,
            val.to_bits(),
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => return,
            Err(next) => cur_bits = next,
        }
    }
}

impl AppConfig {
    pub fn config_path() -> PathBuf {
        let base = std::env::var("APPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("."));
        base.join("voice-isolator-win").join("config.json")
    }

    pub fn load() -> Self {
        let path = Self::config_path();
        if let Ok(text) = fs::read_to_string(&path) {
            if let Ok(cfg) = serde_json::from_str(&text) {
                return cfg;
            }
        }
        Self::default()
    }

    pub fn save(&self) -> Result<()> {
        let path = Self::config_path();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let text = serde_json::to_string_pretty(self)?;
        fs::write(path, text)?;
        Ok(())
    }
}

#[cfg(windows)]
const RUN_KEY: &str = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run";
#[cfg(windows)]
const RUN_VALUE: &str = "VoiceIsolatorWin";
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[cfg(windows)]
pub fn is_autostart_enabled() -> bool {
    use std::os::windows::process::CommandExt;
    std::process::Command::new("reg")
        .args(["query", RUN_KEY, "/v", RUN_VALUE])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

#[cfg(windows)]
pub fn set_autostart_enabled(enabled: bool) -> Result<()> {
    use std::os::windows::process::CommandExt;
    if enabled {
        let exe = std::env::current_exe()?;
        let cmd = format!("\"{}\" --minimized", exe.display());
        let status = std::process::Command::new("reg")
            .args(["add", RUN_KEY, "/v", RUN_VALUE, "/t", "REG_SZ", "/d", &cmd, "/f"])
            .creation_flags(CREATE_NO_WINDOW)
            .status()?;
        if !status.success() {
            anyhow::bail!("reg add failed with status {status}");
        }
    } else {
        let _ = std::process::Command::new("reg")
            .args(["delete", RUN_KEY, "/v", RUN_VALUE, "/f"])
            .creation_flags(CREATE_NO_WINDOW)
            .status();
    }
    Ok(())
}

#[cfg(not(windows))]
pub fn is_autostart_enabled() -> bool {
    false
}

#[cfg(not(windows))]
pub fn set_autostart_enabled(_enabled: bool) -> Result<()> {
    Ok(())
}
