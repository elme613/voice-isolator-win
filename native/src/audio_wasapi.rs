//! WASAPI shared-mode 48kHz audio engine with MMCSS ("Pro Audio") thread priority.
//!
//! - Enumerates active capture & render devices.
//! - Uses `AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | SRC_DEFAULT_QUALITY` as a safety net while
//!   requesting native 48kHz float32.
//! - Capture thread pushes mono audio into `DryFallbackBridge` and plays out time-aligned
//!   dry/wet samples on the render thread without ever blocking on GPU inference.

use crate::config::AudioParams;
use crate::fallback_bridge::{DryFallbackBridge, HOP, SR};
use anyhow::{anyhow, Result};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;
use windows::core::{PWSTR, PROPVARIANT};
use windows::Win32::Devices::FunctionDiscovery::PKEY_Device_FriendlyName;
use windows::Win32::Media::Audio::{
    eCapture, eConsole, eRender, IAudioCaptureClient, IAudioClient, IAudioRenderClient,
    IMMDevice, IMMDeviceEnumerator, MMDeviceEnumerator, AUDCLNT_SHAREMODE_SHARED,
    AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM, AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
    DEVICE_STATE_ACTIVE, WAVEFORMATEX,
};
const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize, CLSCTX_ALL,
    COINIT_MULTITHREADED, STGM_READ,
};
use windows::Win32::System::Threading::{AvRevertMmThreadCharacteristics, AvSetMmThreadCharacteristicsW};
use windows::core::w;

#[derive(Debug, Clone)]
pub struct AudioDeviceInfo {
    #[allow(dead_code)]
    pub id: String,
    pub name: String,
}

unsafe fn get_device_name(dev: &IMMDevice) -> Result<String> {
    let store = dev.OpenPropertyStore(STGM_READ)?;
    let var: PROPVARIANT = store.GetValue(&PKEY_Device_FriendlyName)?;
    let s = var.to_string();
    Ok(s)
}

unsafe fn get_device_id(dev: &IMMDevice) -> Result<String> {
    let raw: PWSTR = dev.GetId()?;
    let s = raw.to_string()?;
    CoTaskMemFree(Some(raw.0 as *const _));
    Ok(s)
}

pub fn list_devices(is_capture: bool) -> Result<Vec<AudioDeviceInfo>> {
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let enumerator: IMMDeviceEnumerator =
            CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;
        let flow = if is_capture { eCapture } else { eRender };
        let collection = enumerator.EnumAudioEndpoints(flow, DEVICE_STATE_ACTIVE)?;
        let count = collection.GetCount()?;
        let mut out = Vec::with_capacity(count as usize);
        for i in 0..count {
            if let Ok(dev) = collection.Item(i) {
                if let (Ok(id), Ok(name)) = (get_device_id(&dev), get_device_name(&dev)) {
                    out.push(AudioDeviceInfo { id, name });
                }
            }
        }
        CoUninitialize();
        Ok(out)
    }
}

unsafe fn find_device(
    enumerator: &IMMDeviceEnumerator,
    is_capture: bool,
    name_filter: Option<&str>,
) -> Result<(IMMDevice, String)> {
    let flow = if is_capture { eCapture } else { eRender };
    if let Some(target) = name_filter {
        let target_l = target.to_lowercase();
        let collection = enumerator.EnumAudioEndpoints(flow, DEVICE_STATE_ACTIVE)?;
        let count = collection.GetCount()?;
        for i in 0..count {
            let dev = collection.Item(i)?;
            let name = get_device_name(&dev).unwrap_or_default();
            if name.to_lowercase().contains(&target_l) {
                return Ok((dev, name));
            }
        }
    }
    let dev = enumerator.GetDefaultAudioEndpoint(flow, eConsole)?;
    let name = get_device_name(&dev).unwrap_or_else(|_| "Default".to_string());
    Ok((dev, name))
}

fn make_float32_format(channels: u16, sample_rate: u32) -> WAVEFORMATEX {
    let block_align = channels * 4;
    WAVEFORMATEX {
        wFormatTag: WAVE_FORMAT_IEEE_FLOAT as u16,
        nChannels: channels,
        nSamplesPerSec: sample_rate,
        nAvgBytesPerSec: sample_rate * block_align as u32,
        nBlockAlign: block_align,
        wBitsPerSample: 32,
        cbSize: 0,
    }
}

/// Bounded non-blocking buffer feeding an optional monitor (loopback) render device.
/// Always uses `try_lock()` on the producer side so the main mic -> VB-Cable stream
/// can never block or glitch even if the monitor device disconnects or stalls.
pub struct MonitorSink {
    active: AtomicBool,
    buf: Mutex<VecDeque<f32>>,
}

impl MonitorSink {
    pub fn new() -> Self {
        Self {
            active: AtomicBool::new(false),
            buf: Mutex::new(VecDeque::with_capacity(SR / 4)),
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    pub fn set_active(&self, active: bool) {
        self.active.store(active, Ordering::SeqCst);
        if !active {
            if let Ok(mut q) = self.buf.try_lock() {
                q.clear();
            }
        }
    }

    #[inline]
    pub fn push_try(&self, samples: &[f32]) {
        if !self.is_active() || samples.is_empty() {
            return;
        }
        const MAX_SAMPLES: usize = SR / 5; // 200ms max latency cap
        if let Ok(mut q) = self.buf.try_lock() {
            for &s in samples {
                q.push_back(s);
            }
            if q.len() > MAX_SAMPLES {
                let drop_n = q.len() - MAX_SAMPLES;
                q.drain(..drop_n);
            }
        }
    }

    pub fn pop_into(&self, out: &mut [f32]) -> usize {
        if let Ok(mut q) = self.buf.lock() {
            let n = out.len().min(q.len());
            for slot in &mut out[..n] {
                *slot = q.pop_front().unwrap_or(0.0);
            }
            n
        } else {
            0
        }
    }
}

pub struct MonitorStream {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    sink: Arc<MonitorSink>,
}

impl MonitorStream {
    pub fn start(
        sink: Arc<MonitorSink>,
        params: Arc<AudioParams>,
        device_filter: Option<String>,
    ) -> Result<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_t = Arc::clone(&stop);
        let sink_t = Arc::clone(&sink);
        sink.set_active(true);

        let handle = thread::Builder::new()
            .name("wasapi-monitor".to_string())
            .spawn(move || {
                if let Err(e) = run_monitor_loop(stop_t, sink_t, params, device_filter.as_deref()) {
                    eprintln!("[monitor] Stream error: {e:#}");
                }
            })?;

        Ok(Self {
            stop,
            handle: Some(handle),
            sink,
        })
    }

    pub fn stop(&mut self) {
        self.sink.set_active(false);
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for MonitorStream {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run_monitor_loop(
    stop: Arc<AtomicBool>,
    sink: Arc<MonitorSink>,
    params: Arc<AudioParams>,
    device_filter: Option<&str>,
) -> Result<()> {
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let result = (|| -> Result<()> {
            let enumerator: IMMDeviceEnumerator =
                CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;
            let (out_dev, out_name) = find_device(&enumerator, false, device_filter)?;
            println!("[monitor] Output: {out_name}");

            let out_client: IAudioClient = out_dev.Activate(CLSCTX_ALL, None)?;
            let out_fmt = make_float32_format(2, SR as u32);
            let flags = AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
            let buf_duration_100ns = 200_000i64; // 20ms WASAPI ring for lower latency

            out_client
                .Initialize(AUDCLNT_SHAREMODE_SHARED, flags, buf_duration_100ns, 0, &out_fmt, None)
                .map_err(|e| anyhow!("monitor Initialize failed: {e}"))?;

            let out_buf_frames = out_client.GetBufferSize()?;
            let render: IAudioRenderClient = out_client.GetService()?;

            let prime_ptr = render.GetBuffer(out_buf_frames)?;
            std::ptr::write_bytes(prime_ptr, 0, (out_buf_frames as usize) * 2 * 4);
            render.ReleaseBuffer(out_buf_frames, 0)?;

            out_client.Start()?;
            let mut mono_buf = vec![0.0_f32; HOP * 4];

            while !stop.load(Ordering::Relaxed) {
                let padding = out_client.GetCurrentPadding()?;
                let space = out_buf_frames.saturating_sub(padding) as usize;
                if space == 0 {
                    thread::sleep(Duration::from_millis(1));
                    continue;
                }
                if mono_buf.len() < space {
                    mono_buf.resize(space, 0.0);
                }
                let got = sink.pop_into(&mut mono_buf[..space]);
                if got == 0 {
                    thread::sleep(Duration::from_millis(1));
                    continue;
                }
                let vol = params.monitor_volume();
                let out_ptr = render.GetBuffer(got as u32)?;
                let dst = std::slice::from_raw_parts_mut(out_ptr as *mut f32, got * 2);
                for i in 0..got {
                    let s = (mono_buf[i] * vol).clamp(-1.0, 1.0);
                    dst[i * 2] = s;
                    dst[i * 2 + 1] = s;
                }
                render.ReleaseBuffer(got as u32, 0)?;
            }

            let _ = out_client.Stop();
            Ok(())
        })();
        CoUninitialize();
        result
    }
}

pub struct WasapiDuplexStream {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    #[allow(dead_code)]
    pub input_name: String,
    #[allow(dead_code)]
    pub output_name: String,
}

impl WasapiDuplexStream {
    pub fn start(
        bridge: Arc<Mutex<DryFallbackBridge>>,
        params: Arc<AudioParams>,
        monitor_sink: Arc<MonitorSink>,
        input_name_filter: Option<String>,
        output_name_filter: Option<String>,
    ) -> Result<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_t = Arc::clone(&stop);

        // Probe names up front for clean logging / UI
        let (in_name, out_name) = unsafe {
            let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
            let enumerator: IMMDeviceEnumerator =
                CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;
            let (_, in_n) = find_device(&enumerator, true, input_name_filter.as_deref())?;
            let (_, out_n) = find_device(&enumerator, false, output_name_filter.as_deref())?;
            CoUninitialize();
            (in_n, out_n)
        };

        let in_f = input_name_filter.clone();
        let out_f = output_name_filter.clone();
        let handle = thread::Builder::new()
            .name("wasapi-duplex".to_string())
            .spawn(move || {
                if let Err(e) = run_duplex_loop(
                    stop_t,
                    bridge,
                    params,
                    monitor_sink,
                    in_f.as_deref(),
                    out_f.as_deref(),
                ) {
                    eprintln!("[wasapi] Fatal stream error: {e:#}");
                }
            })?;

        Ok(Self {
            stop,
            handle: Some(handle),
            input_name: in_name,
            output_name: out_name,
        })
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for WasapiDuplexStream {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run_duplex_loop(
    stop: Arc<AtomicBool>,
    bridge: Arc<Mutex<DryFallbackBridge>>,
    params: Arc<AudioParams>,
    monitor_sink: Arc<MonitorSink>,
    input_filter: Option<&str>,
    output_filter: Option<&str>,
) -> Result<()> {
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let mut task_idx = 0u32;
        let mmcss = AvSetMmThreadCharacteristicsW(w!("Pro Audio"), &mut task_idx).ok();

        let result = (|| -> Result<()> {
            let enumerator: IMMDeviceEnumerator =
                CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;
            let (in_dev, in_name) = find_device(&enumerator, true, input_filter)?;
            let (out_dev, out_name) = find_device(&enumerator, false, output_filter)?;
            println!("[wasapi] Input:  {in_name}");
            println!("[wasapi] Output: {out_name}");

            let in_client: IAudioClient = in_dev.Activate(CLSCTX_ALL, None)?;
            let out_client: IAudioClient = out_dev.Activate(CLSCTX_ALL, None)?;

            let in_fmt = make_float32_format(2, SR as u32);
            let out_fmt = make_float32_format(2, SR as u32);
            let flags = AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
            let in_buf_duration_100ns = 200_000i64; // 20ms capture ring for low latency
            let out_buf_duration_100ns = 500_000i64; // 50ms render ring to absorb load jitter & clock drift

            in_client
                .Initialize(AUDCLNT_SHAREMODE_SHARED, flags, in_buf_duration_100ns, 0, &in_fmt, None)
                .map_err(|e| anyhow!("input Initialize failed: {e}"))?;
            out_client
                .Initialize(AUDCLNT_SHAREMODE_SHARED, flags, out_buf_duration_100ns, 0, &out_fmt, None)
                .map_err(|e| anyhow!("output Initialize failed: {e}"))?;

            let out_buf_frames = out_client.GetBufferSize()?;
            let capture: IAudioCaptureClient = in_client.GetService()?;
            let render: IAudioRenderClient = out_client.GetService()?;

            // Prime render buffer to HALF capacity (~25ms) so clock drift has symmetric headroom
            // (priming to 100% leaves zero headroom against an ever-so-slightly faster input clock).
            let prime_frames = (out_buf_frames / 2).max(1);
            let prime_ptr = render.GetBuffer(prime_frames)?;
            std::ptr::write_bytes(prime_ptr, 0, (prime_frames as usize) * 2 * 4);
            render.ReleaseBuffer(prime_frames, 0)?;

            in_client.Start()?;
            out_client.Start()?;

            let mut mono_in = vec![0.0_f32; HOP * 4];
            let mut mono_out = vec![0.0_f32; HOP * 4];
            let mut gate_env = 1.0_f32;
            let mut gate_hold = 0usize;
            const GATE_HOLD_SAMPLES: usize = SR / 8; // 125ms hold
            const GATE_ATTACK: f32 = 0.015; // fast open (~1.5ms)
            const GATE_RELEASE: f32 = 0.00025; // smooth close (~80ms)
            let mut comp_env = 0.0_f32;
            const COMP_ATTACK: f32 = 0.0069; // ~3ms attack at 48kHz
            const COMP_RELEASE: f32 = 0.00017; // ~120ms release at 48kHz
            const COMP_KNEE_DB: f32 = 4.0;

            while !stop.load(Ordering::Relaxed) {
                let mut packet_len = capture.GetNextPacketSize()?;
                if packet_len == 0 {
                    thread::sleep(Duration::from_millis(1));
                    continue;
                }

                while packet_len > 0 && !stop.load(Ordering::Relaxed) {
                    let mut data_ptr = std::ptr::null_mut();
                    let mut frames_avail = 0u32;
                    let mut buf_flags = 0u32;
                    capture.GetBuffer(&mut data_ptr, &mut frames_avail, &mut buf_flags, None, None)?;

                    let n = frames_avail as usize;
                    if n > 0 {
                        if mono_in.len() < n {
                            mono_in.resize(n, 0.0);
                            mono_out.resize(n, 0.0);
                        }
                        if (buf_flags & 0x2) != 0 || data_ptr.is_null() {
                            // AUDCLNT_BUFFERFLAGS_SILENT
                            mono_in[..n].fill(0.0);
                        } else {
                            let samples = std::slice::from_raw_parts(data_ptr as *const f32, n * 2);
                            for i in 0..n {
                                mono_in[i] = 0.5 * (samples[i * 2] + samples[i * 2 + 1]);
                            }
                        }
                        capture.ReleaseBuffer(frames_avail)?;

                        // Apply input gain, optional noise gate, and optional soft-knee compressor (lock-free)
                        let gain_db = params.input_gain_db();
                        let gain_lin = 10.0_f32.powf(gain_db / 20.0);
                        let gate_on = params.gate_enabled();
                        let thresh_lin = 10.0_f32.powf(params.gate_threshold_db() / 20.0);
                        let comp_on = params.comp_enabled();
                        let comp_thresh_db = params.comp_threshold_db();
                        let comp_ratio = params.comp_ratio();
                        let comp_slope = 1.0 - 1.0 / comp_ratio.max(1.0);
                        let mut in_peak = 0.0_f32;
                        let mut max_gr_db = 0.0_f32;
                        for s in &mut mono_in[..n] {
                            let gained = (*s * gain_lin).clamp(-2.0, 2.0);
                            let a = gained.abs();
                            if a > in_peak {
                                in_peak = a;
                            }
                            let mut v = if gate_on {
                                if a >= thresh_lin {
                                    gate_hold = GATE_HOLD_SAMPLES;
                                } else if gate_hold > 0 {
                                    gate_hold -= 1;
                                }
                                let target = if gate_hold > 0 { 1.0 } else { 0.0 };
                                let coeff = if target > gate_env { GATE_ATTACK } else { GATE_RELEASE };
                                gate_env += (target - gate_env) * coeff;
                                gained * gate_env
                            } else {
                                gate_env = 1.0;
                                gate_hold = 0;
                                gained
                            };
                            if comp_on {
                                let av = v.abs();
                                let coeff = if av > comp_env { COMP_ATTACK } else { COMP_RELEASE };
                                comp_env += (av - comp_env) * coeff;
                                let env_db = if comp_env > 1e-6 {
                                    20.0 * comp_env.log10()
                                } else {
                                    -120.0
                                };
                                let half_knee = COMP_KNEE_DB * 0.5;
                                let over = env_db - comp_thresh_db;
                                let gr_db = if over <= -half_knee {
                                    0.0
                                } else if over < half_knee {
                                    let x = over + half_knee;
                                    (x * x / (2.0 * COMP_KNEE_DB)) * comp_slope
                                } else {
                                    over * comp_slope
                                };
                                if gr_db > max_gr_db {
                                    max_gr_db = gr_db;
                                }
                                if gr_db > 0.0 {
                                    v *= 10.0_f32.powf(-gr_db / 20.0);
                                }
                            } else {
                                comp_env = 0.0;
                            }
                            *s = v.clamp(-1.0, 1.0);
                        }
                        params.update_in_peak(in_peak.min(1.0));
                        params.set_gate_open(!gate_on || gate_env > 0.15);
                        params.update_comp_gr_db(max_gr_db);

                        // Run non-blocking timestamped bridge (dry/wet crossfade)
                        if let Ok(mut br) = bridge.lock() {
                            br.process_block(&mono_in[..n], &mut mono_out[..n]);
                        } else {
                            mono_out[..n].copy_from_slice(&mono_in[..n]);
                        }

                        // Write stereo output to render buffer & feed optional non-blocking monitor
                        monitor_sink.push_try(&mono_out[..n]);
                        let mut out_peak = 0.0_f32;
                        for &s in &mono_out[..n] {
                            let a = s.abs();
                            if a > out_peak {
                                out_peak = a;
                            }
                        }
                        params.update_out_peak(out_peak);

                        let padding = out_client.GetCurrentPadding()?;
                        let space = out_buf_frames.saturating_sub(padding) as usize;
                        let high_wm = (out_buf_frames as usize) * 3 / 4; // >75% full -> shrink by 1 sample
                        let low_wm = (out_buf_frames as usize) / 4;      // <25% full -> stretch by 1 sample

                        // Soft clock-drift compensation via linear interpolation (+1/-1 sample per packet).
                        // Eliminates audible hard drops when input (e.g. AG06) and virtual output (VB-Cable)
                        // run on slightly different clocks.
                        let target_n = if n >= 2 {
                            let pad_u = padding as usize;
                            if pad_u > high_wm {
                                n - 1
                            } else if pad_u < low_wm && n + 1 <= space {
                                n + 1
                            } else {
                                n
                            }
                        } else {
                            n
                        };
                        let write_n = target_n.min(space);
                        if write_n > 0 {
                            let out_ptr = render.GetBuffer(write_n as u32)?;
                            let dst = std::slice::from_raw_parts_mut(out_ptr as *mut f32, write_n * 2);
                            if write_n == n {
                                for i in 0..write_n {
                                    let s = mono_out[i].clamp(-1.0, 1.0);
                                    dst[i * 2] = s;
                                    dst[i * 2 + 1] = s;
                                }
                            } else {
                                let step = if write_n > 1 {
                                    (n - 1) as f32 / (write_n - 1) as f32
                                } else {
                                    0.0
                                };
                                for i in 0..write_n {
                                    let pos = i as f32 * step;
                                    let idx = (pos as usize).min(n - 1);
                                    let frac = pos - idx as f32;
                                    let next = (idx + 1).min(n - 1);
                                    let s = (mono_out[idx] + (mono_out[next] - mono_out[idx]) * frac)
                                        .clamp(-1.0, 1.0);
                                    dst[i * 2] = s;
                                    dst[i * 2 + 1] = s;
                                }
                            }
                            render.ReleaseBuffer(write_n as u32, 0)?;
                        }
                    } else {
                        capture.ReleaseBuffer(frames_avail)?;
                    }

                    packet_len = capture.GetNextPacketSize()?;
                }
            }

            let _ = in_client.Stop();
            let _ = out_client.Stop();
            Ok(())
        })();

        if let Some(h) = mmcss {
            let _ = AvRevertMmThreadCharacteristics(h);
        }
        CoUninitialize();
        result
    }
}
