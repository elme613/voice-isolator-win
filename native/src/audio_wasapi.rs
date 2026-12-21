//! WASAPI shared-mode 48kHz audio engine with MMCSS ("Pro Audio") thread priority.
//!
//! - Enumerates active capture & render devices.
//! - Uses `AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | SRC_DEFAULT_QUALITY` as a safety net while
//!   requesting native 48kHz float32.
//! - Capture thread pushes mono audio into `DryFallbackBridge` and plays out time-aligned
//!   dry/wet samples on the render thread without ever blocking on GPU inference.

use crate::fallback_bridge::{DryFallbackBridge, HOP, SR};
use anyhow::{anyhow, Result};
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

pub struct WasapiDuplexStream {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    pub input_name: String,
    pub output_name: String,
}

impl WasapiDuplexStream {
    pub fn start(
        bridge: Arc<Mutex<DryFallbackBridge>>,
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
                if let Err(e) = run_duplex_loop(stop_t, bridge, in_f.as_deref(), out_f.as_deref()) {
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
            let buf_duration_100ns = 400_000i64; // 40ms ring inside WASAPI

            in_client
                .Initialize(AUDCLNT_SHAREMODE_SHARED, flags, buf_duration_100ns, 0, &in_fmt, None)
                .map_err(|e| anyhow!("input Initialize failed: {e}"))?;
            out_client
                .Initialize(AUDCLNT_SHAREMODE_SHARED, flags, buf_duration_100ns, 0, &out_fmt, None)
                .map_err(|e| anyhow!("output Initialize failed: {e}"))?;

            let out_buf_frames = out_client.GetBufferSize()?;
            let capture: IAudioCaptureClient = in_client.GetService()?;
            let render: IAudioRenderClient = out_client.GetService()?;

            // Prime render buffer with silence so playback starts glitch-free
            let prime_ptr = render.GetBuffer(out_buf_frames)?;
            std::ptr::write_bytes(prime_ptr, 0, (out_buf_frames as usize) * 2 * 4);
            render.ReleaseBuffer(out_buf_frames, 0)?;

            in_client.Start()?;
            out_client.Start()?;

            let mut mono_in = vec![0.0_f32; HOP * 4];
            let mut mono_out = vec![0.0_f32; HOP * 4];

            while !stop.load(Ordering::Relaxed) {
                let mut packet_len = capture.GetNextPacketSize()?;
                if packet_len == 0 {
                    thread::sleep(Duration::from_millis(2));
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

                        // Run non-blocking timestamped bridge (dry/wet crossfade)
                        if let Ok(mut br) = bridge.lock() {
                            br.process_block(&mono_in[..n], &mut mono_out[..n]);
                        } else {
                            mono_out[..n].copy_from_slice(&mono_in[..n]);
                        }

                        // Write stereo output to render buffer
                        let padding = out_client.GetCurrentPadding()?;
                        let space = out_buf_frames.saturating_sub(padding) as usize;
                        let write_n = n.min(space);
                        if write_n > 0 {
                            let out_ptr = render.GetBuffer(write_n as u32)?;
                            let dst = std::slice::from_raw_parts_mut(out_ptr as *mut f32, write_n * 2);
                            for i in 0..write_n {
                                let s = mono_out[i];
                                dst[i * 2] = s;
                                dst[i * 2 + 1] = s;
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
