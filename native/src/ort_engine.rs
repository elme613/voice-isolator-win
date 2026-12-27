//! Streaming 48kHz voice isolator engine using `ort` 2.0 (CUDA Graph + high-priority CUDA stream).
//!
//! Mirrors the verified Python `StreamingIsolatorEngine`:
//! - Unrolled `model_f8.onnx` (Scan unrolled, 46-input Concat split, Range constant-folded)
//! - `use_tf32 = false`, `enable_cuda_graph = true`
//! - High-priority non-blocking CUDA stream via `cudaStreamCreateWithPriority`
//! - 4 distinct `gpu_graph_id`s ("0".."3") for 2 lanes x ping-pong 2 zero-copy execution
//! - Exact STFT/ISTFT + 600-frame window / 200-frame 2-lane crossfade

use crate::cuda_stream::HighPriorityCudaStream;
use crate::stft::{StftProcessor, BINS, HALF, HOP, N_FFT};
use anyhow::{bail, Context, Result};
use ort::ep;
use ort::memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{IoBinding, RunOptions, Session};
use ort::value::{Tensor, TensorElementType};
use rustfft::num_complex::Complex32;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;
use windows::core::PCWSTR;
use windows::Win32::System::LibraryLoader::AddDllDirectory;

const BANDS: usize = 46;
const HEADS: usize = 8;
const HEAD_DIM: usize = 64;
const INNER: usize = 1024;
const D_STATE: usize = 16;
const D_CONV: usize = 3;
const ATTENTION_BLOCKS: usize = 4;
const MAMBA_BLOCKS: usize = 3;
const CAPACITY: usize = 800;            // 8.00s (matches model KV cache)
const SILENCE_RESET_START: usize = 400; // >= 4.00s: reset early during a quiet pause so forced resets are rare
const SILENCE_RMS_THRESH: f32 = 0.008;  // ~ -42 dBFS
const LOOKAHEADS: [usize; 3] = [0, 2, 4];

// Idle GPU sleep (VAD-assisted silence skip) parameters:
// - Entering sleep is gated by AI-verified wet output silence (so constant fans/hum still sleep).
// - Waking up is triggered immediately on the same 80ms block by voice-band or broadband energy
//   rising above the learned ambient noise floor (zero clipped speech onset).
const SLEEP_WET_RMS_THRESH: f32 = 0.0020; // ~ -54 dBFS on AI-isolated output
const SLEEP_HANGOVER_BLOCKS: u32 = 10;    // 10 * 80ms = 800ms continuous AI-verified silence
const WAKE_ABS_RMS_THRESH: f32 = 0.0022;  // ~ -53 dBFS floor so soft whispers always wake
const WAKE_PEAK_THRESH: f32 = 0.0080;     // ~ -42 dBFS transient/plosive wake
const WAKE_SNR_MULT: f32 = 1.6;           // +4 dB above learned ambient noise floor
const VOICE_BIN_LO: usize = 13;           // ~ 305 Hz at 48 kHz / 2048 FFT
const VOICE_BIN_HI: usize = 146;          // ~ 3420 Hz at 48 kHz / 2048 FFT
const SLEEP_FADE_SAMPLES: usize = 480;    // 10 ms smooth fade-out / fade-in

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResetKind {
    None,
    Silence,
    Forced,
}

impl ResetKind {
    pub fn as_u8(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Silence => 1,
            Self::Forced => 2,
        }
    }
}

#[derive(Debug, Clone)]
pub struct BlockOutput {
    pub samples: Vec<f32>,
    pub out_start_sample: i64,
    pub is_two_lane: bool,
    pub infer_ms: f64,
    pub reset_kind: ResetKind,
    pub kv_age_sec: f32,
    pub sleeping: bool,
}

enum KvTensor {
    F32(Tensor<f32>),
    F16(Tensor<half::f16>),
}

impl KvTensor {
    fn new_cuda(cuda_alloc: &Allocator, shape: [usize; 4], is_f16: bool) -> Result<Self> {
        if is_f16 {
            Ok(Self::F16(Tensor::<half::f16>::new(cuda_alloc, shape)?))
        } else {
            Ok(Self::F32(Tensor::<f32>::new(cuda_alloc, shape)?))
        }
    }

    fn zero_async(&mut self, stream: &HighPriorityCudaStream) -> Result<()> {
        let elems = BANDS * HEADS * CAPACITY * HEAD_DIM;
        match self {
            Self::F32(t) => unsafe {
                stream.memset_zero_async(t.data_ptr_mut() as *mut c_void, elems * std::mem::size_of::<f32>())?;
            },
            Self::F16(t) => unsafe {
                stream.memset_zero_async(t.data_ptr_mut() as *mut c_void, elems * std::mem::size_of::<half::f16>())?;
            },
        }
        Ok(())
    }

    fn bind_input(&self, b: &mut IoBinding, name: impl Into<String>) -> Result<()> {
        match self {
            Self::F32(t) => b.bind_input(name, t)?,
            Self::F16(t) => b.bind_input(name, t)?,
        }
        Ok(())
    }

    fn bind_output(&mut self, b: &mut IoBinding, name: impl Into<String>) -> Result<()> {
        match self {
            Self::F32(t) => b.bind_output(name, t)?,
            Self::F16(t) => b.bind_output(name, t)?,
        }
        Ok(())
    }
}

type AttnState = [(KvTensor, KvTensor); ATTENTION_BLOCKS];
type MambaState = [(Tensor<f32>, Tensor<f32>); MAMBA_BLOCKS];

struct PingPongLane {
    frames: usize,
    parity: usize,
    // Attention KV cache is bound in-place to BOTH past_* and present_* (cuts KV VRAM in half
    // and avoids full cache copies per layer with bit-exact output under ORT ScatterElements).
    attn: AttnState,
    // Mamba states are tiny (~10MB/buf) and remain ping-ponged for safety.
    mamba: [MambaState; 2],
    bindings: [IoBinding; 2],
    run_opts: [RunOptions; 2],
}

impl PingPongLane {
    fn new(
        session: &Session,
        cuda_alloc: &Allocator,
        lane_id: usize,
        is_kv_f16: bool,
        spec_val: &Tensor<f32>,
        la_val: &Tensor<i64>,
        pl_val: &Tensor<i64>,
        raw_val: &mut Tensor<f32>,
        stream: Option<&HighPriorityCudaStream>,
    ) -> Result<Self> {
        let mut attn = alloc_attn_state(cuda_alloc, is_kv_f16, stream)?;
        let mut m0 = alloc_mamba_state(cuda_alloc, stream)?;
        let mut m1 = alloc_mamba_state(cuda_alloc, stream)?;
        let b0 = make_binding(session, spec_val, la_val, pl_val, raw_val, &mut attn, &m0, &mut m1)?;
        let b1 = make_binding(session, spec_val, la_val, pl_val, raw_val, &mut attn, &m1, &mut m0)?;

        let mut ro0 = RunOptions::new()?;
        ro0.set("gpu_graph_id", (lane_id * 2).to_string())?;
        let mut ro1 = RunOptions::new()?;
        ro1.set("gpu_graph_id", (lane_id * 2 + 1).to_string())?;

        Ok(Self {
            frames: 0,
            parity: 0,
            attn,
            mamba: [m0, m1],
            bindings: [b0, b1],
            run_opts: [ro0, ro1],
        })
    }

    fn zero_all_states(&mut self, stream: &HighPriorityCudaStream) -> Result<()> {
        let conv_bytes = BANDS * INNER * D_CONV * std::mem::size_of::<f32>();
        let ssm_bytes = BANDS * INNER * D_STATE * std::mem::size_of::<f32>();
        for (k, v) in &mut self.attn {
            k.zero_async(stream)?;
            v.zero_async(stream)?;
        }
        for m in &mut self.mamba {
            for (c, s) in m {
                unsafe {
                    stream.memset_zero_async(c.data_ptr_mut() as *mut c_void, conv_bytes)?;
                    stream.memset_zero_async(s.data_ptr_mut() as *mut c_void, ssm_bytes)?;
                }
            }
        }
        stream.synchronize()?;
        self.frames = 0;
        self.parity = 0;
        Ok(())
    }

    fn copy_mamba_from(&mut self, other: &PingPongLane, stream: &HighPriorityCudaStream) -> Result<()> {
        let conv_bytes = BANDS * INNER * D_CONV * std::mem::size_of::<f32>();
        let ssm_bytes = BANDS * INNER * D_STATE * std::mem::size_of::<f32>();

        let src = &other.mamba[other.parity];
        let dst = &mut self.mamba[self.parity];
        for j in 0..MAMBA_BLOCKS {
            unsafe {
                stream.copy_d2d_async(
                    dst[j].0.data_ptr_mut() as *mut c_void,
                    src[j].0.data_ptr() as *const c_void,
                    conv_bytes,
                )?;
                stream.copy_d2d_async(
                    dst[j].1.data_ptr_mut() as *mut c_void,
                    src[j].1.data_ptr() as *const c_void,
                    ssm_bytes,
                )?;
            }
        }
        stream.synchronize()?;
        self.frames = 0;
        Ok(())
    }
}

fn alloc_attn_state(
    cuda_alloc: &Allocator,
    is_kv_f16: bool,
    stream: Option<&HighPriorityCudaStream>,
) -> Result<AttnState> {
    let attn_shape = [BANDS, HEADS, CAPACITY, HEAD_DIM];

    let mk_attn = || -> Result<(KvTensor, KvTensor)> {
        let mut k = KvTensor::new_cuda(cuda_alloc, attn_shape, is_kv_f16)?;
        let mut v = KvTensor::new_cuda(cuda_alloc, attn_shape, is_kv_f16)?;
        if let Some(st) = stream {
            k.zero_async(st)?;
            v.zero_async(st)?;
        }
        Ok((k, v))
    };

    Ok([mk_attn()?, mk_attn()?, mk_attn()?, mk_attn()?])
}

fn alloc_mamba_state(
    cuda_alloc: &Allocator,
    stream: Option<&HighPriorityCudaStream>,
) -> Result<MambaState> {
    let conv_shape = [BANDS, INNER, D_CONV];
    let ssm_shape = [BANDS, INNER, D_STATE];
    let conv_bytes = BANDS * INNER * D_CONV * std::mem::size_of::<f32>();
    let ssm_bytes = BANDS * INNER * D_STATE * std::mem::size_of::<f32>();

    let mk_mamba = || -> Result<(Tensor<f32>, Tensor<f32>)> {
        let mut c = Tensor::<f32>::new(cuda_alloc, conv_shape)?;
        let mut s = Tensor::<f32>::new(cuda_alloc, ssm_shape)?;
        if let Some(st) = stream {
            unsafe {
                st.memset_zero_async(c.data_ptr_mut() as *mut c_void, conv_bytes)?;
                st.memset_zero_async(s.data_ptr_mut() as *mut c_void, ssm_bytes)?;
            }
        }
        Ok((c, s))
    };

    Ok([mk_mamba()?, mk_mamba()?, mk_mamba()?])
}

fn make_binding(
    session: &Session,
    spec_val: &Tensor<f32>,
    la_val: &Tensor<i64>,
    pl_val: &Tensor<i64>,
    raw_val: &mut Tensor<f32>,
    attn: &mut AttnState,
    src_mamba: &MambaState,
    dst_mamba: &mut MambaState,
) -> Result<IoBinding> {
    let mut b = session.create_binding()?;
    b.bind_input("spec", spec_val)?;
    b.bind_input("lookahead_index", la_val)?;
    b.bind_input("past_len", pl_val)?;
    for i in 0..ATTENTION_BLOCKS {
        attn[i].0.bind_input(&mut b, format!("past_key.{i}"))?;
        attn[i].1.bind_input(&mut b, format!("past_value.{i}"))?;
    }
    for j in 0..MAMBA_BLOCKS {
        b.bind_input(format!("conv_state.{j}"), &src_mamba[j].0)?;
        b.bind_input(format!("ssm_state.{j}"), &src_mamba[j].1)?;
    }
    b.bind_output("raw", &mut *raw_val)?;
    for i in 0..ATTENTION_BLOCKS {
        attn[i].0.bind_output(&mut b, format!("present_key.{i}"))?;
        attn[i].1.bind_output(&mut b, format!("present_value.{i}"))?;
    }
    for j in 0..MAMBA_BLOCKS {
        b.bind_output(format!("conv_state_out.{j}"), &mut dst_mamba[j].0)?;
        b.bind_output(format!("ssm_state_out.{j}"), &mut dst_mamba[j].1)?;
    }
    Ok(b)
}

pub struct StreamingIsolatorEngine {
    // Field drop order matters: session & tensors MUST drop before cuda_stream!
    session: Session,
    spec_cpu: Vec<f32>,
    spec_dev: Tensor<f32>,
    #[allow(dead_code)]
    la_dev: Tensor<i64>,
    pl_dev: Tensor<i64>,
    raw_dev: Tensor<f32>,
    raw_cpu: Vec<f32>,
    lanes: Vec<PingPongLane>,
    cuda_stream: HighPriorityCudaStream,

    block_frames: usize,
    lookahead: usize,
    crossfade_frames: usize,
    active_idx: usize,
    second_idx: usize,
    second_active: bool,
    cf_progress: usize,

    // Streaming STFT / ISTFT state
    stft: StftProcessor,
    audio: Vec<f32>,
    audio_base: usize,
    frames: usize,
    emitted: usize,
    raw_buf: VecDeque<Vec<f32>>, // each [BINS * 4]
    spec_buf: VecDeque<[Complex32; BINS]>,
    pending_base: usize,
    ola: Vec<f32>,
    env: Vec<f32>,
    ola_base: usize,
    released: usize,
    tmp_frame: [f32; N_FFT],
    tmp_spec: [Complex32; BINS],
    tmp_syn: [f32; N_FFT],

    // Idle GPU sleep state
    sleeping: bool,
    quiet_wet_blocks: u32,
    ambient_voice_rms: f32,
    ambient_dry_rms: f32,
}

impl StreamingIsolatorEngine {
    pub fn new(
        model_path: &Path,
        dll_dirs: &[PathBuf],
        block_frames: usize,
        lookahead_frames: usize,
        crossfade_frames: usize,
        high_priority_stream: bool,
        enable_cuda_graph: bool,
        on_progress: &mut dyn FnMut(&str),
    ) -> Result<Self> {
        let la_idx = LOOKAHEADS
            .iter()
            .position(|&x| x == lookahead_frames)
            .context("lookahead_frames must be 0, 2, or 4")?;
        if crossfade_frames > 0 && crossfade_frames % block_frames != 0 {
            bail!("crossfade_frames must be 0 or divisible by block_frames");
        }
        if crossfade_frames >= CAPACITY {
            bail!("crossfade_frames must be smaller than CAPACITY ({CAPACITY})");
        }

        on_progress("DLL / ORT 初期化中...");
        // Initialize DLL search paths and ORT environment once per process so hot-reloading
        // the engine (e.g., switching 1-lane <-> 2-lane) works reliably.
        static ORT_ENV: OnceLock<ort::environment::Environment> = OnceLock::new();
        let env = if let Some(existing) = ORT_ENV.get() {
            existing.clone()
        } else {
            let mut path_env = std::env::var("PATH").unwrap_or_default();
            for d in dll_dirs {
                let s = d.to_string_lossy();
                path_env = format!("{s};{path_env}");
                let wide: Vec<u16> = s.encode_utf16().chain(std::iter::once(0)).collect();
                unsafe {
                    let _ = AddDllDirectory(PCWSTR(wide.as_ptr()));
                }
            }
            std::env::set_var("PATH", path_env);

            let ort_dll = dll_dirs
                .iter()
                .map(|d| d.join("onnxruntime.dll"))
                .find(|p| p.is_file())
                .context("Could not find onnxruntime.dll in dll_dirs")?;
            let built = ort::init_from(&ort_dll)
                .context("ort::init_from failed")?
                .build()
                .map_err(|e| anyhow::anyhow!("ort env build failed: {e}"))?;
            let _ = ORT_ENV.set(built.clone());
            built
        };

        on_progress("CUDA Stream 作成中...");
        let cuda_stream = HighPriorityCudaStream::new(dll_dirs)
            .context("Failed to create high-priority CUDA stream")?;
        println!(
            "[engine] CUDA stream priority={} (range {}..{})",
            cuda_stream.priority, cuda_stream.least_priority, cuda_stream.greatest_priority
        );

        let mut cuda_ep = ep::CUDA::default()
            .with_tf32(true)
            .with_conv_algorithm_search(ep::cuda::ConvAlgorithmSearch::Exhaustive)
            .with_cuda_graph(enable_cuda_graph);
        if high_priority_stream {
            cuda_ep = unsafe { cuda_ep.with_compute_stream(cuda_stream.raw_ptr() as *mut ()) };
        }

        on_progress("モデル読込中...");
        let t0 = Instant::now();
        let mut session = Session::builder(&env)
            .map_err(|e| anyhow::anyhow!("Session::builder failed: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("with_optimization_level failed: {e}"))?
            .with_execution_providers([cuda_ep.build()])
            .map_err(|e| anyhow::anyhow!("with_execution_providers failed: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| anyhow::anyhow!("Failed to load model {}: {e}", model_path.display()))?;
        println!(
            "[engine] Loaded {} in {:.2}s",
            model_path.display(),
            t0.elapsed().as_secs_f64()
        );

        on_progress("CUDA バッファ確保中...");
        let cuda_mem = MemoryInfo::new(AllocationDevice::CUDA, 0, AllocatorType::Device, MemoryType::Default)?;
        let cuda_alloc = Allocator::new(&session, cuda_mem)?;

        let spec_len = BINS * block_frames * 2;
        let raw_len = BINS * block_frames * 4;
        let spec_cpu = vec![0.0_f32; spec_len];
        let raw_cpu = vec![0.0_f32; raw_len];

        let mut spec_dev = Tensor::<f32>::new(&cuda_alloc, [1, BINS, block_frames, 2])?;
        let mut la_dev = Tensor::<i64>::new(&cuda_alloc, [1_usize])?;
        let mut pl_dev = Tensor::<i64>::new(&cuda_alloc, [1_usize])?;
        let mut raw_dev = Tensor::<f32>::new(&cuda_alloc, [1, BINS, block_frames, 4])?;

        let la_host = [la_idx as i64];
        let pl_host = [0_i64];
        unsafe {
            cuda_stream.copy_h2d_async(
                spec_dev.data_ptr_mut() as *mut c_void,
                spec_cpu.as_ptr() as *const c_void,
                spec_len * 4,
            )?;
            cuda_stream.copy_h2d_async(
                la_dev.data_ptr_mut() as *mut c_void,
                la_host.as_ptr() as *const c_void,
                8,
            )?;
            cuda_stream.copy_h2d_async(
                pl_dev.data_ptr_mut() as *mut c_void,
                pl_host.as_ptr() as *const c_void,
                8,
            )?;
            cuda_stream.memset_zero_async(raw_dev.data_ptr_mut() as *mut c_void, raw_len * 4)?;
        }
        cuda_stream.synchronize()?;

        let is_kv_f16 = session
            .inputs()
            .iter()
            .find(|inp| inp.name() == "past_key.0")
            .and_then(|inp| inp.dtype().tensor_type())
            == Some(TensorElementType::Float16);
        println!(
            "[engine] KV cache dtype: {} (in-place, crossfade={} frames)",
            if is_kv_f16 { "fp16" } else { "fp32" },
            crossfade_frames
        );

        let lane0 = PingPongLane::new(
            &session,
            &cuda_alloc,
            0,
            is_kv_f16,
            &spec_dev,
            &la_dev,
            &pl_dev,
            &mut raw_dev,
            Some(&cuda_stream),
        )?;
        let mut lanes = vec![lane0];
        if crossfade_frames > 0 {
            let lane1 = PingPongLane::new(
                &session,
                &cuda_alloc,
                1,
                is_kv_f16,
                &spec_dev,
                &la_dev,
                &pl_dev,
                &mut raw_dev,
                Some(&cuda_stream),
            )?;
            lanes.push(lane1);
        }
        cuda_stream.synchronize()?;

        let warmup_label = if enable_cuda_graph {
            "CUDA Graph"
        } else {
            "CUDA 通常モード"
        };
        on_progress(&format!("{warmup_label} 準備中（初回は時間がかかります）..."));
        // Warmup CUDA graphs (1 lane = 2 graphs, 2 lanes = 4 graphs), then zero states cleanly.
        let tw = Instant::now();
        let n_graphs = lanes.len() * 2;
        let mut g_idx = 0usize;
        for (l_idx, lane) in lanes.iter_mut().enumerate() {
            for p_idx in 0..2 {
                g_idx += 1;
                on_progress(&format!(
                    "{warmup_label} 準備中 ({g_idx}/{n_graphs} / lane{l_idx} p{p_idx})..."
                ));
                let tg = Instant::now();
                let _ = session.run_binding_with_options(
                    &lane.bindings[lane.parity],
                    &lane.run_opts[lane.parity],
                )?;
                cuda_stream.synchronize()?;
                on_progress(&format!(
                    "{warmup_label} {g_idx}/{n_graphs} 完了 ({:.2}s)",
                    tg.elapsed().as_secs_f64()
                ));
                lane.parity ^= 1;
            }
            lane.zero_all_states(&cuda_stream)?;
        }
        println!(
            "[engine] Warmup ({n_graphs} zero-copy CUDA graphs, {} lane{}) done in {:.2}s",
            lanes.len(),
            if lanes.len() == 1 { "" } else { "s" },
            tw.elapsed().as_secs_f64()
        );

        Ok(Self {
            session,
            spec_cpu,
            spec_dev,
            la_dev,
            pl_dev,
            raw_dev,
            raw_cpu,
            lanes,
            cuda_stream,
            block_frames,
            lookahead: lookahead_frames,
            crossfade_frames,
            active_idx: 0,
            second_idx: 1,
            second_active: false,
            cf_progress: 0,
            stft: StftProcessor::new(),
            audio: Vec::new(),
            audio_base: 0,
            frames: 0,
            emitted: 0,
            raw_buf: VecDeque::new(),
            spec_buf: VecDeque::new(),
            pending_base: 0,
            ola: vec![0.0; N_FFT],
            env: vec![0.0; N_FFT],
            ola_base: 0,
            released: 0,
            tmp_frame: [0.0; N_FFT],
            tmp_spec: [Complex32::new(0.0, 0.0); BINS],
            tmp_syn: [0.0; N_FFT],
            sleeping: false,
            quiet_wet_blocks: 0,
            ambient_voice_rms: 0.0,
            ambient_dry_rms: 0.0,
        })
    }

    fn step_lane(&mut self, lane_idx: usize, spectra: &[[Complex32; BINS]]) -> Result<Vec<Vec<f32>>> {
        let f = self.block_frames;
        // Pack [1, 1025, F, 2]
        for b in 0..BINS {
            for t in 0..f {
                let idx = (b * f + t) * 2;
                let s = spectra[t][b];
                self.spec_cpu[idx] = s.re;
                self.spec_cpu[idx + 1] = s.im;
            }
        }
        let pl_host = [self.lanes[lane_idx].frames as i64];
        unsafe {
            self.cuda_stream.copy_h2d_async(
                self.spec_dev.data_ptr_mut() as *mut c_void,
                self.spec_cpu.as_ptr() as *const c_void,
                self.spec_cpu.len() * 4,
            )?;
            self.cuda_stream.copy_h2d_async(
                self.pl_dev.data_ptr_mut() as *mut c_void,
                pl_host.as_ptr() as *const c_void,
                8,
            )?;
        }

        let parity = self.lanes[lane_idx].parity;
        let _ = self.session.run_binding_with_options(
            &self.lanes[lane_idx].bindings[parity],
            &self.lanes[lane_idx].run_opts[parity],
        )?;
        unsafe {
            self.cuda_stream.copy_d2h_async(
                self.raw_cpu.as_mut_ptr() as *mut c_void,
                self.raw_dev.data_ptr() as *const c_void,
                self.raw_cpu.len() * 4,
            )?;
        }
        self.cuda_stream.synchronize()?;

        self.lanes[lane_idx].parity ^= 1;
        self.lanes[lane_idx].frames += f;

        // Transpose [1, 1025, F, 4] -> F x [1025 * 4]
        let mut out_frames = Vec::with_capacity(f);
        for t in 0..f {
            let mut rf = vec![0.0_f32; BINS * 4];
            for b in 0..BINS {
                let src = (b * f + t) * 4;
                let dst = b * 4;
                rf[dst..dst + 4].copy_from_slice(&self.raw_cpu[src..src + 4]);
            }
            out_frames.push(rf);
        }
        Ok(out_frames)
    }

    fn analyze_block(&mut self, first: usize, count: usize) -> Vec<[Complex32; BINS]> {
        let mut spectra = Vec::with_capacity(count);
        let total = (self.audio_base + self.audio.len()) as i64;
        let base = self.audio_base as i64;
        for k in 0..count {
            let start = ((first + k) * HOP) as i64 - HALF as i64;
            for i in 0..N_FFT {
                let idx = start + i as i64;
                if idx >= base && idx < total {
                    self.tmp_frame[i] = self.audio[(idx - base) as usize];
                } else {
                    self.tmp_frame[i] = 0.0;
                }
            }
            self.stft.analyze_frame(&self.tmp_frame, &mut self.tmp_spec);
            spectra.push(self.tmp_spec);
        }
        spectra
    }

    fn run_block(
        &mut self,
        spectra: &[[Complex32; BINS]],
        is_quiet: bool,
    ) -> Result<(Vec<Vec<f32>>, bool, f64, ResetKind)> {
        let t0 = Instant::now();
        let f = self.block_frames;
        let lane_frames = self.lanes[self.active_idx].frames;
        let cf_frames = self.crossfade_frames;
        let cf_span = if cf_frames > 0 { cf_frames.div_ceil(f) * f } else { 0 };

        if cf_frames == 0 {
            let must_reset = lane_frames + f > CAPACITY;
            let smart_reset = is_quiet && lane_frames >= SILENCE_RESET_START;
            let reset_kind = if must_reset {
                // Keep Mamba state intact; restart Attention KV write pointer at 0.
                self.lanes[self.active_idx].frames = 0;
                ResetKind::Forced
            } else if smart_reset {
                self.lanes[self.active_idx].frames = 0;
                ResetKind::Silence
            } else {
                ResetKind::None
            };
            let raw = self.step_lane(self.active_idx, spectra)?;
            return Ok((raw, false, t0.elapsed().as_secs_f64() * 1000.0, reset_kind));
        }

        let mut reset_kind = ResetKind::None;
        if !self.second_active {
            let must_reset = lane_frames + cf_span + f > CAPACITY;
            let smart_reset = is_quiet && lane_frames >= SILENCE_RESET_START;
            if must_reset || smart_reset {
                reset_kind = if must_reset {
                    ResetKind::Forced
                } else {
                    ResetKind::Silence
                };
                let (a, b) = (self.active_idx, self.second_idx);
                let stream = &self.cuda_stream;
                if a < b {
                    let (left, right) = self.lanes.split_at_mut(b);
                    right[0].copy_mamba_from(&left[a], stream)?;
                } else {
                    let (left, right) = self.lanes.split_at_mut(a);
                    left[b].copy_mamba_from(&right[0], stream)?;
                }
                self.second_active = true;
                self.cf_progress = 0;
            }
        }

        let is_two = self.second_active;
        let raw = if !is_two {
            self.step_lane(self.active_idx, spectra)?
        } else {
            let mut raw_a = self.step_lane(self.active_idx, spectra)?;
            let raw_b = self.step_lane(self.second_idx, spectra)?;
            let start = self.cf_progress;
            for t in 0..f {
                let w = ((start + t + 1) as f32 / cf_frames as f32).clamp(0.0, 1.0);
                let inv = 1.0 - w;
                for i in 0..raw_a[t].len() {
                    raw_a[t][i] = raw_a[t][i] * inv + raw_b[t][i] * w;
                }
            }
            self.cf_progress += f;
            if self.cf_progress >= cf_frames {
                std::mem::swap(&mut self.active_idx, &mut self.second_idx);
                self.second_active = false;
                self.cf_progress = 0;
            }
            raw_a
        };

        Ok((raw, is_two, t0.elapsed().as_secs_f64() * 1000.0, reset_kind))
    }

    fn grow_ola(&mut self, needed: usize) {
        if needed > self.ola.len() {
            self.ola.resize(needed, 0.0);
            self.env.resize(needed, 0.0);
        }
    }

    fn synthesize(&mut self, first: usize, count: usize) {
        let end_needed = (first + count - 1) * HOP - self.ola_base + N_FFT;
        self.grow_ola(end_needed);
        for k in 0..count {
            let src_raw = &self.raw_buf[first + self.lookahead + k - self.pending_base];
            let src_spec = &self.spec_buf[first + k - self.pending_base];
            self.stft.synthesize_frame(src_raw, src_spec, &mut self.tmp_syn);
            let at = (first + k) * HOP - self.ola_base;
            let w2 = self.stft.window_sq();
            for i in 0..N_FFT {
                self.ola[at + i] += self.tmp_syn[i];
                self.env[at + i] += w2[i];
            }
        }
        self.emitted = first + count;
    }

    fn release(&mut self, upto: usize) -> Vec<f32> {
        let total = self.audio_base + self.audio.len();
        let stop = upto.min(total);
        if stop <= self.released {
            return Vec::new();
        }
        let start = self.released;
        let n = stop - start;
        let mut out = Vec::with_capacity(n);
        let off = HALF as isize - self.ola_base as isize;
        for i in 0..n {
            let pos = start + i;
            let ola_idx = (pos as isize + off) as usize;
            let delta = self.ola[ola_idx] / self.env[ola_idx].max(1e-11);
            out.push(self.audio[pos - self.audio_base] + delta);
        }
        self.released = stop;
        out
    }

    fn trim(&mut self) {
        let drop_p = self.emitted.saturating_sub(self.pending_base);
        for _ in 0..drop_p {
            self.raw_buf.pop_front();
            self.spec_buf.pop_front();
        }
        self.pending_base = self.emitted;

        let keep_from = self.released.saturating_sub(self.ola_base);
        if keep_from > 0 {
            self.ola.drain(..keep_from);
            self.env.drain(..keep_from);
            self.ola_base = self.released;
        }
        let needed_from = self.released.min((self.frames * HOP).saturating_sub(HALF));
        if needed_from > self.audio_base {
            let d = needed_from - self.audio_base;
            self.audio.drain(..d);
            self.audio_base = needed_from;
        }
    }

    fn voice_band_rms(spectra: &[[Complex32; BINS]]) -> f32 {
        if spectra.is_empty() {
            return 0.0;
        }
        let mut energy = 0.0_f64;
        for frame in spectra {
            for c in &frame[VOICE_BIN_LO..VOICE_BIN_HI] {
                energy += (c.re as f64) * (c.re as f64) + (c.im as f64) * (c.im as f64);
            }
        }
        // Parseval normalization for Hann-windowed N_FFT real signal (2 * sum|X|^2 / (N^2 * 0.5))
        let denom = spectra.len() as f64 * (N_FFT as f64) * (N_FFT as f64) * 0.25;
        (energy / denom).sqrt() as f32
    }

    fn should_wake(&self, dry_rms: f32, dry_peak: f32, voice_rms: f32) -> bool {
        let voice_thresh = (self.ambient_voice_rms * WAKE_SNR_MULT).max(WAKE_ABS_RMS_THRESH);
        let dry_thresh = (self.ambient_dry_rms * WAKE_SNR_MULT).max(WAKE_ABS_RMS_THRESH);
        let peak_thresh = (self.ambient_dry_rms * 4.5).max(WAKE_PEAK_THRESH);
        voice_rms > voice_thresh || dry_rms > dry_thresh || dry_peak > peak_thresh
    }

    fn skip_block_as_silence(&mut self, spectra: &[[Complex32; BINS]]) -> Vec<f32> {
        for s in spectra {
            self.spec_buf.push_back(*s);
            self.raw_buf.push_back(vec![0.0_f32; BINS * 4]);
        }
        self.frames += spectra.len();

        if self.frames > self.lookahead + self.emitted {
            self.emitted = self.frames - self.lookahead;
        }
        let upto = (self.emitted * HOP).saturating_sub(HALF);
        let total = self.audio_base + self.audio.len();
        let stop = upto.min(total);
        let n = stop.saturating_sub(self.released);
        self.released = stop;
        self.ola.clear();
        self.env.clear();
        self.ola_base = self.released;
        self.trim();
        vec![0.0_f32; n]
    }

    /// Push exactly `block_frames * HOP` samples -> returns `BlockOutput` with reset metadata.
    /// When `force_bypass` is true (AI disabled) or `allow_sleep` is true and AI-verified silence
    /// persists, GPU inference is skipped completely while keeping sample timestamps exact.
    pub fn push_block(
        &mut self,
        samples: &[f32],
        allow_sleep: bool,
        force_bypass: bool,
    ) -> Result<BlockOutput> {
        let out_start = self.released as i64;
        self.audio.extend_from_slice(samples);
        let total = self.audio_base + self.audio.len();
        let limit = if total >= HALF {
            (total - HALF) / HOP + 1
        } else {
            0
        };

        let mut dry_sq = 0.0_f32;
        let mut dry_peak = 0.0_f32;
        for &s in samples {
            dry_sq += s * s;
            let a = s.abs();
            if a > dry_peak {
                dry_peak = a;
            }
        }
        let dry_rms = if samples.is_empty() {
            0.0
        } else {
            (dry_sq / samples.len() as f32).sqrt()
        };

        // Bypass mode: skip GPU completely while keeping STFT/sample timeline aligned.
        if force_bypass {
            let mut out = Vec::new();
            while self.frames + self.block_frames <= limit {
                let spectra = self.analyze_block(self.frames, self.block_frames);
                out.extend_from_slice(&self.skip_block_as_silence(&spectra));
            }
            if !self.sleeping {
                self.sleeping = true;
                self.quiet_wet_blocks = 0;
                self.lanes[self.active_idx].frames = 0;
                self.second_active = false;
                self.cf_progress = 0;
            }
            return Ok(BlockOutput {
                samples: out,
                out_start_sample: out_start,
                is_two_lane: false,
                infer_ms: 0.0,
                reset_kind: ResetKind::None,
                kv_age_sec: 0.0,
                sleeping: true,
            });
        }

        if !allow_sleep && self.sleeping {
            self.sleeping = false;
            self.quiet_wet_blocks = 0;
        }

        let mut any_two = false;
        let mut total_ms = 0.0;
        let mut last_reset = ResetKind::None;
        let mut last_voice_rms = 0.0_f32;
        let mut woke_this_call = false;
        let is_quiet = dry_rms < SILENCE_RMS_THRESH;

        while self.frames + self.block_frames <= limit {
            let spectra = self.analyze_block(self.frames, self.block_frames);
            last_voice_rms = Self::voice_band_rms(&spectra);

            if self.sleeping {
                if !self.should_wake(dry_rms, dry_peak, last_voice_rms) {
                    // Slowly adapt ambient floor downward when room gets quieter.
                    if last_voice_rms < self.ambient_voice_rms {
                        self.ambient_voice_rms =
                            self.ambient_voice_rms * 0.98 + last_voice_rms * 0.02;
                    }
                    if dry_rms < self.ambient_dry_rms {
                        self.ambient_dry_rms = self.ambient_dry_rms * 0.98 + dry_rms * 0.02;
                    }
                    let out = self.skip_block_as_silence(&spectra);
                    return Ok(BlockOutput {
                        samples: out,
                        out_start_sample: out_start,
                        is_two_lane: false,
                        infer_ms: 0.0,
                        reset_kind: ResetKind::None,
                        kv_age_sec: 0.0,
                        sleeping: true,
                    });
                }
                // Wake up immediately on this exact block with a fresh KV cache.
                self.sleeping = false;
                self.quiet_wet_blocks = 0;
                self.lanes[self.active_idx].frames = 0;
                self.second_active = false;
                self.cf_progress = 0;
                woke_this_call = true;
            }

            let (raw, is_two, dt_ms, rk) = self.run_block(&spectra, is_quiet)?;
            any_two |= is_two;
            total_ms += dt_ms;
            if rk != ResetKind::None {
                last_reset = rk;
            }
            for r in raw {
                self.raw_buf.push_back(r);
            }
            for s in spectra {
                self.spec_buf.push_back(s);
            }
            self.frames += self.block_frames;
        }

        if self.frames > self.lookahead + self.emitted {
            let count = self.frames - self.lookahead - self.emitted;
            self.synthesize(self.emitted, count);
        }
        let upto = (self.emitted * HOP).saturating_sub(HALF);
        let mut out = self.release(upto);
        self.trim();

        // Smooth 10ms fade-in on wake-up (sits inside the 20ms silent lookahead tail).
        if woke_this_call && !out.is_empty() {
            let fade = SLEEP_FADE_SAMPLES.min(out.len());
            for (i, s) in out.iter_mut().take(fade).enumerate() {
                *s *= (i + 1) as f32 / fade as f32;
            }
        }

        // Track AI-verified wet silence to enter GPU sleep after hangover.
        if allow_sleep && !out.is_empty() {
            let wet_rms = (out.iter().map(|&s| s * s).sum::<f32>() / out.len() as f32).sqrt();
            if wet_rms < SLEEP_WET_RMS_THRESH {
                self.quiet_wet_blocks = self.quiet_wet_blocks.saturating_add(1);
                if self.quiet_wet_blocks == 1 {
                    self.ambient_voice_rms = last_voice_rms;
                    self.ambient_dry_rms = dry_rms;
                } else {
                    self.ambient_voice_rms =
                        self.ambient_voice_rms * 0.7 + last_voice_rms * 0.3;
                    self.ambient_dry_rms = self.ambient_dry_rms * 0.7 + dry_rms * 0.3;
                }
                if self.quiet_wet_blocks >= SLEEP_HANGOVER_BLOCKS {
                    let fade = SLEEP_FADE_SAMPLES.min(out.len());
                    let start = out.len() - fade;
                    for (i, s) in out[start..].iter_mut().enumerate() {
                        *s *= 1.0 - (i + 1) as f32 / fade as f32;
                    }
                    self.sleeping = true;
                    self.lanes[self.active_idx].frames = 0;
                    self.second_active = false;
                    self.cf_progress = 0;
                }
            } else {
                self.quiet_wet_blocks = 0;
            }
        } else {
            self.quiet_wet_blocks = 0;
        }

        let kv_age_sec = self.lanes[self.active_idx].frames as f32 * 0.01;
        Ok(BlockOutput {
            samples: out,
            out_start_sample: out_start,
            is_two_lane: any_two,
            infer_ms: total_ms,
            reset_kind: last_reset,
            kv_age_sec,
            sleeping: self.sleeping,
        })
    }
}
