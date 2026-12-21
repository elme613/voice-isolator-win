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
use ort::value::Tensor;
use rustfft::num_complex::Complex32;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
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
const WINDOW_FRAMES: usize = 600;
const CROSSFADE_FRAMES: usize = 200;
const CAPACITY: usize = WINDOW_FRAMES + CROSSFADE_FRAMES;
const LOOKAHEADS: [usize; 3] = [0, 2, 4];

struct LaneState {
    attn: [(Tensor<f32>, Tensor<f32>); ATTENTION_BLOCKS],
    mamba: [(Tensor<f32>, Tensor<f32>); MAMBA_BLOCKS],
}

struct PingPongLane {
    frames: usize,
    parity: usize,
    bufs: [LaneState; 2],
    bindings: [IoBinding; 2],
    run_opts: [RunOptions; 2],
}

impl PingPongLane {
    fn new(
        session: &Session,
        cuda_alloc: &Allocator,
        lane_id: usize,
        spec_val: &Tensor<f32>,
        la_val: &Tensor<i64>,
        pl_val: &Tensor<i64>,
        raw_val: &mut Tensor<f32>,
        stream: Option<&HighPriorityCudaStream>,
    ) -> Result<Self> {
        let mut s0 = alloc_lane_state(cuda_alloc, stream)?;
        let mut s1 = alloc_lane_state(cuda_alloc, stream)?;
        let b0 = make_binding(session, spec_val, la_val, pl_val, raw_val, &s0, &mut s1)?;
        let b1 = make_binding(session, spec_val, la_val, pl_val, raw_val, &s1, &mut s0)?;

        let mut ro0 = RunOptions::new()?;
        ro0.set("gpu_graph_id", (lane_id * 2).to_string())?;
        let mut ro1 = RunOptions::new()?;
        ro1.set("gpu_graph_id", (lane_id * 2 + 1).to_string())?;

        Ok(Self {
            frames: 0,
            parity: 0,
            bufs: [s0, s1],
            bindings: [b0, b1],
            run_opts: [ro0, ro1],
        })
    }

    fn zero_all_states(&mut self, stream: &HighPriorityCudaStream) -> Result<()> {
        let attn_bytes = BANDS * HEADS * CAPACITY * HEAD_DIM * std::mem::size_of::<f32>();
        let conv_bytes = BANDS * INNER * D_CONV * std::mem::size_of::<f32>();
        let ssm_bytes = BANDS * INNER * D_STATE * std::mem::size_of::<f32>();
        for b in &mut self.bufs {
            for (k, v) in &mut b.attn {
                unsafe {
                    stream.memset_zero_async(k.data_ptr_mut() as *mut c_void, attn_bytes)?;
                    stream.memset_zero_async(v.data_ptr_mut() as *mut c_void, attn_bytes)?;
                }
            }
            for (c, s) in &mut b.mamba {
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

        let src = &other.bufs[other.parity];
        let dst = &mut self.bufs[self.parity];
        for j in 0..MAMBA_BLOCKS {
            unsafe {
                stream.copy_d2d_async(
                    dst.mamba[j].0.data_ptr_mut() as *mut c_void,
                    src.mamba[j].0.data_ptr() as *const c_void,
                    conv_bytes,
                )?;
                stream.copy_d2d_async(
                    dst.mamba[j].1.data_ptr_mut() as *mut c_void,
                    src.mamba[j].1.data_ptr() as *const c_void,
                    ssm_bytes,
                )?;
            }
        }
        stream.synchronize()?;
        self.frames = 0;
        Ok(())
    }
}

fn alloc_lane_state(
    cuda_alloc: &Allocator,
    stream: Option<&HighPriorityCudaStream>,
) -> Result<LaneState> {
    let attn_shape = [BANDS, HEADS, CAPACITY, HEAD_DIM];
    let conv_shape = [BANDS, INNER, D_CONV];
    let ssm_shape = [BANDS, INNER, D_STATE];
    let attn_bytes = BANDS * HEADS * CAPACITY * HEAD_DIM * std::mem::size_of::<f32>();
    let conv_bytes = BANDS * INNER * D_CONV * std::mem::size_of::<f32>();
    let ssm_bytes = BANDS * INNER * D_STATE * std::mem::size_of::<f32>();

    let mk_attn = || -> Result<(Tensor<f32>, Tensor<f32>)> {
        let mut k = Tensor::<f32>::new(cuda_alloc, attn_shape)?;
        let mut v = Tensor::<f32>::new(cuda_alloc, attn_shape)?;
        if let Some(st) = stream {
            unsafe {
                st.memset_zero_async(k.data_ptr_mut() as *mut c_void, attn_bytes)?;
                st.memset_zero_async(v.data_ptr_mut() as *mut c_void, attn_bytes)?;
            }
        }
        Ok((k, v))
    };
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

    Ok(LaneState {
        attn: [mk_attn()?, mk_attn()?, mk_attn()?, mk_attn()?],
        mamba: [mk_mamba()?, mk_mamba()?, mk_mamba()?],
    })
}

fn make_binding(
    session: &Session,
    spec_val: &Tensor<f32>,
    la_val: &Tensor<i64>,
    pl_val: &Tensor<i64>,
    raw_val: &mut Tensor<f32>,
    src: &LaneState,
    dst: &mut LaneState,
) -> Result<IoBinding> {
    let mut b = session.create_binding()?;
    b.bind_input("spec", spec_val)?;
    b.bind_input("lookahead_index", la_val)?;
    b.bind_input("past_len", pl_val)?;
    for i in 0..ATTENTION_BLOCKS {
        b.bind_input(format!("past_key.{i}"), &src.attn[i].0)?;
        b.bind_input(format!("past_value.{i}"), &src.attn[i].1)?;
    }
    for j in 0..MAMBA_BLOCKS {
        b.bind_input(format!("conv_state.{j}"), &src.mamba[j].0)?;
        b.bind_input(format!("ssm_state.{j}"), &src.mamba[j].1)?;
    }
    b.bind_output("raw", &mut *raw_val)?;
    for i in 0..ATTENTION_BLOCKS {
        b.bind_output(format!("present_key.{i}"), &mut dst.attn[i].0)?;
        b.bind_output(format!("present_value.{i}"), &mut dst.attn[i].1)?;
    }
    for j in 0..MAMBA_BLOCKS {
        b.bind_output(format!("conv_state_out.{j}"), &mut dst.mamba[j].0)?;
        b.bind_output(format!("ssm_state_out.{j}"), &mut dst.mamba[j].1)?;
    }
    Ok(b)
}

pub struct StreamingIsolatorEngine {
    // Field drop order matters: session & tensors MUST drop before cuda_stream!
    session: Session,
    spec_cpu: Vec<f32>,
    spec_dev: Tensor<f32>,
    la_dev: Tensor<i64>,
    pl_dev: Tensor<i64>,
    raw_dev: Tensor<f32>,
    raw_cpu: Vec<f32>,
    lanes: [PingPongLane; 2],
    cuda_stream: HighPriorityCudaStream,

    block_frames: usize,
    lookahead: usize,
    active_idx: usize,
    second_idx: usize,
    second_active: bool,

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
}

impl StreamingIsolatorEngine {
    pub fn new(
        model_path: &Path,
        dll_dirs: &[PathBuf],
        block_frames: usize,
        lookahead_frames: usize,
        high_priority_stream: bool,
    ) -> Result<Self> {
        let la_idx = LOOKAHEADS
            .iter()
            .position(|&x| x == lookahead_frames)
            .context("lookahead_frames must be 0, 2, or 4")?;
        if WINDOW_FRAMES % block_frames != 0 || CROSSFADE_FRAMES % block_frames != 0 {
            bail!("WINDOW_FRAMES/CROSSFADE_FRAMES must be divisible by block_frames");
        }

        // Register DLL search paths for onnxruntime.dll + CUDA 13 + cuDNN 9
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
        let env = ort::init_from(&ort_dll)
            .context("ort::init_from failed")?
            .build()
            .map_err(|e| anyhow::anyhow!("ort env build failed: {e}"))?;

        let cuda_stream = HighPriorityCudaStream::new(dll_dirs)
            .context("Failed to create high-priority CUDA stream")?;
        println!(
            "[engine] CUDA stream priority={} (range {}..{})",
            cuda_stream.priority, cuda_stream.least_priority, cuda_stream.greatest_priority
        );

        let mut cuda_ep = ep::CUDA::default()
            .with_tf32(false)
            .with_cuda_graph(true);
        if high_priority_stream {
            cuda_ep = unsafe { cuda_ep.with_compute_stream(cuda_stream.raw_ptr() as *mut ()) };
        }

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

        let mut lane0 = PingPongLane::new(
            &session,
            &cuda_alloc,
            0,
            &spec_dev,
            &la_dev,
            &pl_dev,
            &mut raw_dev,
            Some(&cuda_stream),
        )?;
        let mut lane1 = PingPongLane::new(
            &session,
            &cuda_alloc,
            1,
            &spec_dev,
            &la_dev,
            &pl_dev,
            &mut raw_dev,
            Some(&cuda_stream),
        )?;
        cuda_stream.synchronize()?;

        // Warmup all 4 CUDA graphs (2 lanes x 2 parities), then zero states cleanly.
        let tw = Instant::now();
        for lane in [&mut lane0, &mut lane1] {
            for _ in 0..2 {
                let _ = session.run_binding_with_options(
                    &lane.bindings[lane.parity],
                    &lane.run_opts[lane.parity],
                )?;
                cuda_stream.synchronize()?;
                lane.parity ^= 1;
            }
            lane.zero_all_states(&cuda_stream)?;
        }
        println!("[engine] Warmup (4 zero-copy CUDA graphs) done in {:.2}s", tw.elapsed().as_secs_f64());

        Ok(Self {
            session,
            spec_cpu,
            spec_dev,
            la_dev,
            pl_dev,
            raw_dev,
            raw_cpu,
            lanes: [lane0, lane1],
            cuda_stream,
            block_frames,
            lookahead: lookahead_frames,
            active_idx: 0,
            second_idx: 1,
            second_active: false,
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

    fn run_block(&mut self, spectra: &[[Complex32; BINS]]) -> Result<(Vec<Vec<f32>>, bool, f64)> {
        let t0 = Instant::now();
        let f = self.block_frames;
        let first = self.frames % WINDOW_FRAMES;
        let cf_start = WINDOW_FRAMES - CROSSFADE_FRAMES;
        let is_two = first >= cf_start;

        if is_two && !self.second_active {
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
        }

        let raw = if !is_two {
            self.step_lane(self.active_idx, spectra)?
        } else {
            let mut raw_a = self.step_lane(self.active_idx, spectra)?;
            let raw_b = self.step_lane(self.second_idx, spectra)?;
            for t in 0..f {
                let w = (((first + t) as i64 - cf_start as i64 + 1) as f32 / CROSSFADE_FRAMES as f32)
                    .clamp(0.0, 1.0);
                let inv = 1.0 - w;
                for i in 0..raw_a[t].len() {
                    raw_a[t][i] = raw_a[t][i] * inv + raw_b[t][i] * w;
                }
            }
            if first + f == WINDOW_FRAMES {
                std::mem::swap(&mut self.active_idx, &mut self.second_idx);
                self.second_active = false;
            }
            raw_a
        };

        Ok((raw, is_two, t0.elapsed().as_secs_f64() * 1000.0))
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

    /// Push exactly `block_frames * HOP` samples -> returns `(wet_samples, out_start_sample, is_two_lane, infer_ms)`.
    pub fn push_block(&mut self, samples: &[f32]) -> Result<(Vec<f32>, i64, bool, f64)> {
        let out_start = self.released as i64;
        self.audio.extend_from_slice(samples);
        let total = self.audio_base + self.audio.len();
        let limit = if total >= HALF {
            (total - HALF) / HOP + 1
        } else {
            0
        };

        let mut any_two = false;
        let mut total_ms = 0.0;
        while self.frames + self.block_frames <= limit {
            let spectra = self.analyze_block(self.frames, self.block_frames);
            let (raw, is_two, dt_ms) = self.run_block(&spectra)?;
            any_two |= is_two;
            total_ms += dt_ms;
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
        let out = self.release(upto);
        self.trim();
        Ok((out, out_start, any_two, total_ms))
    }
}
