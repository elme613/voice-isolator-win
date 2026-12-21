"""Realtime 48kHz voice isolation prototype using sounddevice + TensorRT FP32 / CUDA Graph.

Key design goals:
- Non-blocking audio callback: NEVER waits for GPU inference.
- Always outputs continuous audio: if inference misses its deadline, smoothly crossfades
  to delay-aligned dry microphone audio (zero silence / zero dropout).
- Zero-copy ping-pong IO bindings for fixed-address CUDA Graph execution.
- Exact streaming STFT/ISTFT + 6s window / 2s crossfade (2-lane) matching pipeline.py.
"""

from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np


def _setup_dlls() -> None:
    sp = Path(sys.prefix) / "Lib" / "site-packages"
    trt_dir = sp / "tensorrt_libs"
    if trt_dir.is_dir():
        os.environ["PATH"] = str(trt_dir) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(trt_dir))
    for p in (sp / "nvidia").rglob("bin"):
        if p.is_dir():
            os.environ["PATH"] = str(p) + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(p))


_setup_dlls()

import onnxruntime as ort  # noqa: E402
import sounddevice as sd  # noqa: E402

if hasattr(ort, "preload_dlls"):
    try:
        ort.preload_dlls()
    except Exception as e:
        print(f"[warn] ort.preload_dlls(): {e}")

ROOT = Path(__file__).resolve().parent
UNROLLED_DIR = ROOT / "model" / "unrolled"
CACHE_DIR = ROOT / "trt_cache"

SR = 48000
N_FFT = 2048
HOP = 480
HALF = N_FFT // 2
BANDS, HEADS, HEAD_DIM, INNER, D_STATE, D_CONV = 46, 8, 64, 1024, 16, 3
ATTENTION_BLOCKS, MAMBA_BLOCKS = 4, 3
LOOKAHEADS = (0, 2, 4)
CORRECTION_BOUND = 0.5
WINDOW_FRAMES, CROSSFADE_FRAMES = 600, 200
CAPACITY = WINDOW_FRAMES + CROSSFADE_FRAMES
WINDOW = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)
W2 = WINDOW * WINDOW


def correction(raw: np.ndarray, spec: np.ndarray) -> np.ndarray:
    mask = 2.0 * np.tanh(raw[..., :2])
    comps = np.tanh(raw[..., 2:])
    norm = np.maximum(np.sqrt((comps * comps).sum(-1, keepdims=True)), 1.0)
    res = comps / norm * (CORRECTION_BOUND * np.abs(spec)[..., None])
    return (spec * (mask[..., 0] + 1j * mask[..., 1]) + (res[..., 0] + 1j * res[..., 1])).astype(np.complex64)


class PingPongLane:
    """One streaming lane with double-buffered device state for zero-copy CUDA Graph runs."""

    def __init__(self, session: ort.InferenceSession, lane_id: int, spec_val, la_val, pl_val, raw_val):
        self.session = session
        self.lane_id = lane_id
        self.frames = 0
        self.parity = 0  # 0: buf[0]->buf[1], 1: buf[1]->buf[0]
        self.bufs = [self._alloc_state(), self._alloc_state()]
        self.bindings = [
            self._make_binding(spec_val, la_val, pl_val, raw_val, 0, 1),
            self._make_binding(spec_val, la_val, pl_val, raw_val, 1, 0),
        ]
        # Distinct CUDA Graph ID per (lane, parity) prevents stale buffer aliasing in ORT
        self.run_opts = [ort.RunOptions(), ort.RunOptions()]
        self.run_opts[0].add_run_config_entry("gpu_graph_id", str(lane_id * 2))
        self.run_opts[1].add_run_config_entry("gpu_graph_id", str(lane_id * 2 + 1))

    def zero_all_states(self) -> None:
        z_attn = np.zeros((BANDS, HEADS, CAPACITY, HEAD_DIM), dtype=np.float32)
        z_conv = np.zeros((BANDS, INNER, D_CONV), dtype=np.float32)
        z_ssm = np.zeros((BANDS, INNER, D_STATE), dtype=np.float32)
        for b in self.bufs:
            for k, v in b["attn"]:
                k.update_inplace(z_attn)
                v.update_inplace(z_attn)
            for c, s in b["mamba"]:
                c.update_inplace(z_conv)
                s.update_inplace(z_ssm)
        self.frames = 0
        self.parity = 0

    @staticmethod
    def _zeros(shape):
        return ort.OrtValue.ortvalue_from_numpy(np.zeros(shape, np.float32), "cuda", 0)

    def _alloc_state(self):
        return {
            "attn": [
                (self._zeros((BANDS, HEADS, CAPACITY, HEAD_DIM)),
                 self._zeros((BANDS, HEADS, CAPACITY, HEAD_DIM)))
                for _ in range(ATTENTION_BLOCKS)
            ],
            "mamba": [
                (self._zeros((BANDS, INNER, D_CONV)),
                 self._zeros((BANDS, INNER, D_STATE)))
                for _ in range(MAMBA_BLOCKS)
            ],
        }

    def _make_binding(self, spec_val, la_val, pl_val, raw_val, src_idx: int, dst_idx: int):
        b = self.session.io_binding()
        b.bind_ortvalue_input("spec", spec_val)
        b.bind_ortvalue_input("lookahead_index", la_val)
        b.bind_ortvalue_input("past_len", pl_val)
        src = self.bufs[src_idx]
        dst = self.bufs[dst_idx]
        for i, (k, v) in enumerate(src["attn"]):
            b.bind_ortvalue_input(f"past_key.{i}", k)
            b.bind_ortvalue_input(f"past_value.{i}", v)
        for j, (c, s) in enumerate(src["mamba"]):
            b.bind_ortvalue_input(f"conv_state.{j}", c)
            b.bind_ortvalue_input(f"ssm_state.{j}", s)
        b.bind_ortvalue_output("raw", raw_val)
        for i, (k, v) in enumerate(dst["attn"]):
            b.bind_ortvalue_output(f"present_key.{i}", k)
            b.bind_ortvalue_output(f"present_value.{i}", v)
        for j, (c, s) in enumerate(dst["mamba"]):
            b.bind_ortvalue_output(f"conv_state_out.{j}", c)
            b.bind_ortvalue_output(f"ssm_state_out.{j}", s)
        return b

    def current_state(self):
        return self.bufs[self.parity]

    def copy_mamba_from(self, other: "PingPongLane") -> None:
        src_mamba = other.current_state()["mamba"]
        dst_mamba = self.current_state()["mamba"]
        for j in range(MAMBA_BLOCKS):
            dst_mamba[j][0].update_inplace(src_mamba[j][0].numpy())
            dst_mamba[j][1].update_inplace(src_mamba[j][1].numpy())
        self.frames = 0

    def reset_for_new_window(self, mamba_src: "PingPongLane") -> None:
        self.copy_mamba_from(mamba_src)
        self.frames = 0


class StreamingIsolatorEngine:
    """Fixed block_frames streaming engine with TensorRT FP32+CG or CUDA Graph."""

    def __init__(self, backend: str = "trt", block_frames: int = 8, lookahead_frames: int = 2):
        self.backend = backend
        self.block_frames = block_frames
        self.lookahead = lookahead_frames
        assert lookahead_frames in LOOKAHEADS
        assert WINDOW_FRAMES % block_frames == 0, "WINDOW_FRAMES (600) must be divisible by block_frames"
        assert CROSSFADE_FRAMES % block_frames == 0, "CROSSFADE_FRAMES (200) must be divisible by block_frames"

        model_path = UNROLLED_DIR / f"model_f{block_frames}.onnx"
        if not model_path.is_file():
            raise FileNotFoundError(f"Unrolled model not found: {model_path}. Run unroll_scan.py {block_frames}")

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if backend == "trt":
            cache = CACHE_DIR / f"f{block_frames}_fp32"
            cache.mkdir(parents=True, exist_ok=True)
            providers = [
                (
                    "TensorrtExecutionProvider",
                    {
                        "trt_fp16_enable": "False",
                        # NOTE: trt_cuda_graph_enable=True replays stale output on ORT 1.32 / TRT 10.16
                        "trt_engine_cache_enable": "True",
                        "trt_engine_cache_path": str(cache),
                        "trt_max_workspace_size": str(2 * 1024 * 1024 * 1024),
                        "trt_builder_optimization_level": "3",
                    },
                ),
                ("CUDAExecutionProvider", {"use_tf32": "0"}),
                "CPUExecutionProvider",
            ]
        elif backend == "cuda_graph":
            providers = [
                ("CUDAExecutionProvider", {"use_tf32": "0", "enable_cuda_graph": "1"}),
                "CPUExecutionProvider",
            ]
        else:
            raise ValueError(f"Unknown backend: {backend}")

        print(f"[engine] Loading {model_path.name} with backend={backend} ...")
        t0 = time.perf_counter()
        self.session = ort.InferenceSession(str(model_path), so, providers=providers)
        print(f"[engine] Loaded in {time.perf_counter() - t0:.2f}s | active={self.session.get_providers()}")

        # Shared fixed-address IO tensors
        self.spec_cpu = np.zeros((1, 1025, block_frames, 2), dtype=np.float32)
        self.spec_val = ort.OrtValue.ortvalue_from_numpy(self.spec_cpu, "cuda", 0)
        self.la_cpu = np.array([LOOKAHEADS.index(lookahead_frames)], dtype=np.int64)
        self.la_val = ort.OrtValue.ortvalue_from_numpy(self.la_cpu, "cuda", 0)
        self.pl_cpu = np.array([0], dtype=np.int64)
        self.pl_val = ort.OrtValue.ortvalue_from_numpy(self.pl_cpu, "cuda", 0)
        self.raw_cpu = np.zeros((1, 1025, block_frames, 4), dtype=np.float32)
        self.raw_val = ort.OrtValue.ortvalue_from_numpy(self.raw_cpu, "cpu", 0)

        self.lanes = [
            PingPongLane(self.session, 0, self.spec_val, self.la_val, self.pl_val, self.raw_val),
            PingPongLane(self.session, 1, self.spec_val, self.la_val, self.pl_val, self.raw_val),
        ]
        self.active_idx = 0
        self.second_idx = 1
        self.second_active = False

        # Warmup both lanes & both ping-pong parities so all 4 CUDA Graphs are captured
        print("[engine] Warming up (capturing 4 zero-copy CUDA Graphs) ...")
        tw = time.perf_counter()
        for lane in self.lanes:
            for _ in range(2):
                self._step_lane(lane, self.spec_cpu)
            lane.zero_all_states()
        print(f"[engine] Warmup complete in {time.perf_counter() - tw:.2f}s")

        # Streaming STFT / ISTFT state
        self.audio = np.zeros(0, dtype=np.float32)
        self.audio_base = 0
        self.frames = 0
        self.emitted = 0
        self.raw_buf: list[np.ndarray] = []
        self.spec_buf: list[np.ndarray] = []
        self.pending_base = 0
        self.ola = np.zeros(N_FFT, dtype=np.float32)
        self.env = np.zeros(N_FFT, dtype=np.float32)
        self.ola_base = 0
        self.released = 0

    def _step_lane(self, lane: PingPongLane, spec_f: np.ndarray) -> np.ndarray:
        self.spec_cpu[...] = spec_f
        self.spec_val.update_inplace(self.spec_cpu)
        self.pl_cpu[0] = lane.frames
        self.pl_val.update_inplace(self.pl_cpu)
        self.session.run_with_iobinding(lane.bindings[lane.parity], lane.run_opts[lane.parity])
        lane.parity ^= 1
        lane.frames += self.block_frames
        return self.raw_cpu[0].transpose(1, 0, 2).copy()

    def _analyze(self, first: int, count: int) -> np.ndarray:
        start = first * HOP - HALF
        stop = (first + count - 1) * HOP - HALF + N_FFT
        total = self.audio_base + len(self.audio)
        lo, hi = max(start, self.audio_base), min(stop, total)
        seg = self.audio[lo - self.audio_base:hi - self.audio_base] if hi > lo else self.audio[:0]
        if hi <= lo:
            lo = hi = start
        seg = np.pad(seg, (lo - start, stop - hi))
        idx = np.arange(N_FFT)[None, :] + HOP * np.arange(count)[:, None]
        return np.fft.rfft(seg[idx] * WINDOW, axis=-1).astype(np.complex64)

    def _run_block(self, spectra: np.ndarray) -> tuple[np.ndarray, bool, float]:
        t0 = time.perf_counter()
        spec_f = np.stack([spectra.real.T, spectra.imag.T], axis=-1)[None].astype(np.float32)
        first = self.frames % WINDOW_FRAMES
        crossfade_start = WINDOW_FRAMES - CROSSFADE_FRAMES
        is_two_lane = first >= crossfade_start

        lane_a = self.lanes[self.active_idx]
        if is_two_lane and not self.second_active:
            self.lanes[self.second_idx].reset_for_new_window(lane_a)
            self.second_active = True

        if not is_two_lane:
            raw = self._step_lane(lane_a, spec_f)
        else:
            lane_b = self.lanes[self.second_idx]
            raw_a = self._step_lane(lane_a, spec_f)
            raw_b = self._step_lane(lane_b, spec_f)
            w = np.clip(
                (np.arange(first, first + self.block_frames) - crossfade_start + 1).astype(np.float32)
                / CROSSFADE_FRAMES,
                0.0,
                1.0,
            )[:, None, None]
            raw = raw_a * (1.0 - w) + raw_b * w
            if first + self.block_frames == WINDOW_FRAMES:
                self.active_idx, self.second_idx = self.second_idx, self.active_idx
                self.second_active = False

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return raw, is_two_lane, dt_ms

    def _grow(self, needed: int) -> None:
        if needed > len(self.ola):
            self.ola = np.pad(self.ola, (0, needed - len(self.ola)))
            self.env = np.pad(self.env, (0, needed - len(self.env)))

    def _synthesize(self, first: int, count: int, sources) -> None:
        raw = np.stack([self.raw_buf[s - self.pending_base] for s in sources])
        spec = np.stack(self.spec_buf[first - self.pending_base:first - self.pending_base + count])
        frames = np.fft.irfft(correction(raw, spec), n=N_FFT, axis=-1).astype(np.float32) * WINDOW
        start = first * HOP - self.ola_base
        self._grow(start + (count - 1) * HOP + N_FFT)
        for k in range(count):
            at = start + k * HOP
            self.ola[at:at + N_FFT] += frames[k]
            self.env[at:at + N_FFT] += W2
        self.emitted = first + count

    def _release(self, upto: int) -> np.ndarray:
        total = self.audio_base + len(self.audio)
        start, stop = self.released, min(upto, total)
        if stop <= start:
            return np.zeros(0, dtype=np.float32)
        off = HALF - self.ola_base
        delta = self.ola[start + off:stop + off] / np.maximum(self.env[start + off:stop + off], 1e-11)
        self.released = stop
        return self.audio[start - self.audio_base:stop - self.audio_base] + delta

    def _trim(self) -> None:
        drop = self.emitted - self.pending_base
        self.raw_buf = self.raw_buf[drop:]
        self.spec_buf = self.spec_buf[drop:]
        self.pending_base = self.emitted
        keep_from = self.released - self.ola_base
        if keep_from > 0:
            self.ola = self.ola[keep_from:]
            self.env = self.env[keep_from:]
            self.ola_base = self.released
        needed_from = min(self.released, max(0, self.frames * HOP - HALF))
        if needed_from > self.audio_base:
            self.audio = self.audio[needed_from - self.audio_base:]
            self.audio_base = needed_from

    def push_block(self, samples: np.ndarray) -> tuple[np.ndarray, int, bool, float]:
        """Push exactly block_frames * HOP samples -> returns (wet_samples, out_start_sample, is_two_lane, infer_ms)."""
        out_start = self.released
        self.audio = np.concatenate([self.audio, np.asarray(samples, dtype=np.float32).reshape(-1)])
        total = self.audio_base + len(self.audio)
        limit = max(0, (total - HALF) // HOP + 1)

        any_two = False
        total_ms = 0.0
        while self.frames + self.block_frames <= limit:
            spectra = self._analyze(self.frames, self.block_frames)
            raw, is_two, dt_ms = self._run_block(spectra)
            any_two = any_two or is_two
            total_ms += dt_ms
            self.raw_buf.extend(raw)
            self.spec_buf.extend(spectra)
            self.frames += self.block_frames

        count = self.frames - self.lookahead - self.emitted
        if count > 0:
            self._synthesize(
                self.emitted,
                count,
                range(self.emitted + self.lookahead, self.emitted + self.lookahead + count),
            )
        out = self._release(self.emitted * HOP - HALF)
        self._trim()
        return out, out_start, any_two, total_ms


def _ring_write(ring: np.ndarray, pos: int, data: np.ndarray) -> None:
    """Write 1D float32/bool array into ring buffer at global sample index `pos` using slices only."""
    rlen = len(ring)
    n = len(data)
    if n == 0:
        return
    idx = pos % rlen
    first = min(n, rlen - idx)
    ring[idx : idx + first] = data[:first]
    rem = n - first
    if rem > 0:
        ring[:rem] = data[first:]


def _ring_fill(ring: np.ndarray, pos: int, n: int, val: bool) -> None:
    """Fill `n` slots of a 1D bool ring buffer starting at `pos` using slices only."""
    rlen = len(ring)
    if n <= 0:
        return
    idx = pos % rlen
    first = min(n, rlen - idx)
    ring[idx : idx + first] = val
    rem = n - first
    if rem > 0:
        ring[:rem] = val


def _ring_read(ring: np.ndarray, pos: int, n: int, out: np.ndarray) -> None:
    """Read `n` samples from ring buffer at global sample index `pos` into `out` using slices only."""
    rlen = len(ring)
    idx = pos % rlen
    first = min(n, rlen - idx)
    out[:first] = ring[idx : idx + first]
    rem = n - first
    if rem > 0:
        out[first:n] = ring[:rem]


def _ring_all_true(ring: np.ndarray, pos: int, n: int) -> bool:
    """Check if `n` contiguous slots starting at `pos` are all True using slices only."""
    if pos < 0 or n <= 0:
        return False
    rlen = len(ring)
    idx = pos % rlen
    first = min(n, rlen - idx)
    if not bool(ring[idx : idx + first].all()):
        return False
    rem = n - first
    if rem > 0:
        return bool(ring[:rem].all())
    return True


def _ring_contiguous_true(ring: np.ndarray, pos: int, max_n: int) -> int:
    """Count contiguous True slots starting at `pos` up to `max_n` (for queue status reporting)."""
    if pos < 0 or max_n <= 0:
        return 0
    rlen = len(ring)
    idx = pos % rlen
    first = min(max_n, rlen - idx)
    seg = ring[idx : idx + first]
    if not bool(seg.all()):
        return int(np.argmin(seg))
    rem = max_n - first
    if rem <= 0:
        return first
    seg2 = ring[:rem]
    if not bool(seg2.all()):
        return first + int(np.argmin(seg2))
    return max_n


class DryFallbackBridge:
    """Non-blocking timestamped ring-buffer bridge between audio callback and GPU worker.

    - dry and wet share global sample indices (timestamps).
    - Zero Python for-loops, zero deque.popleft(), zero np.concatenate in audio callback.
    - Smooth 30ms vectorized crossfade between time-aligned dry[t] and wet[t].
    """

    def __init__(self, block_samples: int, delay_samples: int, fade_samples: int = HOP * 3):
        self.block_samples = block_samples
        self.delay_samples = delay_samples
        self.fade_samples = max(1, fade_samples)
        self.ring_len = delay_samples + block_samples * 16
        self.lock = threading.Lock()

        self.dry_ring = np.zeros(self.ring_len, dtype=np.float32)
        self.wet_ring = np.zeros(self.ring_len, dtype=np.float32)
        self.wet_valid = np.zeros(self.ring_len, dtype=np.bool_)

        self.write_pos = 0
        self.read_pos = -delay_samples

        # Fixed pre-allocated input accumulator (no np.concatenate in callback)
        self.in_acc = np.zeros(block_samples, dtype=np.float32)
        self.in_acc_len = 0
        self.in_acc_start = 0
        self.in_queue: queue.Queue[tuple[int, np.ndarray]] = queue.Queue(maxsize=4)

        # Pre-allocated callback scratch buffers (sized lazily if callback n changes)
        self._dry_buf = np.zeros(HOP, dtype=np.float32)
        self._wet_buf = np.zeros(HOP, dtype=np.float32)
        self._out_buf = np.zeros(HOP, dtype=np.float32)
        self._ramp_idx = np.arange(1, HOP + 1, dtype=np.float32)

        self.wet_mix = 0.0  # 0.0 = dry, 1.0 = wet
        self.in_fallback = True
        self.prebuffering = True
        self.fallback_samples = 0
        self.total_samples = 0
        self.dropped_late_samples = 0
        self.dropped_input_blocks = 0
        self.in_peak = 0.0
        self.out_peak = 0.0
        self.dry_mode = False

    def _ensure_scratch(self, n: int) -> None:
        if len(self._dry_buf) != n:
            self._dry_buf = np.zeros(n, dtype=np.float32)
            self._wet_buf = np.zeros(n, dtype=np.float32)
            self._out_buf = np.zeros(n, dtype=np.float32)
            self._ramp_idx = np.arange(1, n + 1, dtype=np.float32)

    def _enqueue_block(self, start_sample: int, block: np.ndarray) -> None:
        try:
            self.in_queue.put_nowait((start_sample, block))
        except queue.Full:
            # Drop oldest queued block so latency stays bounded
            try:
                self.in_queue.get_nowait()
                self.dropped_input_blocks += 1
            except queue.Empty:
                pass
            try:
                self.in_queue.put_nowait((start_sample, block))
            except queue.Full:
                self.dropped_input_blocks += 1

    def process_audio_callback(self, indata: np.ndarray) -> np.ndarray:
        if indata.ndim > 1 and indata.shape[1] > 1:
            x = indata.mean(axis=1, dtype=np.float32)
        elif indata.ndim > 1:
            x = indata[:, 0]
        else:
            x = indata
        n = len(x)
        self._ensure_scratch(n)

        if n > 0:
            pk_in = float(np.max(np.abs(x)))
            if pk_in > self.in_peak:
                self.in_peak = pk_in

        # 1) Write input into timestamped dry ring buffer (slice copy only)
        _ring_write(self.dry_ring, self.write_pos, x)

        # 2) Accumulate fixed-size input block without np.concatenate
        rem_in = n
        off_in = 0
        while rem_in > 0:
            space = self.block_samples - self.in_acc_len
            take = min(rem_in, space)
            if self.in_acc_len == 0:
                self.in_acc_start = self.write_pos + off_in
            self.in_acc[self.in_acc_len : self.in_acc_len + take] = x[off_in : off_in + take]
            self.in_acc_len += take
            off_in += take
            rem_in -= take
            if self.in_acc_len == self.block_samples:
                self._enqueue_block(self.in_acc_start, self.in_acc.copy())
                self.in_acc_len = 0

        self.write_pos += n

        # 3) Read delay-aligned dry[read_pos : read_pos + n] (slice copy only)
        dry = self._dry_buf
        rpos = self.read_pos
        if rpos + n <= 0:
            dry.fill(0.0)
        elif rpos < 0:
            z = -rpos
            dry[:z] = 0.0
            _ring_read(self.dry_ring, 0, n - z, dry[z:])
        else:
            _ring_read(self.dry_ring, rpos, n, dry)

        if self.dry_mode:
            self.read_pos += n
            if n > 0:
                pk_out = float(np.max(np.abs(dry)))
                if pk_out > self.out_peak:
                    self.out_peak = pk_out
            return dry

        # 4) Read time-aligned wet[read_pos : read_pos + n] with hysteresis (slice ops only)
        wet = self._wet_buf
        resume_thresh = self.block_samples
        with self.lock:
            has_now = _ring_all_true(self.wet_valid, rpos, n)
            if self.prebuffering:
                if _ring_all_true(self.wet_valid, rpos, resume_thresh):
                    self.prebuffering = False
                    self.in_fallback = False
            elif self.in_fallback:
                if _ring_all_true(self.wet_valid, rpos, resume_thresh):
                    self.in_fallback = False
            elif not has_now:
                self.in_fallback = True

            use_wet = (not self.prebuffering) and (not self.in_fallback) and has_now
            if use_wet:
                _ring_read(self.wet_ring, rpos, n, wet)
                _ring_fill(self.wet_valid, rpos, n, False)
                target = 1.0
            else:
                # Clear consumed/expired slots so old samples are never reused
                if rpos >= 0:
                    _ring_fill(self.wet_valid, rpos, n, False)
                elif rpos + n > 0:
                    _ring_fill(self.wet_valid, 0, rpos + n, False)
                wet[:] = dry
                target = 0.0
                self.fallback_samples += n
            self.total_samples += n

        self.read_pos += n

        # 5) Vectorized crossfade between time-aligned dry[t] and wet[t] (zero Python loops)
        mix = self.wet_mix
        if mix == target:
            out = wet if target == 1.0 else dry
        else:
            step = 1.0 / self.fade_samples
            if target > mix:
                ramp = np.minimum(target, mix + self._ramp_idx * step)
            else:
                ramp = np.maximum(target, mix - self._ramp_idx * step)
            out = self._out_buf
            np.multiply(dry, 1.0 - ramp, out=out)
            out += wet * ramp
            self.wet_mix = float(ramp[-1]) if n > 0 else mix

        if n > 0:
            pk_out = float(np.max(np.abs(out)))
            if pk_out > self.out_peak:
                self.out_peak = pk_out
        return out

    def push_wet(self, out_start: int, samples: np.ndarray) -> None:
        """Write wet samples at their exact global output timestamp `out_start`."""
        n = len(samples)
        if n == 0:
            return
        s = np.asarray(samples, dtype=np.float32)
        with self.lock:
            rpos = self.read_pos
            end = out_start + n
            # Drop samples that already missed the playback deadline
            if end <= rpos:
                self.dropped_late_samples += n
                return
            if out_start < rpos:
                skip = rpos - out_start
                self.dropped_late_samples += skip
                s = s[skip:]
                out_start = rpos
                n = len(s)
            # Clamp to ring capacity so we never overwrite unread future slots far behind
            max_ahead = self.ring_len - self.block_samples
            if out_start - rpos >= max_ahead:
                self.dropped_late_samples += n
                return
            if out_start + n - rpos > max_ahead:
                keep = max_ahead - (out_start - rpos)
                s = s[:keep]
                n = keep
            _ring_write(self.wet_ring, out_start, s)
            _ring_fill(self.wet_valid, out_start, n, True)

    def wet_ahead_samples(self) -> int:
        with self.lock:
            return _ring_contiguous_true(self.wet_valid, self.read_pos, self.block_samples * 8)


def main() -> None:
    ap = argparse.ArgumentParser(description="Realtime 48kHz voice isolator demo with dry fallback.")
    ap.add_argument("--list-devices", action="store_true", help="List audio devices and exit")
    ap.add_argument("--in", dest="in_dev", type=int, default=None, help="Input device index")
    ap.add_argument("--out", dest="out_dev", type=int, default=None, help="Output device index")
    ap.add_argument("--backend", choices=("trt", "cuda_graph"), default="cuda_graph")
    ap.add_argument("--block-frames", type=int, choices=(4, 8), default=8)
    ap.add_argument("--lookahead", type=int, choices=LOOKAHEADS, default=2)
    ap.add_argument("--dry-only", action="store_true", help="Bypass model (delay-aligned dry)")
    ap.add_argument("--simulate-stall", type=float, default=0.0, help="Inject stall seconds every 5s to test fallback")
    args = ap.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    block_samples = args.block_frames * HOP
    # Align dry delay with streaming latency (~5824) + 2 blocks headroom (~7680) for jitter; 30ms crossfade
    delay_samples = N_FFT + HOP * args.lookahead + block_samples * 3
    bridge = DryFallbackBridge(block_samples=block_samples, delay_samples=delay_samples, fade_samples=HOP * 3)
    bridge.dry_mode = args.dry_only

    stop_ev = threading.Event()
    stats = {"1l": [], "2l": [], "last_print": time.perf_counter(), "last_stall": time.perf_counter()}

    if not args.dry_only:
        engine = StreamingIsolatorEngine(
            backend=args.backend,
            block_frames=args.block_frames,
            lookahead_frames=args.lookahead,
        )

        def worker():
            budget_ms = args.block_frames * 10.0
            stream_offset = 0  # maps engine-local released index -> global input sample index
            expected_in_pos = None
            while not stop_ev.is_set():
                try:
                    start_sample, chunk = bridge.in_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if args.simulate_stall > 0 and time.perf_counter() - stats["last_stall"] > 5.0:
                    print(f"[test] Simulating {args.simulate_stall:.2f}s GPU stall (expect smooth dry fallback)...")
                    time.sleep(args.simulate_stall)
                    stats["last_stall"] = time.perf_counter()
                if expected_in_pos is None:
                    stream_offset = start_sample
                elif start_sample != expected_in_pos:
                    # Input block(s) were dropped under extreme overload: realign offset
                    # so wet output always aligns to the exact same timestamp as dry.
                    stream_offset += start_sample - expected_in_pos
                expected_in_pos = start_sample + len(chunk)

                wet, out_start_local, is_two, dt_ms = engine.push_block(chunk)
                bridge.push_wet(out_start_local + stream_offset, wet)
                key = "2l" if is_two else "1l"
                stats[key].append(dt_ms)
                now = time.perf_counter()
                if now - stats["last_print"] >= 2.0:
                    stats["last_print"] = now
                    with bridge.lock:
                        fb = bridge.fallback_samples
                        tot = max(1, bridge.total_samples)
                        late = bridge.dropped_late_samples
                        din = bridge.dropped_input_blocks
                        bridge.fallback_samples = 0
                        bridge.total_samples = 0
                        bridge.dropped_late_samples = 0
                        bridge.dropped_input_blocks = 0
                    ahead = bridge.wet_ahead_samples()
                    m1 = f"{np.mean(stats['1l']):.1f}ms" if stats["1l"] else "-"
                    m2 = f"{np.mean(stats['2l']):.1f}ms" if stats["2l"] else "-"
                    stats["1l"].clear()
                    stats["2l"].clear()
                    in_db = 20.0 * np.log10(max(bridge.in_peak, 1e-6))
                    out_db = 20.0 * np.log10(max(bridge.out_peak, 1e-6))
                    bridge.in_peak = 0.0
                    bridge.out_peak = 0.0
                    print(
                        f"[status] in={in_db:5.1f}dB out={out_db:5.1f}dB | "
                        f"1L={m1} 2L={m2} (budget={budget_ms:.0f}ms) | "
                        f"wet_mix={bridge.wet_mix:.2f} ahead={ahead/SR*1000:.0f}ms | "
                        f"fallback={fb/tot*100:.1f}% late={late} drop_in={din}"
                    )

        wt = threading.Thread(target=worker, daemon=True)
        wt.start()
    else:
        print("[mode] dry-only bypass active")

    def callback(indata, outdata, frames, time_info, status):
        if status:
            print(f"[audio] {status}", file=sys.stderr)
        out = bridge.process_audio_callback(indata)
        outdata[:, 0] = out
        if outdata.shape[1] > 1:
            outdata[:, 1:] = out[:, None]

    print(
        f"[audio] Starting stream SR={SR}Hz, block={HOP} (10ms), "
        f"dry_delay={delay_samples/SR*1000:.1f}ms, backend={args.backend}, F={args.block_frames}"
    )
    print("[audio] Press Ctrl+C to stop.")
    try:
        in_info = sd.query_devices(args.in_dev, kind="input")
        out_info = sd.query_devices(args.out_dev, kind="output")
        in_ch = 2 if in_info["max_input_channels"] >= 2 else 1
        out_ch = 2 if out_info["max_output_channels"] >= 2 else 1
        with sd.Stream(
            samplerate=SR,
            blocksize=HOP,
            dtype="float32",
            channels=(in_ch, out_ch),
            device=(args.in_dev, args.out_dev),
            callback=callback,
        ):
            last_dry_print = time.perf_counter()
            while True:
                time.sleep(0.2)
                if args.dry_only and time.perf_counter() - last_dry_print >= 2.0:
                    last_dry_print = time.perf_counter()
                    in_db = 20.0 * np.log10(max(bridge.in_peak, 1e-6))
                    out_db = 20.0 * np.log10(max(bridge.out_peak, 1e-6))
                    bridge.in_peak = 0.0
                    bridge.out_peak = 0.0
                    print(f"[dry] in={in_db:5.1f}dB out={out_db:5.1f}dB")
    except KeyboardInterrupt:
        print("\n[audio] Stopping...")
    finally:
        stop_ev.set()


if __name__ == "__main__":
    main()
