"""Benchmark moonbox-dev/voice-isolator-realtime-ONNX on Windows.

Measures 1-lane (normal) and 2-lane (crossfade) inference times:
- CUDAExecutionProvider (use_tf32=0)
- CUDAExecutionProvider (use_tf32=0, enable_cuda_graph=1) with pinned IO buffers
- TensorrtExecutionProvider (trt_fp16_enable=False) if runtime libraries are available
- CPUExecutionProvider (threads=8, block_frames=8)
"""

from __future__ import annotations

import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import onnxruntime as ort

# Preload NVIDIA CUDA/cuDNN DLLs installed via pip/uv wheels on Windows
if hasattr(ort, "preload_dlls"):
    try:
        ort.preload_dlls()
    except Exception as e:
        print(f"[warn] ort.preload_dlls() failed: {e}")

MODEL_PATH = Path(__file__).resolve().parent / "model" / "fp16" / "model.onnx"
BANDS, HEADS, HEAD_DIM, INNER, D_STATE, D_CONV = 46, 8, 64, 1024, 16, 3
ATTENTION_BLOCKS, MAMBA_BLOCKS = 4, 3
CAPACITY = 800
HOP_MS = 10.0  # 480 / 48000 = 10 ms per frame


def make_session(providers, intra_op_threads: int = 0):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if intra_op_threads > 0:
        so.intra_op_num_threads = intra_op_threads
        so.inter_op_num_threads = 1
    return ort.InferenceSession(str(MODEL_PATH), so, providers=providers)


class FixedRunner:
    """Reusable IO-binding runner with pre-allocated ping-pong buffers (CUDA Graph friendly)."""

    def __init__(self, session: ort.InferenceSession, block_frames: int, device: str):
        self.session = session
        self.block_frames = block_frames
        self.device = device
        self.output_names = [o.name for o in session.get_outputs()]

        # Inputs stored on device for minimal H2D overhead and fixed addresses
        self.spec_cpu = np.random.randn(1, 1025, block_frames, 2).astype(np.float32) * 0.1
        self.spec_val = ort.OrtValue.ortvalue_from_numpy(self.spec_cpu, device, 0)
        self.lookahead_cpu = np.array([1], dtype=np.int64)  # 2 frames (20ms)
        self.lookahead_val = ort.OrtValue.ortvalue_from_numpy(self.lookahead_cpu, device, 0)
        self.past_len_cpu = np.array([0], dtype=np.int64)
        self.past_len_val = ort.OrtValue.ortvalue_from_numpy(self.past_len_cpu, device, 0)

        # Output raw buffer
        self.raw_cpu = np.zeros((1, 1025, block_frames, 4), dtype=np.float32)
        self.raw_val = ort.OrtValue.ortvalue_from_numpy(self.raw_cpu, "cpu", 0)

        # Double-buffered states for 2 independent lanes
        self.lanes = [self._alloc_lane() for _ in range(2)]
        self.bindings = [self._make_binding(lane) for lane in self.lanes]

    def _zeros(self, shape):
        return ort.OrtValue.ortvalue_from_numpy(np.zeros(shape, np.float32), self.device, 0)

    def _alloc_lane(self):
        return {
            "in_attn": [
                (self._zeros((BANDS, HEADS, CAPACITY, HEAD_DIM)),
                 self._zeros((BANDS, HEADS, CAPACITY, HEAD_DIM)))
                for _ in range(ATTENTION_BLOCKS)
            ],
            "out_attn": [
                (self._zeros((BANDS, HEADS, CAPACITY, HEAD_DIM)),
                 self._zeros((BANDS, HEADS, CAPACITY, HEAD_DIM)))
                for _ in range(ATTENTION_BLOCKS)
            ],
            "in_mamba": [
                (self._zeros((BANDS, INNER, D_CONV)),
                 self._zeros((BANDS, INNER, D_STATE)))
                for _ in range(MAMBA_BLOCKS)
            ],
            "out_mamba": [
                (self._zeros((BANDS, INNER, D_CONV)),
                 self._zeros((BANDS, INNER, D_STATE)))
                for _ in range(MAMBA_BLOCKS)
            ],
        }

    def _make_binding(self, lane, swap: bool = False):
        b = self.session.io_binding()
        b.bind_ortvalue_input("spec", self.spec_val)
        b.bind_ortvalue_input("lookahead_index", self.lookahead_val)
        b.bind_ortvalue_input("past_len", self.past_len_val)

        in_attn = lane["out_attn"] if swap else lane["in_attn"]
        out_attn = lane["in_attn"] if swap else lane["out_attn"]
        in_mamba = lane["out_mamba"] if swap else lane["in_mamba"]
        out_mamba = lane["in_mamba"] if swap else lane["out_mamba"]

        for i, (k, v) in enumerate(in_attn):
            b.bind_ortvalue_input(f"past_key.{i}", k)
            b.bind_ortvalue_input(f"past_value.{i}", v)
        for j, (c, s) in enumerate(in_mamba):
            b.bind_ortvalue_input(f"conv_state.{j}", c)
            b.bind_ortvalue_input(f"ssm_state.{j}", s)

        b.bind_ortvalue_output("raw", self.raw_val)
        for i, (k, v) in enumerate(out_attn):
            b.bind_ortvalue_output(f"present_key.{i}", k)
            b.bind_ortvalue_output(f"present_value.{i}", v)
        for j, (c, s) in enumerate(out_mamba):
            b.bind_ortvalue_output(f"conv_state_out.{j}", c)
            b.bind_ortvalue_output(f"ssm_state_out.{j}", s)
        return b

    def step_lane(self, lane_idx: int, past_len: int, include_h2d: bool = True):
        if include_h2d:
            self.spec_val.update_inplace(self.spec_cpu)
            self.past_len_cpu[0] = past_len
            self.past_len_val.update_inplace(self.past_len_cpu)
        self.session.run_with_iobinding(self.bindings[lane_idx])

    def copy_out_raw(self) -> np.ndarray:
        return self.raw_val.numpy().copy()


def bench_config(
    label: str,
    providers,
    block_frames_list: list[int],
    warmup: int = 5,
    iters: int = 30,
    intra_op_threads: int = 0,
):
    print(f"\n{'=' * 72}")
    print(f"Backend: {label}")
    print(f"Providers: {providers}")
    print(f"{'=' * 72}")

    try:
        t0 = time.perf_counter()
        sess = make_session(providers, intra_op_threads=intra_op_threads)
        load_s = time.perf_counter() - t0
    except Exception as e:
        print(f"[SKIP/FAIL] Could not create session: {e}")
        return None

    active = sess.get_providers()
    print(f"Session created in {load_s:.2f}s | Active providers: {active}")
    wanted_first = providers[0] if isinstance(providers[0], str) else providers[0][0]
    if active[0] != wanted_first:
        print(f"[FAIL] Requested {wanted_first} but fell back to {active[0]}; skipping.")
        return None
    device = "cuda" if active[0] in ("CUDAExecutionProvider", "TensorrtExecutionProvider") else "cpu"

    results = {}
    for bf in block_frames_list:
        block_ms = bf * HOP_MS
        print(f"\n--- block_frames={bf} ({block_ms:.0f} ms audio) ---")
        try:
            runner = FixedRunner(sess, bf, device)
            # Warmup (important for CUDA kernels, CUDA Graph capture, and TensorRT engine build)
            t_w = time.perf_counter()
            for k in range(warmup):
                pl = (k * bf) % (CAPACITY - bf)
                runner.step_lane(0, pl)
                runner.step_lane(1, pl)
            w_s = time.perf_counter() - t_w
            print(f"  Warmup ({warmup}x 2-lane) done in {w_s:.2f}s")

            # Verify output is finite
            raw_sample = runner.copy_out_raw()
            is_finite = bool(np.isfinite(raw_sample).all())
            max_abs = float(np.abs(raw_sample).max())

            # Measure 1-lane
            times_1 = []
            for k in range(iters):
                pl = ((k + 10) * bf) % (CAPACITY - bf)
                t1 = time.perf_counter()
                runner.step_lane(0, pl)
                t2 = time.perf_counter()
                times_1.append((t2 - t1) * 1000.0)

            # Measure 2-lane (crossfade spike)
            times_2 = []
            for k in range(iters):
                pl0 = ((k + 10) * bf) % (CAPACITY - bf)
                pl1 = ((k + 2) * bf) % (CAPACITY - bf)
                t1 = time.perf_counter()
                runner.step_lane(0, pl0)
                runner.step_lane(1, pl1)
                t2 = time.perf_counter()
                times_2.append((t2 - t1) * 1000.0)

            a1 = np.array(times_1)
            a2 = np.array(times_2)
            m1, p95_1 = float(a1.mean()), float(np.percentile(a1, 95))
            m2, p95_2 = float(a2.mean()), float(np.percentile(a2, 95))
            rtf1, rtf2 = m1 / block_ms, m2 / block_ms

            print(
                f"  1-lane: mean={m1:6.2f} ms | p95={p95_1:6.2f} ms | RTF={rtf1:.3f} | "
                f"headroom={block_ms - p95_1:+6.2f} ms"
            )
            print(
                f"  2-lane: mean={m2:6.2f} ms | p95={p95_2:6.2f} ms | RTF={rtf2:.3f} | "
                f"headroom={block_ms - p95_2:+6.2f} ms"
            )
            print(f"  Output check: finite={is_finite}, max_abs={max_abs:.4f}")

            results[bf] = {
                "1lane": (m1, p95_1, rtf1),
                "2lane": (m2, p95_2, rtf2),
                "finite": is_finite,
                "max_abs": max_abs,
                "raw_sample": raw_sample,
            }
        except Exception as e:
            print(f"  [ERROR] block_frames={bf} failed: {e}")
            traceback.print_exc(limit=3)
            results[bf] = None
    return results


def main():
    print(f"Python: {sys.version.split()[0]}")
    print(f"ORT: {ort.__version__}")
    print(f"Available providers: {ort.get_available_providers()}")
    print(f"Model: {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")

    only = set(sys.argv[1:])

    all_res = {}
    if not only or "cuda" in only:
        all_res["cuda_tf32_off"] = bench_config(
            "CUDAExecutionProvider (use_tf32=0)",
            [("CUDAExecutionProvider", {"use_tf32": "0"}), "CPUExecutionProvider"],
            [2, 4, 8],
            warmup=5,
            iters=30,
        )

    if not only or "cuda_graph" in only:
        all_res["cuda_graph"] = bench_config(
            "CUDAExecutionProvider (use_tf32=0, enable_cuda_graph=1)",
            [
                ("CUDAExecutionProvider", {"use_tf32": "0", "enable_cuda_graph": "1"}),
                "CPUExecutionProvider",
            ],
            [2, 4, 8],
            warmup=5,
            iters=30,
        )

    if not only or "trt" in only:
        if "TensorrtExecutionProvider" in ort.get_available_providers():
            cache_dir = Path(__file__).resolve().parent / "trt_cache"
            cache_dir.mkdir(exist_ok=True)
            all_res["trt_fp32"] = bench_config(
                "TensorrtExecutionProvider (trt_fp16_enable=False)",
                [
                    (
                        "TensorrtExecutionProvider",
                        {
                            "trt_fp16_enable": "False",
                            "trt_engine_cache_enable": "True",
                            "trt_engine_cache_path": str(cache_dir),
                        },
                    ),
                    ("CUDAExecutionProvider", {"use_tf32": "0"}),
                    "CPUExecutionProvider",
                ],
                [2, 4, 8],
                warmup=3,
                iters=30,
            )

    if not only or "cpu" in only:
        all_res["cpu_8t"] = bench_config(
            "CPUExecutionProvider (threads=8)",
            ["CPUExecutionProvider"],
            [8],
            warmup=1,
            iters=3,
            intra_op_threads=8,
        )

    print("\n\n=== SUMMARY TABLE (mean / p95 / RTF) ===")
    print(f"{'Backend':<20} {'bf':>3} {'ms':>4} | {'1L mean':>8} {'1L p95':>8} {'1L RTF':>7} | {'2L mean':>8} {'2L p95':>8} {'2L RTF':>7}")
    print("-" * 88)
    for name, res in all_res.items():
        if not res:
            continue
        for bf, d in res.items():
            if not d:
                continue
            m1, p1, r1 = d["1lane"]
            m2, p2, r2 = d["2lane"]
            print(
                f"{name:<20} {bf:>3} {bf*10:>4} | "
                f"{m1:>7.2f}  {p1:>7.2f}  {r1:>6.3f}  | "
                f"{m2:>7.2f}  {p2:>7.2f}  {r2:>6.3f}"
            )


if __name__ == "__main__":
    main()
