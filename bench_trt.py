"""Benchmark TensorrtExecutionProvider (trt_fp16_enable=False) on unrolled models."""

from __future__ import annotations

import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np


def _setup_dlls():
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

if hasattr(ort, "preload_dlls"):
    try:
        ort.preload_dlls()
    except Exception as e:
        print(f"[warn] preload_dlls: {e}")

ROOT = Path(__file__).resolve().parent
UNROLLED_DIR = ROOT / "model" / "unrolled"
ORIG_MODEL = ROOT / "model" / "fp16" / "model.onnx"
CACHE_DIR = ROOT / "trt_cache"

BANDS, HEADS, HEAD_DIM, INNER, D_STATE, D_CONV = 46, 8, 64, 1024, 16, 3
ATTENTION_BLOCKS, MAMBA_BLOCKS = 4, 3
CAPACITY = 800
HOP_MS = 10.0


class FixedRunner:
    def __init__(self, session: ort.InferenceSession, block_frames: int, device: str = "cuda"):
        self.session = session
        self.block_frames = block_frames
        self.device = device

        self.spec_cpu = np.random.randn(1, 1025, block_frames, 2).astype(np.float32) * 0.1
        self.spec_val = ort.OrtValue.ortvalue_from_numpy(self.spec_cpu, device, 0)
        self.lookahead_cpu = np.array([1], dtype=np.int64)
        self.lookahead_val = ort.OrtValue.ortvalue_from_numpy(self.lookahead_cpu, device, 0)
        self.past_len_cpu = np.array([0], dtype=np.int64)
        self.past_len_val = ort.OrtValue.ortvalue_from_numpy(self.past_len_cpu, device, 0)

        self.raw_cpu = np.zeros((1, 1025, block_frames, 4), dtype=np.float32)
        self.raw_val = ort.OrtValue.ortvalue_from_numpy(self.raw_cpu, "cpu", 0)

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

    def _make_binding(self, lane):
        b = self.session.io_binding()
        b.bind_ortvalue_input("spec", self.spec_val)
        b.bind_ortvalue_input("lookahead_index", self.lookahead_val)
        b.bind_ortvalue_input("past_len", self.past_len_val)
        for i, (k, v) in enumerate(lane["in_attn"]):
            b.bind_ortvalue_input(f"past_key.{i}", k)
            b.bind_ortvalue_input(f"past_value.{i}", v)
        for j, (c, s) in enumerate(lane["in_mamba"]):
            b.bind_ortvalue_input(f"conv_state.{j}", c)
            b.bind_ortvalue_input(f"ssm_state.{j}", s)
        b.bind_ortvalue_output("raw", self.raw_val)
        for i, (k, v) in enumerate(lane["out_attn"]):
            b.bind_ortvalue_output(f"present_key.{i}", k)
            b.bind_ortvalue_output(f"present_value.{i}", v)
        for j, (c, s) in enumerate(lane["out_mamba"]):
            b.bind_ortvalue_output(f"conv_state_out.{j}", c)
            b.bind_ortvalue_output(f"ssm_state_out.{j}", s)
        return b

    def step_lane(self, lane_idx: int, past_len: int):
        self.spec_val.update_inplace(self.spec_cpu)
        self.past_len_cpu[0] = past_len
        self.past_len_val.update_inplace(self.past_len_cpu)
        self.session.run_with_iobinding(self.bindings[lane_idx])

    def copy_out_raw(self) -> np.ndarray:
        return self.raw_val.numpy().copy()


def bench_trt(bf: int, cuda_graph: bool = False, warmup: int = 8, iters: int = 50):
    block_ms = bf * HOP_MS
    model_path = UNROLLED_DIR / f"model_f{bf}.onnx"
    tag = f"f{bf}_fp32" + ("_cg" if cuda_graph else "")
    cache = CACHE_DIR / tag
    cache.mkdir(parents=True, exist_ok=True)

    trt_opts = {
        "trt_fp16_enable": "False",
        "trt_engine_cache_enable": "True",
        "trt_engine_cache_path": str(cache),
        "trt_max_workspace_size": str(2 * 1024 * 1024 * 1024),
        "trt_builder_optimization_level": "3",
    }
    if cuda_graph:
        trt_opts["trt_cuda_graph_enable"] = "True"

    providers = [
        ("TensorrtExecutionProvider", trt_opts),
        ("CUDAExecutionProvider", {"use_tf32": "0"}),
        "CPUExecutionProvider",
    ]

    print(f"\n--- TensorRT FP32 ({'CUDA Graph ON' if cuda_graph else 'standard'}) F={bf} ({block_ms:.0f} ms) ---")
    try:
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        t0 = time.perf_counter()
        sess = ort.InferenceSession(str(model_path), so, providers=providers)
        load_s = time.perf_counter() - t0
        active = sess.get_providers()
        print(f"  Loaded/built in {load_s:.2f}s | Active: {active}")
        if active[0] != "TensorrtExecutionProvider":
            print("  [FAIL] Fell back from TensorrtExecutionProvider")
            return None

        runner = FixedRunner(sess, bf, "cuda")
        t_w = time.perf_counter()
        for k in range(warmup):
            pl = (k * bf) % (CAPACITY - bf)
            runner.step_lane(0, pl)
            runner.step_lane(1, pl)
        print(f"  Warmup ({warmup}x 2-lane) in {time.perf_counter() - t_w:.2f}s")

        raw = runner.copy_out_raw()
        is_finite = bool(np.isfinite(raw).all())

        # Quick accuracy check vs CUDA FP32
        diff = None
        if not cuda_graph:
            so2 = ort.SessionOptions()
            s_ref = ort.InferenceSession(
                str(model_path),
                so2,
                providers=[("CUDAExecutionProvider", {"use_tf32": "0"}), "CPUExecutionProvider"],
            )
            r_ref = FixedRunner(s_ref, bf, "cuda")
            np.random.seed(123)
            test_spec = np.random.randn(1, 1025, bf, 2).astype(np.float32) * 0.1
            runner.spec_cpu[:] = test_spec
            r_ref.spec_cpu[:] = test_spec
            r_trt_cmp = FixedRunner(sess, bf, "cuda")
            r_trt_cmp.spec_cpu[:] = test_spec
            r_ref.step_lane(0, 0)
            r_trt_cmp.step_lane(0, 0)
            diff = float(np.abs(r_ref.copy_out_raw() - r_trt_cmp.copy_out_raw()).max())
            print(f"  Accuracy vs CUDA FP32 (step 0): max_abs_diff={diff:.3e}")

        t1s = []
        for k in range(iters):
            pl = ((k + 10) * bf) % (CAPACITY - bf)
            a = time.perf_counter()
            runner.step_lane(0, pl)
            t1s.append((time.perf_counter() - a) * 1000.0)

        t2s = []
        for k in range(iters):
            pl0 = ((k + 10) * bf) % (CAPACITY - bf)
            pl1 = ((k + 2) * bf) % (CAPACITY - bf)
            a = time.perf_counter()
            runner.step_lane(0, pl0)
            runner.step_lane(1, pl1)
            t2s.append((time.perf_counter() - a) * 1000.0)

        a1, a2 = np.array(t1s), np.array(t2s)
        m1, p1 = float(a1.mean()), float(np.percentile(a1, 95))
        m2, p2 = float(a2.mean()), float(np.percentile(a2, 95))
        r1, r2 = m1 / block_ms, m2 / block_ms
        print(f"  1-lane: mean={m1:6.2f} ms | p95={p1:6.2f} ms | RTF={r1:.3f} | headroom={block_ms - p1:+6.2f} ms")
        print(f"  2-lane: mean={m2:6.2f} ms | p95={p2:6.2f} ms | RTF={r2:.3f} | headroom={block_ms - p2:+6.2f} ms")
        print(f"  finite={is_finite}, max_abs={float(np.abs(raw).max()):.4f}")
        return (tag, bf, m1, p1, r1, m2, p2, r2, diff)
    except Exception as e:
        print(f"  [ERROR] {e}")
        traceback.print_exc(limit=3)
        return None


def main():
    print("ORT:", ort.__version__, "| Providers:", ort.get_available_providers())
    args = sys.argv[1:]
    bfs = [int(a) for a in args if a.isdigit()] or [4, 8]
    use_cg = "cg" in args

    results = []
    for bf in bfs:
        r = bench_trt(bf, cuda_graph=use_cg)
        if r:
            results.append(r)

    if results:
        print("\n=== TENSORRT SUMMARY ===")
        print(f"{'Config':<14} {'bf':>3} {'ms':>4} | {'1L mean':>8} {'1L p95':>8} {'1L RTF':>7} | {'2L mean':>8} {'2L p95':>8} {'2L RTF':>7}")
        print("-" * 82)
        for tag, bf, m1, p1, r1, m2, p2, r2, _ in results:
            print(f"{tag:<14} {bf:>3} {bf*10:>4} | {m1:>7.2f}  {p1:>7.2f}  {r1:>6.3f}  | {m2:>7.2f}  {p2:>7.2f}  {r2:>6.3f}")


if __name__ == "__main__":
    main()
