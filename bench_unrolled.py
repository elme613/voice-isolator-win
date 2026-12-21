"""Benchmark unrolled ONNX models (no Scan control flow) with CUDA and CUDA Graph."""

from __future__ import annotations

import time
import traceback
from pathlib import Path

import numpy as np
import onnxruntime as ort

if hasattr(ort, "preload_dlls"):
    ort.preload_dlls()

ROOT = Path(__file__).resolve().parent
ORIG_MODEL = ROOT / "model" / "fp16" / "model.onnx"
UNROLLED_DIR = ROOT / "model" / "unrolled"

BANDS, HEADS, HEAD_DIM, INNER, D_STATE, D_CONV = 46, 8, 64, 1024, 16, 3
ATTENTION_BLOCKS, MAMBA_BLOCKS = 4, 3
CAPACITY = 800
HOP_MS = 10.0


def make_session(model_path: Path, providers):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path), so, providers=providers)


class FixedRunner:
    def __init__(self, session: ort.InferenceSession, block_frames: int, device: str):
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


def verify_accuracy(bf: int):
    np.random.seed(42)
    s_orig = make_session(ORIG_MODEL, [("CUDAExecutionProvider", {"use_tf32": "0"}), "CPUExecutionProvider"])
    s_unrl = make_session(UNROLLED_DIR / f"model_f{bf}.onnx", [("CUDAExecutionProvider", {"use_tf32": "0"}), "CPUExecutionProvider"])
    r_orig = FixedRunner(s_orig, bf, "cuda")
    r_unrl = FixedRunner(s_unrl, bf, "cuda")
    # Share identical spec
    r_unrl.spec_cpu[:] = r_orig.spec_cpu
    r_orig.step_lane(0, 0)
    r_unrl.step_lane(0, 0)
    diff = float(np.abs(r_orig.copy_out_raw() - r_unrl.copy_out_raw()).max())
    print(f"  [verify F={bf}] max_abs_diff vs original Scan model: {diff:.3e}")


def bench_one(label: str, providers, block_frames_list: list[int], warmup: int = 8, iters: int = 50):
    print(f"\n{'=' * 72}")
    print(f"{label}")
    print(f"{'=' * 72}")
    results = {}
    for bf in block_frames_list:
        block_ms = bf * HOP_MS
        model_path = UNROLLED_DIR / f"model_f{bf}.onnx"
        print(f"\n--- unrolled F={bf} ({block_ms:.0f} ms audio) ---")
        try:
            t0 = time.perf_counter()
            sess = make_session(model_path, providers)
            active = sess.get_providers()
            print(f"  Loaded in {time.perf_counter() - t0:.2f}s | Active: {active}")
            if active[0] != "CUDAExecutionProvider":
                print("  [FAIL] Not on CUDAExecutionProvider")
                continue

            runner = FixedRunner(sess, bf, "cuda")
            t_w = time.perf_counter()
            for k in range(warmup):
                pl = (k * bf) % (CAPACITY - bf)
                runner.step_lane(0, pl)
                runner.step_lane(1, pl)
            print(f"  Warmup ({warmup}x 2-lane) in {time.perf_counter() - t_w:.2f}s")

            raw = runner.copy_out_raw()
            is_finite = bool(np.isfinite(raw).all())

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
            results[bf] = (m1, p1, r1, m2, p2, r2)
        except Exception as e:
            print(f"  [ERROR] {e}")
            traceback.print_exc(limit=2)
    return results


def main():
    verify_accuracy(4)
    r_cuda = bench_one(
        "Unrolled CUDAExecutionProvider (use_tf32=0)",
        [("CUDAExecutionProvider", {"use_tf32": "0"}), "CPUExecutionProvider"],
        [2, 4, 8],
    )
    r_graph = bench_one(
        "Unrolled CUDAExecutionProvider (use_tf32=0, enable_cuda_graph=1)",
        [("CUDAExecutionProvider", {"use_tf32": "0", "enable_cuda_graph": "1"}), "CPUExecutionProvider"],
        [2, 4, 8],
    )

    print("\n\n=== UNROLLED SUMMARY TABLE ===")
    print(f"{'Backend':<20} {'bf':>3} {'ms':>4} | {'1L mean':>8} {'1L p95':>8} {'1L RTF':>7} | {'2L mean':>8} {'2L p95':>8} {'2L RTF':>7}")
    print("-" * 88)
    for name, res in [("unrolled_cuda", r_cuda), ("unrolled_cuda_graph", r_graph)]:
        for bf, (m1, p1, r1, m2, p2, r2) in res.items():
            print(
                f"{name:<20} {bf:>3} {bf*10:>4} | "
                f"{m1:>7.2f}  {p1:>7.2f}  {r1:>6.3f}  | "
                f"{m2:>7.2f}  {p2:>7.2f}  {r2:>6.3f}"
            )


if __name__ == "__main__":
    main()
