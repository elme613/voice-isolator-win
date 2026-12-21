"""Benchmark 2-lane acceleration strategies on RTX 3090:
1. Sequential 2-lane (current Rust baseline: 1 session, 1 stream, 4 graph IDs)
2. Parallel 2-lane (2 sessions, 2 threads, CUDA Graph enabled)
3. TF32=1 vs TF32=0 speed and numerical diff
"""
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import onnxruntime as ort

ort.preload_dlls()

MODEL_F8 = "model/unrolled/model_f8.onnx"
BANDS, HEADS, CAP, HEAD_DIM = 46, 8, 800, 64
INNER, D_CONV, D_STATE = 1024, 3, 16


def make_session(model_path: str, use_tf32: bool = False):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    prov = (
        "CUDAExecutionProvider",
        {
            "use_tf32": "1" if use_tf32 else "0",
            "enable_cuda_graph": "1",
        },
    )
    return ort.InferenceSession(model_path, sess_options=so, providers=[prov])


def make_lane_binding(sess: ort.InferenceSession, F: int, graph_id: str, spec_val: np.ndarray, past_len: int):
    spec = ort.OrtValue.ortvalue_from_numpy(spec_val, "cuda", 0)
    la = ort.OrtValue.ortvalue_from_numpy(np.array([1], dtype=np.int64), "cuda", 0)
    pl = ort.OrtValue.ortvalue_from_numpy(np.array([past_len], dtype=np.int64), "cuda", 0)
    raw = ort.OrtValue.ortvalue_from_shape_and_type((1, 1025, F, 4), np.float32, "cuda", 0)

    b = sess.io_binding()
    b.bind_ortvalue_input("spec", spec)
    b.bind_ortvalue_input("lookahead_index", la)
    b.bind_ortvalue_input("past_len", pl)
    b.bind_ortvalue_output("raw", raw)

    keep = [spec, la, pl, raw]
    for i in range(4):
        pk = ort.OrtValue.ortvalue_from_numpy(np.zeros((BANDS, HEADS, CAP, HEAD_DIM), dtype=np.float32), "cuda", 0)
        pv = ort.OrtValue.ortvalue_from_numpy(np.zeros((BANDS, HEADS, CAP, HEAD_DIM), dtype=np.float32), "cuda", 0)
        ok = ort.OrtValue.ortvalue_from_shape_and_type((BANDS, HEADS, CAP, HEAD_DIM), np.float32, "cuda", 0)
        ov = ort.OrtValue.ortvalue_from_shape_and_type((BANDS, HEADS, CAP, HEAD_DIM), np.float32, "cuda", 0)
        b.bind_ortvalue_input(f"past_key.{i}", pk)
        b.bind_ortvalue_input(f"past_value.{i}", pv)
        b.bind_ortvalue_output(f"present_key.{i}", ok)
        b.bind_ortvalue_output(f"present_value.{i}", ov)
        keep.extend([pk, pv, ok, ov])
    for i in range(3):
        c = ort.OrtValue.ortvalue_from_numpy(np.zeros((BANDS, INNER, D_CONV), dtype=np.float32), "cuda", 0)
        s = ort.OrtValue.ortvalue_from_numpy(np.zeros((BANDS, INNER, D_STATE), dtype=np.float32), "cuda", 0)
        oc = ort.OrtValue.ortvalue_from_shape_and_type((BANDS, INNER, D_CONV), np.float32, "cuda", 0)
        os_ = ort.OrtValue.ortvalue_from_shape_and_type((BANDS, INNER, D_STATE), np.float32, "cuda", 0)
        b.bind_ortvalue_input(f"conv_state.{i}", c)
        b.bind_ortvalue_input(f"ssm_state.{i}", s)
        b.bind_ortvalue_output(f"conv_state_out.{i}", oc)
        b.bind_ortvalue_output(f"ssm_state_out.{i}", os_)
        keep.extend([c, s, oc, os_])

    ro = ort.RunOptions()
    ro.add_run_config_entry("gpu_graph_id", graph_id)
    return b, ro, raw, keep


def bench_seq(sess, F=8, iters=30, label="seq"):
    rng = np.random.default_rng(42)
    spec_val = rng.standard_normal((1, 1025, F, 2), dtype=np.float32) * 0.1
    b0, ro0, raw0, k0 = make_lane_binding(sess, F, "0", spec_val, 600)
    b1, ro1, raw1, k1 = make_lane_binding(sess, F, "1", spec_val, 40)

    # Warmup
    for _ in range(5):
        sess.run_with_iobinding(b0, ro0)
        sess.run_with_iobinding(b1, ro1)
    b0.synchronize_outputs()
    b1.synchronize_outputs()

    t1s, t2s = [], []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run_with_iobinding(b0, ro0)
        b0.synchronize_outputs()
        t1s.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        sess.run_with_iobinding(b0, ro0)
        sess.run_with_iobinding(b1, ro1)
        b0.synchronize_outputs()
        b1.synchronize_outputs()
        t2s.append((time.perf_counter() - t0) * 1000.0)

    out0 = raw0.numpy().copy()
    print(f"[{label}] 1L mean={np.mean(t1s):.2f}ms p95={np.percentile(t1s,95):.2f}ms | 2L mean={np.mean(t2s):.2f}ms p95={np.percentile(t2s,95):.2f}ms")
    return out0, float(np.mean(t1s)), float(np.mean(t2s))


def bench_parallel_2sess(F=8, iters=30):
    s0 = make_session(MODEL_F8, use_tf32=False)
    s1 = make_session(MODEL_F8, use_tf32=False)
    rng = np.random.default_rng(42)
    spec_val = rng.standard_normal((1, 1025, F, 2), dtype=np.float32) * 0.1
    b0, ro0, raw0, k0 = make_lane_binding(s0, F, "0", spec_val, 600)
    b1, ro1, raw1, k1 = make_lane_binding(s1, F, "0", spec_val, 40)

    def run_a():
        s0.run_with_iobinding(b0, ro0)
        b0.synchronize_outputs()

    def run_b():
        s1.run_with_iobinding(b1, ro1)
        b1.synchronize_outputs()

    # Warmup sequentially first (CUDA graph capture cannot overlap across threads)
    for _ in range(3):
        run_a()
    for _ in range(3):
        run_b()

    with ThreadPoolExecutor(max_workers=2) as ex:
        for _ in range(3):
            fa = ex.submit(run_a)
            fb = ex.submit(run_b)
            fa.result()
            fb.result()

        t2s = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fa = ex.submit(run_a)
            fb = ex.submit(run_b)
            fa.result()
            fb.result()
            t2s.append((time.perf_counter() - t0) * 1000.0)

    print(f"[parallel-2sess] 2L mean={np.mean(t2s):.2f}ms p95={np.percentile(t2s,95):.2f}ms")
    return float(np.mean(t2s))


if __name__ == "__main__":
    print("Loading TF32=0 session...")
    s_fp32 = make_session(MODEL_F8, use_tf32=False)
    ref_out, m1_fp32, m2_fp32 = bench_seq(s_fp32, F=8, iters=25, label="seq-tf32=0")
    del s_fp32

    print("Loading TF32=1 session...")
    s_tf32 = make_session(MODEL_F8, use_tf32=True)
    tf32_out, m1_tf32, m2_tf32 = bench_seq(s_tf32, F=8, iters=25, label="seq-tf32=1")
    diff = np.max(np.abs(ref_out - tf32_out))
    print(f"[TF32 diff] max_abs={diff:.6e} mean_abs={np.mean(np.abs(ref_out - tf32_out)):.6e}")
    del s_tf32

    print("Benchmarking 2 parallel sessions (2 CUDA streams)...")
    m2_par = bench_parallel_2sess(F=8, iters=25)
    print(f"Summary: seq2L={m2_fp32:.2f}ms | par2L={m2_par:.2f}ms (speedup={m2_fp32/m2_par:.2f}x) | tf32_2L={m2_tf32:.2f}ms")
