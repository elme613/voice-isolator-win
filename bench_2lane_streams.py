"""True 2-stream parallel CUDA Graph benchmark using separate cudaStreamCreateWithFlags streams."""
import ctypes
import glob
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import onnx
import onnxruntime as ort

ort.preload_dlls()

MODEL_F8 = "model/unrolled/model_f8.onnx"
BANDS, HEADS, CAP, HEAD_DIM = 46, 8, 800, 64
INNER, D_CONV, D_STATE = 1024, 3, 16


def load_cudart():
    matches = glob.glob(".venv/Lib/site-packages/nvidia/**/cudart64_*.dll", recursive=True)
    if not matches:
        raise RuntimeError("cudart64_*.dll not found")
    lib = ctypes.CDLL(os.path.abspath(matches[0]))
    lib.cudaStreamCreateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
    lib.cudaStreamCreateWithFlags.restype = ctypes.c_int
    lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
    lib.cudaStreamDestroy.restype = ctypes.c_int
    return lib


def make_stream(cudart):
    s = ctypes.c_void_p()
    rc = cudart.cudaStreamCreateWithFlags(ctypes.byref(s), 1)  # cudaStreamNonBlocking
    assert rc == 0, f"cudaStreamCreateWithFlags failed: {rc}"
    return s


def make_session(model_path: str, stream_ptr: int, use_tf32: bool = False):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    prov = (
        "CUDAExecutionProvider",
        {
            "use_tf32": "1" if use_tf32 else "0",
            "enable_cuda_graph": "1",
            "user_compute_stream": str(stream_ptr),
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


if __name__ == "__main__":
    m = onnx.load(MODEL_F8, load_external_data=False)
    cnt = Counter(n.op_type for n in m.graph.node)
    print("Top ops:", cnt.most_common(12))

    cudart = load_cudart()
    st_a = make_stream(cudart)
    st_b = make_stream(cudart)

    s_seq = make_session(MODEL_F8, st_a.value, use_tf32=False)
    rng = np.random.default_rng(42)
    spec_val = rng.standard_normal((1, 1025, 8, 2), dtype=np.float32) * 0.1
    b0, ro0, raw0, k0 = make_lane_binding(s_seq, 8, "0", spec_val, 600)
    b1, ro1, raw1, k1 = make_lane_binding(s_seq, 8, "1", spec_val, 40)

    # Warmup seq
    for _ in range(5):
        s_seq.run_with_iobinding(b0, ro0)
        s_seq.run_with_iobinding(b1, ro1)
    b0.synchronize_outputs()
    b1.synchronize_outputs()

    t1s, t2s = [], []
    for _ in range(25):
        t0 = time.perf_counter()
        s_seq.run_with_iobinding(b0, ro0)
        b0.synchronize_outputs()
        t1s.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        s_seq.run_with_iobinding(b0, ro0)
        s_seq.run_with_iobinding(b1, ro1)
        b0.synchronize_outputs()
        b1.synchronize_outputs()
        t2s.append((time.perf_counter() - t0) * 1000.0)

    print(f"[seq-1stream] 1L mean={np.mean(t1s):.2f}ms p95={np.percentile(t1s,95):.2f}ms | 2L mean={np.mean(t2s):.2f}ms p95={np.percentile(t2s,95):.2f}ms")

    # Separate session on st_b
    s_b = make_session(MODEL_F8, st_b.value, use_tf32=False)
    bb, rob, rawb, kb = make_lane_binding(s_b, 8, "2", spec_val, 40)

    def run_a():
        s_seq.run_with_iobinding(b0, ro0)
        b0.synchronize_outputs()

    def run_b():
        s_b.run_with_iobinding(bb, rob)
        bb.synchronize_outputs()

    # Warmup sequentially ON THE EXACT WORKER THREADS (ORT binds graph state cleanly)
    with ThreadPoolExecutor(max_workers=2) as ex:
        ex.submit(run_a).result()
        ex.submit(run_a).result()
        ex.submit(run_b).result()
        ex.submit(run_b).result()
        # Extra warmup without overlap
        for _ in range(2):
            ex.submit(run_a).result()
        for _ in range(2):
            ex.submit(run_b).result()

        t2p = []
        for _ in range(25):
            t0 = time.perf_counter()
            fa = ex.submit(run_a)
            fb = ex.submit(run_b)
            fa.result()
            fb.result()
            t2p.append((time.perf_counter() - t0) * 1000.0)

    print(f"[par-2stream] 2L mean={np.mean(t2p):.2f}ms p95={np.percentile(t2p,95):.2f}ms | speedup={np.mean(t2s)/np.mean(t2p):.2f}x")
    cudart.cudaStreamDestroy(st_a)
    cudart.cudaStreamDestroy(st_b)
