"""Benchmark:
1. Build model_f4_fp32w.onnx (fold fp16->fp32 Cast nodes).
2. Measure model_f4 vs model_f4_fp32w (tf32=0 and tf32=1).
3. Multi-step streaming drift check: model_f8_fp32w tf32=1 vs tf32=0 over 40 steps (3.2s).
"""
import time
import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort

ort.preload_dlls()

BANDS, HEADS, CAP, HEAD_DIM = 46, 8, 800, 64
INNER, D_CONV, D_STATE = 1024, 3, 16


def build_fp32w(src, dst):
    m = onnx.load(src)
    fp16_inits = {i.name: i for i in m.graph.initializer if i.data_type == onnx.TensorProto.FLOAT16}
    to_remove = []
    for n in m.graph.node:
        if n.op_type == "Cast" and n.input[0] in fp16_inits:
            to_attr = next((a.i for a in n.attribute if a.name == "to"), None)
            if to_attr == onnx.TensorProto.FLOAT:
                arr = numpy_helper.to_array(fp16_inits[n.input[0]]).astype(np.float32)
                m.graph.initializer.append(numpy_helper.from_array(arr, name=n.output[0]))
                to_remove.append(n)
    keep = [n for n in m.graph.node if n not in to_remove]
    del m.graph.node[:]
    m.graph.node.extend(keep)
    onnx.save(m, dst)
    print(f"Folded {len(to_remove)} Cast nodes: {src} -> {dst}")


def make_session(path, use_tf32):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        path,
        sess_options=so,
        providers=[("CUDAExecutionProvider", {"use_tf32": "1" if use_tf32 else "0", "enable_cuda_graph": "1"})],
    )


def make_lane(sess, F, graph_id, past_len):
    spec = ort.OrtValue.ortvalue_from_numpy(np.zeros((1, 1025, F, 2), dtype=np.float32), "cuda", 0)
    la = ort.OrtValue.ortvalue_from_numpy(np.array([1], dtype=np.int64), "cuda", 0)
    pl = ort.OrtValue.ortvalue_from_numpy(np.array([past_len], dtype=np.int64), "cuda", 0)
    raw = ort.OrtValue.ortvalue_from_shape_and_type((1, 1025, F, 4), np.float32, "cuda", 0)
    b = sess.io_binding()
    b.bind_ortvalue_input("spec", spec)
    b.bind_ortvalue_input("lookahead_index", la)
    b.bind_ortvalue_input("past_len", pl)
    b.bind_ortvalue_output("raw", raw)
    states_in = []
    states_out = []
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
        states_in.extend([pk, pv])
        states_out.extend([ok, ov])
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
        states_in.extend([c, s])
        states_out.extend([oc, os_])
        keep.extend([c, s, oc, os_])
    ro = ort.RunOptions()
    ro.add_run_config_entry("gpu_graph_id", graph_id)
    return b, ro, spec, pl, raw, states_in, states_out, keep


def bench_f(path, F, use_tf32, label, iters=20):
    sess = make_session(path, use_tf32)
    b0, ro0, spec0, pl0, raw0, _, _, k0 = make_lane(sess, F, "0", 600)
    b1, ro1, spec1, pl1, raw1, _, _, k1 = make_lane(sess, F, "1", 40)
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
    print(f"[{label:16s}] budget={F*10}ms | 1L={np.mean(t1s):5.2f}ms (p95={np.percentile(t1s,95):5.2f}) | 2L={np.mean(t2s):5.2f}ms (p95={np.percentile(t2s,95):5.2f})")


def run_streaming_diff(path, F=8, steps=40):
    rng = np.random.default_rng(7)
    specs = [rng.standard_normal((1, 1025, F, 2), dtype=np.float32) * 0.1 for _ in range(steps)]

    def run_once(use_tf32):
        sess = make_session(path, use_tf32)
        b0, ro0, spec0, pl0, raw0, sin0, sout0, k0 = make_lane(sess, F, "0", 0)
        # Swap bindings cleanly without CUDA graph mismatch: use 2 separate ping-pong OR copy numpy
        outs = []
        for idx, sp in enumerate(specs):
            spec0.update_inplace(sp)
            pl0.update_inplace(np.array([idx * F], dtype=np.int64))
            sess.run_with_iobinding(b0, ro0)
            b0.synchronize_outputs()
            outs.append(raw0.numpy().copy())
            for dst, src in zip(sin0, sout0):
                dst.update_inplace(src.numpy())
        return outs

    ref = run_once(False)
    t32 = run_once(True)
    diffs = [float(np.max(np.abs(a - b))) for a, b in zip(ref, t32)]
    print(f"[TF32 drift {steps} steps] first={diffs[0]:.3e} mid={diffs[len(diffs)//2]:.3e} last={diffs[-1]:.3e} max={max(diffs):.3e}")


if __name__ == "__main__":
    build_fp32w("model/unrolled/model_f4.onnx", "model/unrolled/model_f4_fp32w.onnx")
    bench_f("model/unrolled/model_f4.onnx", 4, False, "f4_fp16w+tf32=0")
    bench_f("model/unrolled/model_f4_fp32w.onnx", 4, False, "f4_fp32w+tf32=0")
    bench_f("model/unrolled/model_f4_fp32w.onnx", 4, True, "f4_fp32w+tf32=1")
    run_streaming_diff("model/unrolled/model_f8_fp32w.onnx", F=8, steps=40)
