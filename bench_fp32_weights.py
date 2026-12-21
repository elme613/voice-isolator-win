"""Quick test:
1. Fold fp16->fp32 Cast nodes on initializers to eliminate Cast overhead at runtime.
2. Measure 1L/2L latency for (fp16w+tf32=0, fp16w+tf32=1, fp32w+tf32=0, fp32w+tf32=1).
3. Verify numerical accuracy over 10 consecutive streaming steps.
"""
import time
import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort

ort.preload_dlls()

SRC = "model/unrolled/model_f8.onnx"
DST_FP32 = "model/unrolled/model_f8_fp32w.onnx"
BANDS, HEADS, CAP, HEAD_DIM = 46, 8, 800, 64
INNER, D_CONV, D_STATE = 1024, 3, 16


def build_fp32w():
    m = onnx.load(SRC)
    init_map = {init.name: init for init in m.graph.initializer}
    fp16_inits = {}
    for init in m.graph.initializer:
        if init.data_type == onnx.TensorProto.FLOAT16:
            fp16_inits[init.name] = init

    # Find Cast(to=FLOAT) consuming fp16 initializers
    replaced = {}
    to_remove = []
    for n in m.graph.node:
        if n.op_type == "Cast" and n.input[0] in fp16_inits:
            to_attr = next((a.i for a in n.attribute if a.name == "to"), None)
            if to_attr == onnx.TensorProto.FLOAT:
                arr = numpy_helper.to_array(fp16_inits[n.input[0]]).astype(np.float32)
                new_name = n.output[0]
                m.graph.initializer.append(numpy_helper.from_array(arr, name=new_name))
                replaced[n.output[0]] = new_name
                to_remove.append(n)

    # Remove replaced Cast nodes
    keep_nodes = [n for n in m.graph.node if n not in to_remove]
    del m.graph.node[:]
    m.graph.node.extend(keep_nodes)
    onnx.save(m, DST_FP32)
    print(f"Folded {len(to_remove)} fp16->fp32 Cast nodes into {DST_FP32}")


def make_session(path, use_tf32):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        path,
        sess_options=so,
        providers=[("CUDAExecutionProvider", {"use_tf32": "1" if use_tf32 else "0", "enable_cuda_graph": "1"})],
    )


def make_lane(sess, graph_id, past_len):
    spec = ort.OrtValue.ortvalue_from_numpy(np.zeros((1, 1025, 8, 2), dtype=np.float32), "cuda", 0)
    la = ort.OrtValue.ortvalue_from_numpy(np.array([1], dtype=np.int64), "cuda", 0)
    pl = ort.OrtValue.ortvalue_from_numpy(np.array([past_len], dtype=np.int64), "cuda", 0)
    raw = ort.OrtValue.ortvalue_from_shape_and_type((1, 1025, 8, 4), np.float32, "cuda", 0)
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
    return b, ro, spec, raw, keep


def bench(path, use_tf32, label, specs):
    sess = make_session(path, use_tf32)
    b0, ro0, spec0, raw0, k0 = make_lane(sess, "0", 600)
    b1, ro1, spec1, raw1, k1 = make_lane(sess, "1", 40)
    for _ in range(5):
        sess.run_with_iobinding(b0, ro0)
        sess.run_with_iobinding(b1, ro1)
    b0.synchronize_outputs()
    b1.synchronize_outputs()

    t1s, t2s = [], []
    outs = []
    for sp in specs:
        spec0.update_inplace(sp)
        t0 = time.perf_counter()
        sess.run_with_iobinding(b0, ro0)
        b0.synchronize_outputs()
        t1s.append((time.perf_counter() - t0) * 1000.0)
        outs.append(raw0.numpy().copy())

        spec1.update_inplace(sp)
        t0 = time.perf_counter()
        sess.run_with_iobinding(b0, ro0)
        sess.run_with_iobinding(b1, ro1)
        b0.synchronize_outputs()
        b1.synchronize_outputs()
        t2s.append((time.perf_counter() - t0) * 1000.0)

    print(f"[{label:14s}] 1L={np.mean(t1s):5.2f}ms (p95={np.percentile(t1s,95):5.2f}) | 2L={np.mean(t2s):5.2f}ms (p95={np.percentile(t2s,95):5.2f})")
    return outs


if __name__ == "__main__":
    build_fp32w()
    rng = np.random.default_rng(123)
    specs = [rng.standard_normal((1, 1025, 8, 2), dtype=np.float32) * 0.1 for _ in range(15)]
    ref = bench(SRC, False, "fp16w+tf32=0", specs)
    o_tf32 = bench(SRC, True, "fp16w+tf32=1", specs)
    o_f32w = bench(DST_FP32, False, "fp32w+tf32=0", specs)
    o_f32w_t = bench(DST_FP32, True, "fp32w+tf32=1", specs)

    for name, outs in [("fp16w+tf32=1", o_tf32), ("fp32w+tf32=0", o_f32w), ("fp32w+tf32=1", o_f32w_t)]:
        md = max(float(np.max(np.abs(a - b))) for a, b in zip(ref, outs))
        print(f"  diff vs ref ({name}): max_abs={md:.6e}")
