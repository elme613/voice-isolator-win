"""Unroll the 3 Mamba Scan control-flow nodes in fp16/model.onnx for a fixed block_frames (F).

This removes all control-flow nodes so CUDAExecutionProvider(enable_cuda_graph=1) can capture
the entire graph (and TensorRT can also compile it cleanly without Scan ops).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parent
SRC_MODEL = ROOT / "model" / "fp16" / "model.onnx"
OUT_DIR = ROOT / "model" / "unrolled"


def unroll_model(block_frames: int) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"model_f{block_frames}.onnx"

    m = onnx.load(str(SRC_MODEL), load_external_data=True)
    g = m.graph

    # Fix dynamic F dimension on inputs/outputs if present (only axis=2 on spec/raw)
    for vi in list(g.input) + list(g.output):
        tt = vi.type.tensor_type
        if not tt.HasField("shape"):
            continue
        for idx, d in enumerate(tt.shape.dim):
            if d.dim_param and d.dim_param in ("frames", "F", "T", "seq_len", "time"):
                d.ClearField("dim_param")
                d.dim_value = block_frames
            elif vi.name in ("spec", "raw") and idx == 2 and d.dim_param:
                d.ClearField("dim_param")
                d.dim_value = block_frames
            elif vi.name == "spec" and idx == 0 and d.dim_value == 0:
                d.ClearField("dim_param")
                d.dim_value = 1
            elif vi.name == "raw" and idx == 0 and d.dim_value == 0:
                d.ClearField("dim_param")
                d.dim_value = 1
            elif d.dim_param == "C":
                d.ClearField("dim_param")
                d.dim_value = 800

    # Replace each Scan node with unrolled step nodes
    new_nodes = []
    scan_count = 0
    for node in g.node:
        if node.op_type != "Scan":
            new_nodes.append(node)
            continue

        scan_count += 1
        prefix = f"{node.name}_u{block_frames}"
        # Inputs: [h_init, d_seq, u_seq, b_seq, c_seq]
        # Outputs: [h_final, y_seq]
        h_init, d_seq, u_seq, b_seq, c_seq = node.input
        h_final, y_seq = node.output

        body_g = None
        for a in node.attribute:
            if a.name == "body":
                body_g = a.g
        assert body_g is not None

        # Find the constant A tensor input used in body: Mul(d3, A_name) -> da
        a_name = None
        for bn in body_g.node:
            if bn.op_type == "Mul" and bn.output[0] == "da":
                a_name = bn.input[1]
                break
        assert a_name is not None, "Could not find A tensor in Scan body"

        # Add axis constants
        ax1_name = f"{prefix}_ax1"
        axm1_name = f"{prefix}_axm1"
        new_nodes.append(
            helper.make_node(
                "Constant",
                [],
                [ax1_name],
                value=numpy_helper.from_array(np.array([1], dtype=np.int64), ax1_name),
            )
        )
        new_nodes.append(
            helper.make_node(
                "Constant",
                [],
                [axm1_name],
                value=numpy_helper.from_array(np.array([-1], dtype=np.int64), axm1_name),
            )
        )

        # Split each scan input along axis=1 into F chunks (each chunk has shape [B, 1, ...])
        # then Squeeze axis=1 to match body input shape.
        def split_seq(seq_name: str, tag: str) -> list[str]:
            outs = [f"{prefix}_{tag}_s{t}" for t in range(block_frames)]
            new_nodes.append(
                helper.make_node(
                    "Split",
                    [seq_name],
                    outs,
                    name=f"{prefix}_split_{tag}",
                    axis=1,
                )
            )
            sq_outs = []
            for t, o in enumerate(outs):
                sq = f"{prefix}_{tag}_t{t}"
                new_nodes.append(
                    helper.make_node(
                        "Squeeze",
                        [o, ax1_name],
                        [sq],
                        name=f"{prefix}_sq_{tag}_{t}",
                    )
                )
                sq_outs.append(sq)
            return sq_outs

        d_ts = split_seq(d_seq, "d")
        u_ts = split_seq(u_seq, "u")
        b_ts = split_seq(b_seq, "b")
        c_ts = split_seq(c_seq, "c")

        h_cur = h_init
        y_chunks = []
        for t in range(block_frames):
            h_next = h_final if t == block_frames - 1 else f"{prefix}_h{t}"
            d3 = f"{prefix}_d3_{t}"
            da = f"{prefix}_da_{t}"
            decay = f"{prefix}_decay_{t}"
            dh = f"{prefix}_dh_{t}"
            u3 = f"{prefix}_u3_{t}"
            b3 = f"{prefix}_b3_{t}"
            drive = f"{prefix}_drive_{t}"
            c3 = f"{prefix}_c3_{t}"
            hc = f"{prefix}_hc_{t}"
            yt = f"{prefix}_yt_{t}"
            yc = f"{prefix}_yc_{t}"

            new_nodes.append(helper.make_node("Unsqueeze", [d_ts[t], axm1_name], [d3]))
            new_nodes.append(helper.make_node("Mul", [d3, a_name], [da]))
            new_nodes.append(helper.make_node("Exp", [da], [decay]))
            new_nodes.append(helper.make_node("Mul", [decay, h_cur], [dh]))
            new_nodes.append(helper.make_node("Unsqueeze", [u_ts[t], axm1_name], [u3]))
            new_nodes.append(helper.make_node("Unsqueeze", [b_ts[t], ax1_name], [b3]))
            new_nodes.append(helper.make_node("Mul", [u3, b3], [drive]))
            new_nodes.append(helper.make_node("Add", [dh, drive], [h_next]))
            new_nodes.append(helper.make_node("Unsqueeze", [c_ts[t], ax1_name], [c3]))
            new_nodes.append(helper.make_node("Mul", [h_next, c3], [hc]))
            new_nodes.append(helper.make_node("ReduceSum", [hc, axm1_name], [yt], keepdims=0))
            new_nodes.append(helper.make_node("Unsqueeze", [yt, ax1_name], [yc]))

            h_cur = h_next
            y_chunks.append(yc)

        new_nodes.append(
            helper.make_node("Concat", y_chunks, [y_seq], name=f"{prefix}_concat_y", axis=1)
        )

    # Split any Concat with >32 inputs into a 2-level tree (CUDA Graph limit is 32 inputs per Concat)
    final_nodes = []
    concat_split_count = 0
    for node in new_nodes:
        if node.op_type == "Concat" and len(node.input) > 32:
            concat_split_count += 1
            base = node.name or f"concat_split_{concat_split_count}"
            axis = 0
            for a in node.attribute:
                if a.name == "axis":
                    axis = a.i
            inps = list(node.input)
            chunks = [inps[i:i + 16] for i in range(0, len(inps), 16)]
            inter_outs = []
            for ci, chunk in enumerate(chunks):
                if len(chunk) == 1:
                    inter_outs.append(chunk[0])
                else:
                    co = f"{base}_cchunk_{ci}"
                    final_nodes.append(
                        helper.make_node("Concat", chunk, [co], name=f"{base}_part{ci}", axis=axis)
                    )
                    inter_outs.append(co)
            final_nodes.append(
                helper.make_node("Concat", inter_outs, list(node.output), name=f"{base}_merge", axis=axis)
            )
        else:
            final_nodes.append(node)

    # Replace Range nodes with static int64 Constant tensors for fixed F and C=800
    # /Range, /Range_2, /Range_4, /Range_6 -> arange(block_frames)
    # /Range_1, /Range_3, /Range_5, /Range_7 -> arange(800)
    range_replaced = 0
    range_fixed_nodes = []
    f_range_names = {"/Range", "/Range_2", "/Range_4", "/Range_6"}
    c_range_names = {"/Range_1", "/Range_3", "/Range_5", "/Range_7"}
    for node in final_nodes:
        if node.op_type == "Range" and node.name in f_range_names:
            range_replaced += 1
            arr = np.arange(block_frames, dtype=np.int64)
            range_fixed_nodes.append(
                helper.make_node(
                    "Constant",
                    [],
                    list(node.output),
                    name=f"{node.name}_const",
                    value=numpy_helper.from_array(arr, f"{node.name}_val"),
                )
            )
        elif node.op_type == "Range" and node.name in c_range_names:
            range_replaced += 1
            arr = np.arange(800, dtype=np.int64)
            range_fixed_nodes.append(
                helper.make_node(
                    "Constant",
                    [],
                    list(node.output),
                    name=f"{node.name}_const",
                    value=numpy_helper.from_array(arr, f"{node.name}_val"),
                )
            )
        else:
            range_fixed_nodes.append(node)

    del g.node[:]
    g.node.extend(range_fixed_nodes)

    # Clear cached value_info shapes that might conflict with fixed F
    del g.value_info[:]

    onnx.save(m, str(out_path))
    print(f"Saved unrolled model (F={block_frames}, unrolled {scan_count} Scans, split {concat_split_count} large Concats, replaced {range_replaced} Ranges): {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    return out_path


if __name__ == "__main__":
    bfs = [int(x) for x in sys.argv[1:]] or [2, 4, 8]
    for bf in bfs:
        unroll_model(bf)
