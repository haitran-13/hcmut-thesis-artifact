#!/usr/bin/env python3
"""Create fixed-shape DINOv2 ONNX models with CLS embedding output."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, checker, helper, numpy_helper, shape_inference


def _set_fixed_input_shape(model: onnx.ModelProto, resolution: int) -> str:
    input_tensor = model.graph.input[0]
    input_tensor.type.tensor_type.shape.dim[0].dim_value = 1
    input_tensor.type.tensor_type.shape.dim[1].dim_value = 3
    input_tensor.type.tensor_type.shape.dim[2].dim_value = resolution
    input_tensor.type.tensor_type.shape.dim[3].dim_value = resolution
    return input_tensor.name


def _append_cls_embedding_head(model: onnx.ModelProto, source_output: str, target_output: str) -> None:
    graph = model.graph

    starts = numpy_helper.from_array(np.array([0], dtype=np.int64), name="cls_starts")
    ends = numpy_helper.from_array(np.array([1], dtype=np.int64), name="cls_ends")
    axes = numpy_helper.from_array(np.array([1], dtype=np.int64), name="cls_axes")
    steps = numpy_helper.from_array(np.array([1], dtype=np.int64), name="cls_steps")
    squeeze_axes = numpy_helper.from_array(np.array([1], dtype=np.int64), name="cls_squeeze_axes")
    graph.initializer.extend([starts, ends, axes, steps, squeeze_axes])

    slice_out = "cls_slice"
    graph.node.extend(
        [
            helper.make_node(
                "Slice",
                inputs=[source_output, "cls_starts", "cls_ends", "cls_axes", "cls_steps"],
                outputs=[slice_out],
                name="select_cls_token",
            ),
            helper.make_node(
                "Squeeze",
                inputs=[slice_out, "cls_squeeze_axes"],
                outputs=[target_output],
                name="squeeze_cls_token",
            ),
        ]
    )

    del graph.output[:]
    graph.output.extend(
        [helper.make_tensor_value_info(target_output, TensorProto.FLOAT, [1, 384])]
    )


def export_fixed_model(source: Path, output: Path, resolution: int) -> dict:
    model = onnx.load(source.as_posix())
    input_name = _set_fixed_input_shape(model, resolution)

    if not model.graph.output:
        raise RuntimeError("Source model has no outputs")

    source_output_name = model.graph.output[0].name
    target_output_name = "embedding"
    _append_cls_embedding_head(model, source_output_name, target_output_name)

    inferred_model = shape_inference.infer_shapes(model)
    checker.check_model(inferred_model)

    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(inferred_model, output.as_posix())

    return {
        "source": source.as_posix(),
        "output": output.as_posix(),
        "input_name": input_name,
        "input_shape": [1, 3, resolution, resolution],
        "output_name": target_output_name,
        "output_shape": [1, 384],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("Code/models/encoder/dinov2_small_hf.onnx"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("Code/models/encoder/dinov2_small_fixed_cls224.onnx"),
    )
    parser.add_argument("--resolution", type=int, default=224)
    args = parser.parse_args()

    if not args.source.exists():
        raise FileNotFoundError(f"Missing source ONNX model: {args.source}")

    report = export_fixed_model(args.source, args.output, args.resolution)
    print(report)


if __name__ == "__main__":
    main()
