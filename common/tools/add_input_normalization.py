#!/usr/bin/env python3
"""Add channel-wise input normalization to an ONNX model.

The generated model accepts NCHW RGB values in [0, 1] and applies
``(input - mean) / std`` before the original graph. This is useful for
backends whose image preprocessor only supports a scalar pixel scale.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path,
                        help="source ONNX model")
    parser.add_argument("--output", required=True, type=Path,
                        help="normalized ONNX model")
    parser.add_argument("--mean", required=True, type=float, nargs="+",
                        help="channel means after scalar input scaling")
    parser.add_argument("--std", required=True, type=float, nargs="+",
                        help="channel standard deviations")
    return parser.parse_args()


def tensor_shape(value_info):
    return [dimension.dim_value
            for dimension in value_info.type.tensor_type.shape.dim]


def main():
    args = parse_args()
    if len(args.mean) != len(args.std) or not args.mean:
        raise SystemExit("--mean and --std must have the same non-zero length")
    if any(value <= 0.0 for value in args.std):
        raise SystemExit("all --std values must be positive")

    model = onnx.load(str(args.input))
    if len(model.graph.input) != 1:
        raise SystemExit("expected exactly one model input")
    model_input = model.graph.input[0]
    shape = tensor_shape(model_input)
    if len(shape) != 4 or shape[1] != len(args.mean):
        raise SystemExit(
            "expected NCHW input with {} channels, got {}".format(
                len(args.mean), shape))

    existing_names = {
        name
        for node in model.graph.node
        for name in list(node.input) + list(node.output)
    }
    existing_names.update(initializer.name for initializer in model.graph.initializer)
    prefix = "input_normalization"
    if any(name.startswith(prefix) for name in existing_names):
        raise SystemExit("model already contains input normalization names")

    centered = prefix + "_centered"
    normalized = prefix + "_output"
    mean_name = prefix + "_mean"
    inverse_std_name = prefix + "_inverse_std"
    input_name = model_input.name

    # Redirect all original consumers, then prepend the normalization nodes.
    for node in model.graph.node:
        for index, name in enumerate(node.input):
            if name == input_name:
                node.input[index] = normalized

    broadcast_shape = (1, len(args.mean), 1, 1)
    mean = np.asarray(args.mean, dtype=np.float32).reshape(broadcast_shape)
    inverse_std = (1.0 / np.asarray(args.std, dtype=np.float32)).reshape(
        broadcast_shape)
    model.graph.initializer.extend([
        numpy_helper.from_array(mean, mean_name),
        numpy_helper.from_array(inverse_std, inverse_std_name),
    ])
    nodes = [
        helper.make_node(
            "Sub", [input_name, mean_name], [centered],
            name=prefix + "_sub"),
        helper.make_node(
            "Mul", [centered, inverse_std_name], [normalized],
            name=prefix + "_mul"),
    ]
    original_nodes = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(nodes + original_nodes)

    onnx.checker.check_model(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.output))
    print("input:  {}".format(args.input))
    print("output: {}".format(args.output))
    print("mean:   {}".format(args.mean))
    print("std:    {}".format(args.std))


if __name__ == "__main__":
    main()
