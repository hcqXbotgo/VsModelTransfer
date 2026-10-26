#!/usr/bin/env python3
"""Rewrite an ONNX model's default opset for older Statlas consumers."""

import argparse
import copy
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--opset', required=True, type=int)
    parser.add_argument(
        '--restore-pooling-from', type=Path,
        help='restore AveragePool/MaxPool nodes by output name from this model')
    parser.add_argument(
        '--statlas-classifier-compat', action='store_true',
        help='split a classifier Gemm into small Statlas Conv operations')
    args = parser.parse_args()

    model = onnx.load(str(args.input), load_external_data=False)
    restore_pool_nodes = {}
    restore_pool_names = set()
    if args.restore_pooling_from:
        restore_model = onnx.load(
            str(args.restore_pooling_from), load_external_data=False)
        for restore_node in restore_model.graph.node:
            if restore_node.op_type in ('AveragePool', 'MaxPool'):
                for output in restore_node.output:
                    restore_pool_nodes[output] = restore_node
                restore_pool_names.add(restore_node.name)
    model = shape_inference.infer_shapes(model)
    value_shapes = {}
    for value in list(model.graph.input) + list(model.graph.value_info):
        dims = value.type.tensor_type.shape.dim
        if all(dim.dim_value for dim in dims):
            value_shapes[value.name] = [int(dim.dim_value) for dim in dims]
    for value in model.graph.output:
        dims = value.type.tensor_type.shape.dim
        if all(dim.dim_value for dim in dims):
            value_shapes[value.name] = [int(dim.dim_value) for dim in dims]
    # onnx2torch in the bundled Statlas release incorrectly requires the
    # MaxPool attribute set for AveragePool. Replace these fixed pooling
    # layers with mathematically equivalent depthwise constant convolutions.
    rewritten = []
    for node in model.graph.node:
        restored = restore_pool_nodes.get(node.output[0]) if node.output else None
        if restored is not None:
            replacement = copy.deepcopy(restored)
            rewritten.append(replacement)
            continue
        if any(node.name.startswith(name + '_') for name in restore_pool_names):
            continue
        if node.op_type == 'MaxPool':
            attrs = {item.name: item for item in node.attribute}
            kernel = list(attrs['kernel_shape'].ints)
            strides = list(attrs['strides'].ints)
            pads = list(attrs.get('pads', helper.make_attribute(
                'pads', [0, 0, 0, 0])).ints)
            shape = value_shapes.get(node.input[0], [])
            if (len(shape) != 4 or kernel != [3, 3] or strides != [2, 2] or
                    pads != [1, 1, 1, 1]):
                raise SystemExit('unsupported MaxPool shape: ' + node.name)
            height, width = shape[2], shape[3]
            pads_name = node.name + '_pads'
            model.graph.initializer.append(numpy_helper.from_array(
                __import__('numpy').array([0, 0, 1, 1, 0, 0, 1, 1],
                                           dtype='int64'), name=pads_name))
            padded_name = node.name + '_padded'
            rewritten.append(helper.make_node(
                'Pad', [node.input[0], pads_name], [padded_name],
                name=node.name + '_pad', mode='constant'))
            slices = []
            for dy in range(3):
                for dx in range(3):
                    starts_name = '{}_starts_{}_{}'.format(node.name, dy, dx)
                    ends_name = '{}_ends_{}_{}'.format(node.name, dy, dx)
                    axes_name = '{}_axes_{}_{}'.format(node.name, dy, dx)
                    steps_name = '{}_steps_{}_{}'.format(node.name, dy, dx)
                    for name, array in (
                            (starts_name, [0, 0, dy, dx]),
                            (ends_name, [shape[0], shape[1], height + dy,
                                         width + dx]),
                            (axes_name, [0, 1, 2, 3]),
                            (steps_name, [1, 1, 2, 2])):
                        model.graph.initializer.append(numpy_helper.from_array(
                            __import__('numpy').array(array, dtype='int64'),
                            name=name))
                    slice_name = '{}_slice_{}_{}'.format(node.name, dy, dx)
                    rewritten.append(helper.make_node(
                        'Slice', [padded_name, starts_name, ends_name,
                                  axes_name, steps_name], [slice_name],
                        name=slice_name))
                    slices.append(slice_name)
            current = slices[0]
            for index, item in enumerate(slices[1:], 1):
                result = (list(node.output)[0] if index == len(slices) - 1
                          else '{}_max_{}'.format(node.name, index))
                rewritten.append(helper.make_node(
                    'Max', [current, item], [result],
                    name='{}_as_max_{}'.format(node.name, index)))
                current = result
            continue
        if node.op_type != 'AveragePool':
            rewritten.append(node)
            continue
        attrs = {item.name: item for item in node.attribute}
        kernel = list(attrs['kernel_shape'].ints)
        strides = list(attrs['strides'].ints)
        pads = list(attrs.get('pads', helper.make_attribute('pads', [0, 0, 0, 0])).ints)
        shape = value_shapes.get(node.input[0], [])
        if len(shape) != 4 or len(kernel) != 2 or len(strides) != 2:
            raise SystemExit('unsupported AveragePool shape: ' + node.name)
        channels = shape[1]
        weight_name = node.name + '_constant_weight'
        weights = numpy_helper.from_array(
            __import__('numpy').full(
                (channels, 1, kernel[0], kernel[1]),
                1.0 / float(kernel[0] * kernel[1]),
                dtype='float32'),
            name=weight_name)
        model.graph.initializer.append(weights)
        rewritten.append(helper.make_node(
            'Conv', [node.input[0], weight_name], list(node.output),
            name=node.name + '_as_conv',
            auto_pad=attrs.get('auto_pad', helper.make_attribute(
                'auto_pad', 'NOTSET')).s.decode('utf-8') if attrs.get(
                    'auto_pad') else 'NOTSET',
            dilations=[1, 1], group=channels, kernel_shape=kernel,
            pads=pads, strides=strides))
    del model.graph.node[:]
    model.graph.node.extend(rewritten)
    initializers = {
        item.name: numpy_helper.to_array(item)
        for item in model.graph.initializer
    }
    if args.opset < 18:
        # ReduceMean-18 takes axes as an input; ReduceMean-13 expects axes as
        # an attribute. Statlas' onnx2torch frontend supports the latter.
        for node in model.graph.node:
            if node.op_type == 'Reshape':
                # Reshape-14 introduced allowzero. It is irrelevant when the
                # requested shape contains no zero dimensions, as in common
                # classifier flatten operations.
                shape = initializers.get(node.input[1]) if len(node.input) > 1 else None
                for item in list(node.attribute):
                    if item.name != 'allowzero':
                        continue
                    if item.i and shape is not None and 0 in shape:
                        raise SystemExit(
                            'cannot downgrade Reshape with allowzero=1 and a '
                            'zero target dimension: ' + node.name)
                    node.attribute.remove(item)
            if node.op_type == 'MaxPool':
                # The bundled frontend drops false-valued attributes while
                # parsing ONNX. A non-zero storage order is immaterial when
                # MaxPool indices are not an output, but keeps this required
                # field present in that frontend's attribute map.
                for item in node.attribute:
                    if item.name == 'storage_order':
                        item.i = 1
            if node.op_type != 'ReduceMean' or len(node.input) < 2:
                continue
            axes = initializers.get(node.input[1])
            if axes is None:
                raise SystemExit(
                    'ReduceMean axes must be a constant for opset downgrade: '
                    + node.name)
            keepdims = next((item.i for item in node.attribute
                             if item.name == 'keepdims'), 1)
            del node.input[1:]
            del node.attribute[:]
            node.attribute.extend([
                onnx.helper.make_attribute(
                    'axes', [int(value) for value in axes.flat]),
                onnx.helper.make_attribute('keepdims', keepdims),
            ])
    if args.statlas_classifier_compat:
        model = shape_inference.infer_shapes(model)
        shapes = {}
        for value in (list(model.graph.input) + list(model.graph.value_info) +
                      list(model.graph.output)):
            dims = value.type.tensor_type.shape.dim
            if all(dim.dim_value for dim in dims):
                shapes[value.name] = [int(dim.dim_value) for dim in dims]
        rewritten = []
        skipped = set()
        producers = {output: node for node in model.graph.node
                     for output in node.output}
        initializer_map = {item.name: item for item in model.graph.initializer}
        for node in model.graph.node:
            if node.name in skipped:
                continue
            if node.op_type == 'Conv':
                # The legacy Statlas onnx2torch frontend treats Conv nodes
                # with an explicit kernel_shape as dynamic-weight calls. The
                # attribute is redundant because ONNX infers it from W.
                retained = [item for item in node.attribute
                            if item.name != 'kernel_shape']
                del node.attribute[:]
                node.attribute.extend(retained)
            if node.op_type == 'Gemm':
                attrs = {item.name: helper.get_attribute_value(item)
                         for item in node.attribute}
                flatten = producers.get(node.input[0])
                weight = initializer_map.get(node.input[1])
                bias = initializer_map.get(node.input[2]) if len(node.input) > 2 else None
                source_shape = (shapes.get(flatten.input[0], [])
                                if flatten and flatten.op_type == 'Reshape'
                                else [])
                if (flatten is not None and weight is not None and bias is not None and
                        len(source_shape) == 4 and source_shape[-2:] == [1, 1] and
                        attrs.get('transA', 0) == 0 and attrs.get('transB', 0) == 1 and
                        attrs.get('alpha', 1.0) == 1.0 and attrs.get('beta', 1.0) == 1.0):
                    weights = numpy_helper.to_array(weight)
                    if weights.shape[1] != source_shape[1]:
                        raise SystemExit('Gemm channel mismatch: ' + node.name)
                    conv_output = node.output[0] + '_4d'
                    part_outputs = []
                    chunk_size = 128
                    for index, start in enumerate(
                            range(0, weights.shape[1], chunk_size)):
                        end = min(start + chunk_size, weights.shape[1])
                        prefix = '{}_part_{}'.format(node.name, index)
                        for suffix, values in (
                                ('starts', [start]), ('ends', [end]),
                                ('axes', [1]), ('steps', [1])):
                            name = prefix + '_' + suffix
                            model.graph.initializer.append(
                                numpy_helper.from_array(
                                    np.asarray(values, dtype=np.int64),
                                    name=name))
                        slice_output = prefix + '_input'
                        rewritten.append(helper.make_node(
                            'Slice', [flatten.input[0], prefix + '_starts',
                                      prefix + '_ends', prefix + '_axes',
                                      prefix + '_steps'], [slice_output],
                            name=prefix + '_slice'))
                        part_weight_name = prefix + '_weight'
                        model.graph.initializer.append(
                            numpy_helper.from_array(
                                weights[:, start:end].reshape(
                                    weights.shape[0], end - start, 1, 1),
                                name=part_weight_name))
                        part_output = prefix + '_output'
                        conv_inputs = [slice_output, part_weight_name]
                        if index == 0:
                            conv_inputs.append(node.input[2])
                        rewritten.append(helper.make_node(
                            'Conv', conv_inputs, [part_output],
                            name=prefix + '_conv',
                            strides=[1, 1], pads=[0, 0, 0, 0]))
                        part_outputs.append(part_output)
                    current = part_outputs[0]
                    for index, part_output in enumerate(part_outputs[1:], 1):
                        result = (conv_output if index == len(part_outputs) - 1
                                  else '{}_sum_{}'.format(node.name, index))
                        rewritten.append(helper.make_node(
                            'Add', [current, part_output], [result],
                            name='{}_add_{}'.format(node.name, index)))
                        current = result
                    shape_name = node.name + '_output_shape'
                    model.graph.initializer.append(numpy_helper.from_array(
                        np.asarray([source_shape[0], weights.shape[0]], dtype=np.int64),
                        name=shape_name))
                    rewritten.append(helper.make_node(
                        'Reshape', [conv_output, shape_name], list(node.output),
                        name=node.name + '_output_reshape'))
                    skipped.add(flatten.name)
                    # The producer appears before Gemm, so remove it from the
                    # already-built list as well.
                    rewritten = [item for item in rewritten
                                 if item.name != flatten.name]
                    continue
            rewritten.append(node)
        del model.graph.node[:]
        model.graph.node.extend(rewritten)
    found = False
    for opset in model.opset_import:
        if opset.domain in ('', 'ai.onnx'):
            opset.version = args.opset
            found = True
    if not found:
        raise SystemExit('model has no default ONNX opset import')
    model = shape_inference.infer_shapes(model)
    initializer_names = {item.name for item in model.graph.initializer}
    retained_value_info = [item for item in model.graph.value_info
                           if item.name not in initializer_names]
    del model.graph.value_info[:]
    model.graph.value_info.extend(retained_value_info)
    onnx.checker.check_model(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.output))


if __name__ == '__main__':
    main()
