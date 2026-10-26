#!/usr/bin/env python3
"""Cut a YOLOv8-pose ONNX into raw box, class, and keypoint heads.

The supported export exposes three raw detection tensors made by concatenating
``[4 * reg_max]`` box channels and ``nc`` class channels, plus one decoded
keypoint tensor.  The cut model keeps box and class as separate NCHW tensors
and exports the three raw keypoint maps flattened and concatenated on their
spatial axis.  This yields seven outputs and stays within CV7's eight-output
task limit without sharing a quantization scale between box and class.
"""
import argparse
import os
import sys
from pathlib import Path

import onnx
from onnx import helper, shape_inference


def _shapes(graph):
    result = {}
    for value in list(graph.input) + list(graph.output) + list(graph.value_info):
        result[value.name] = [
            dim.dim_value for dim in value.type.tensor_type.shape.dim
        ]
    return result


def _ancestors(graph, seeds):
    needed = set(seeds)
    nodes = []
    for node in reversed(graph.node):
        if any(output in needed for output in node.output):
            nodes.append(node)
            needed.update(node.input)
    nodes.reverse()
    return nodes, needed


def _direct_spatial_reshape(node, shapes, consumers):
    if node.op_type != 'Conv' or len(node.output) != 1:
        return False
    source = node.output[0]
    source_shape = shapes.get(source)
    if not source_shape or len(source_shape) != 4:
        return False
    for consumer in consumers.get(source, []):
        if consumer.op_type != 'Reshape':
            continue
        output_shape = shapes.get(consumer.output[0])
        if (output_shape and len(output_shape) == 3 and
                source_shape[1] == output_shape[1] and
                source_shape[2] * source_shape[3] == output_shape[2]):
            return True
    return False


def find_cut_points(model):
    """Return six scale-major detection branches plus raw keypoints or ``[]``.

    Detection is structural: exactly three public 4D outputs must concatenate
    two same-resolution branches, while another public output must decode three
    raw keypoint Conv tensors through spatial-flatten Reshapes.  This prevents a
    normal YOLOv8 detector from being mistaken for a pose model.
    """
    graph = model.graph
    shapes = _shapes(graph)
    producers = {output: node for node in graph.node for output in node.output}
    consumers = {}
    for node in graph.node:
        for source in node.input:
            consumers.setdefault(source, []).append(node)

    detection_scales = []
    other_outputs = []
    for output in graph.output:
        shape = shapes.get(output.name)
        producer = producers.get(output.name)
        if not shape or len(shape) != 4 or not producer or producer.op_type != 'Concat':
            other_outputs.append(output.name)
            continue
        branches = []
        for source in producer.input:
            branch_shape = shapes.get(source)
            branch_producer = producers.get(source)
            if (not branch_shape or len(branch_shape) != 4 or
                    branch_shape[2:] != shape[2:] or
                    not branch_producer or branch_producer.op_type != 'Conv'):
                branches = []
                break
            branches.append((source, branch_shape[1]))
        if len(branches) != 2:
            other_outputs.append(output.name)
            continue
        branches.sort(key=lambda item: item[1], reverse=True)
        box, cls = branches
        if box[1] < 16 or box[1] % 4 or cls[1] <= 0 or cls[1] >= box[1]:
            other_outputs.append(output.name)
            continue
        detection_scales.append({
            'height': shape[2],
            'width': shape[3],
            'box': box[0],
            'box_channels': box[1],
            'class': cls[0],
            'class_channels': cls[1],
        })

    if len(detection_scales) != 3 or not other_outputs:
        return [], shapes, []

    # Only accept keypoint candidates that contribute to a non-detection graph
    # output. This excludes unrelated backbone Conv->Reshape patterns.
    _, decoded_tensors = _ancestors(graph, other_outputs)
    keypoints_by_size = {}
    for node in graph.node:
        if not any(output in decoded_tensors for output in node.output):
            continue
        if not _direct_spatial_reshape(node, shapes, consumers):
            continue
        source = node.output[0]
        shape = shapes[source]
        channels, height, width = shape[1:]
        if channels < 3 or channels % 3:
            continue
        keypoints_by_size.setdefault((height, width), []).append(source)

    detection_scales.sort(
        key=lambda scale: scale['height'] * scale['width'], reverse=True)
    keypoint_sources = []
    for scale in detection_scales:
        candidates = keypoints_by_size.get((scale['height'], scale['width']), [])
        if len(candidates) != 1:
            return [], shapes, []
        scale['keypoint'] = candidates[0]
        scale['keypoint_channels'] = shapes[candidates[0]][1]
        keypoint_sources.append(candidates[0])

    # The original graph already flattens each keypoint scale and concatenates
    # them before coordinate decoding. Reuse that raw tensor as one output.
    raw_keypoint_concats = None
    for source in keypoint_sources:
        reshape_nodes = [node for node in consumers.get(source, [])
                         if node.op_type == 'Reshape']
        if len(reshape_nodes) != 1:
            return [], shapes, []
        concat_nodes = {node.output[0]: node
                        for node in consumers.get(reshape_nodes[0].output[0], [])
                        if node.op_type == 'Concat'}
        if raw_keypoint_concats is None:
            raw_keypoint_concats = concat_nodes
        else:
            raw_keypoint_concats = {
                name: node for name, node in raw_keypoint_concats.items()
                if name in concat_nodes
            }
    if not raw_keypoint_concats or len(raw_keypoint_concats) != 1:
        return [], shapes, []
    raw_keypoint = next(iter(raw_keypoint_concats))
    raw_shape = shapes.get(raw_keypoint)
    expected_points = sum(scale['height'] * scale['width']
                          for scale in detection_scales)
    if (not raw_shape or len(raw_shape) != 3 or
            raw_shape[1] != detection_scales[0]['keypoint_channels'] or
            raw_shape[2] != expected_points):
        return [], shapes, []

    cut_points = []
    for scale in detection_scales:
        cut_points.extend([scale['box'], scale['class']])
    cut_points.append(raw_keypoint)
    for scale in detection_scales:
        scale['raw_keypoint_output'] = raw_keypoint
    return cut_points, shapes, detection_scales


def cut_head(input_path, output_path):
    model = shape_inference.infer_shapes(onnx.load(str(input_path)))
    graph = model.graph
    cut_points, shapes, scales = find_cut_points(model)
    if not cut_points:
        print('[cut_pose_head] no supported three-scale YOLOv8-pose head found')
        return False

    nodes, needed = _ancestors(graph, cut_points)
    total_nodes = len(graph.node)
    initializers = [item for item in graph.initializer if item.name in needed]
    value_info = [item for item in graph.value_info if item.name in needed]

    del graph.node[:]
    graph.node.extend(nodes)
    del graph.initializer[:]
    graph.initializer.extend(initializers)
    del graph.output[:]
    for name in cut_points:
        graph.output.extend([helper.make_tensor_value_info(
            name, onnx.TensorProto.FLOAT, shapes[name])])
    del graph.value_info[:]
    graph.value_info.extend(value_info)

    model = shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    onnx.save(model, str(output_path))
    print('[cut_pose_head] kept {}/{} nodes, dropped {} decode nodes'.format(
        len(nodes), total_nodes, total_nodes - len(nodes)))
    print('[cut_pose_head] outputs (box/class per scale, then raw keypoints):')
    for name in cut_points:
        print('   {} = {}'.format(name, shapes[name]))
    _write_spec(input_path, output_path, scales, shapes)
    return True


def _write_spec(input_path, output_path, scales, shapes):
    model = onnx.load(str(input_path))
    input_dims = None
    for value in model.graph.input:
        dims = [dim.dim_value for dim in value.type.tensor_type.shape.dim]
        if len(dims) == 4:
            input_dims = dims
            break
    lines = [
        '# Auto-generated YOLOv8-pose head-cut decode spec.',
        'family: yolov8_pose',
    ]
    if input_dims:
        lines.append('input: [{}]'.format(', '.join(map(str, input_dims))))
    lines.extend(['num_outputs: 7', 'outputs:'])
    for scale in scales:
        height, width = scale['height'], scale['width']
        lines.append('  - scale: [{}, {}]'.format(height, width))
        if input_dims and height:
            lines.append('    stride: {}'.format(input_dims[2] // height))
        lines.append('    box:')
        lines.append('      name: {}'.format(scale['box']))
        lines.append('      shape: {}'.format(shapes[scale['box']]))
        lines.append('      reg_max: {}'.format(scale['box_channels'] // 4))
        lines.append('    cls:')
        lines.append('      name: {}'.format(scale['class']))
        lines.append('      shape: {}'.format(shapes[scale['class']]))
        lines.append('      nc: {}'.format(scale['class_channels']))
    raw_keypoint = scales[0]['raw_keypoint_output']
    lines.append('keypoints:')
    lines.append('  name: {}'.format(raw_keypoint))
    lines.append('  shape: {}'.format(shapes[raw_keypoint]))
    lines.append('  layout: "[1, keypoint_count * dimensions, sum(H * W)]"')
    lines.append('  dimensions: 3')
    lines.append('  count: {}'.format(scales[0]['keypoint_channels'] // 3))
    lines.append('  scale_lengths: [{}]'.format(', '.join(
        str(scale['height'] * scale['width']) for scale in scales)))
    spec_path = Path(str(output_path).replace('.onnx', '_spec.yaml'))
    spec_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('[cut_pose_head] decode spec: {}'.format(spec_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--input_model', required=True)
    parser.add_argument('--output_model', required=True)
    args = parser.parse_args()
    if not Path(args.input_model).is_file():
        sys.exit('input not found: {}'.format(args.input_model))
    print('[cut_pose_head] input:  {}'.format(args.input_model))
    print('[cut_pose_head] output: {}'.format(args.output_model))
    if not cut_head(args.input_model, args.output_model):
        sys.exit('no supported YOLOv8-pose head found')
    print('[cut_pose_head] done. size: {:.1f} MB'.format(
        os.path.getsize(args.output_model) / 1024 / 1024))


if __name__ == '__main__':
    main()
