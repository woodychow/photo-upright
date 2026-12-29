"""Store the weights of a model's linear layers transposed, for a fast start on a Mac's GPU. The answers stay the same.

    python transpose_weights.py <model.onnx> <new_model.onnx>

ONNX Runtime hands Core ML a transposed copy of the weights of `MatMul`, written out as text. For the full model that is
263 MB, which takes 20 to 30 seconds to prepare. A `Gemm` whose weights are transposed already needs no copy.
"""

import pathlib
import sys
from collections import Counter

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference


def _shapes(model: onnx.ModelProto, views: int) -> dict[str, list[int]]:
    """Every tensor's shape for so many views. A size that is not known is 0."""
    fixed = onnx.ModelProto()
    fixed.CopyFrom(model)
    fixed.graph.input[0].type.tensor_type.shape.dim[0].dim_value = views
    del fixed.graph.value_info[:]
    inferred = shape_inference.infer_shapes(fixed, data_prop=True).graph.value_info
    return {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in inferred}


def transpose_weights(model: onnx.ModelProto) -> int:
    """Replaces every `MatMul` of a `(views, tokens, channels)` tensor by fixed 2D weights. Returns how many it replaced."""
    graph = model.graph
    weights = {w.name: w for w in graph.initializer}
    stored_as = {n.output[0]: n.input[0] for n in graph.node if n.op_type == "Cast" and n.input[0] in weights}
    if any(a.HasField("g") or a.graphs for n in graph.node for a in n.attribute):
        raise ValueError("Models with branches or loops are not supported")
    readers = Counter(name for node in graph.node for name in node.input)
    readers.update(v.name for v in [*graph.input, *graph.output])

    # Only layers whose first dimension, and no other, is the number of views.
    four, five = _shapes(model, 4), _shapes(model, 5)
    shapes = {name: shape for name, shape in four.items() if shape[:1] == [4] and five.get(name) == [5, *shape[1:]]}

    nodes, count = [], 0
    for node in graph.node:
        weight = weights.get(stored_as.get(node.input[1], node.input[1])) if node.op_type == "MatMul" else None
        shape = shapes.get(node.input[0], [])
        alone = weight is not None and readers[weight.name] == readers[node.input[1]] == 1
        if not alone or len(weight.dims) != 2 or len(shape) != 3 or not shape[1]:
            nodes.append(node)
            continue
        channels_in, channels_out = weight.dims
        weight.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(weight).T.copy(), weight.name))
        name = node.name or f"linear_{count}"
        rows, back = f"{name}_rows", f"{name}_back"
        graph.initializer.append(numpy_helper.from_array(np.array([-1, channels_in], np.int64), rows))
        graph.initializer.append(numpy_helper.from_array(np.array([-1, shape[1], channels_out], np.int64), back))
        nodes += [
            helper.make_node("Reshape", [node.input[0], rows], [f"{name}_in"], name=f"{name}_Reshape_in"),
            helper.make_node("Gemm", [f"{name}_in", node.input[1]], [f"{name}_out"], name=f"{name}_Gemm", transB=1),
            helper.make_node("Reshape", [f"{name}_out", back], [node.output[0]], name=f"{name}_Reshape_out"),
        ]
        count += 1
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    return count


if __name__ == "__main__":
    source, target = map(pathlib.Path, sys.argv[1:])
    network = onnx.load(str(source))
    print(f"{transpose_weights(network)} layers changed")
    onnx.save(network, str(target))
