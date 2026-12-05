"""Export regular strongly typed graphs from the four-site camera checkpoint."""
from pathlib import Path
import copy
import hashlib
import json
import sys

import onnx
import torch

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent / "cfa-camera-transfer"
sys.path.insert(0, str(HERE.parent / "fast-restoration"))
from processor import FastRestore, Fixed


class CameraGraph(torch.nn.Module):
    def __init__(self, source):
        super().__init__()
        self.network = source

    def forward(self, packed, calibration):
        return self.network(packed, packed[:, 6:9], calibration)


def main():
    weight = TRAIN / "weights/train/y.pt"
    base = FastRestore().eval()
    base.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True))
    model = CameraGraph(Fixed(base, "video")).eval()
    manifest = {"checkpoint_sha256": hashlib.sha256(weight.read_bytes()).hexdigest(), "graphs": {}}
    for precision, dtype in (("fp32", torch.float32), ("fp16", torch.float16)):
        path = HERE / f"camera-{precision}.onnx"
        example = (torch.zeros(1, 9, 216, 384, dtype=dtype), torch.zeros(1, 2, dtype=dtype))
        with torch.inference_mode():
            torch.onnx.export(copy.deepcopy(model).to(dtype), example, path, input_names=["packed", "calibration"],
                              output_names=["rgb"], opset_version=17, dynamo=False)
        graph = onnx.load(path)
        onnx.checker.check_model(graph, full_check=True)
        kind = onnx.TensorProto.FLOAT if precision == "fp32" else onnx.TensorProto.FLOAT16
        assert all(t.type.tensor_type.elem_type == kind for t in [*graph.graph.input, *graph.graph.output])
        assert all(w.data_type == kind for w in graph.graph.initializer)
        manifest["graphs"][precision] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                         "ops": sorted({x.op_type for x in graph.graph.node}),
                                         "bytes": path.stat().st_size}
    (HERE / "graphs.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
