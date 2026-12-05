"""One causal RGGB stream. A graph may run on OpenCV DNN or TensorRT 10+."""
from pathlib import Path
import math
import cv2
import numpy as np

from history import History
from mosaic import filter_planes, mhc, to8


def as_rgb(output):
    return np.ascontiguousarray(to8(output[0].transpose(1, 2, 0) * 255))


class OpenCVGraph:
    def __init__(self, path):
        self.net = cv2.dnn.readNetFromONNX(str(path))

    def __call__(self, packed, calibration):
        self.net.setInput(packed, "packed")
        self.net.setInput(calibration, "calibration")
        return as_rgb(self.net.forward("rgb"))


class TensorRTGraph:
    """Input and returned full RGB are on host. CUDA work completes before return."""
    def __init__(self, path):
        import torch
        import tensorrt as trt

        self.torch = torch
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise RuntimeError("Cannot load this device's engine")
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.buffers = {}
        shapes = {"packed": (1, 9, 216, 384), "calibration": (1, 2), "rgb": (1, 3, 216, 384)}
        for name, shape in shapes.items():
            tensor_type = self.engine.get_tensor_dtype(name)
            dtype = {trt.float16: torch.float16, trt.float32: torch.float32}[tensor_type]
            if tuple(self.engine.get_tensor_shape(name)) != shape:
                raise ValueError(f"Unexpected engine shape for {name}")
            buf = torch.empty(shape, dtype=dtype, device="cuda")
            if not self.context.set_tensor_address(name, buf.data_ptr()):
                raise RuntimeError(f"Cannot bind {name}")
            self.buffers[name] = buf
        self.host = torch.empty((216, 384, 3), dtype=torch.uint8, pin_memory=True)
        self.stream.wait_stream(torch.cuda.current_stream())

    def __call__(self, packed, calibration):
        torch = self.torch
        with torch.cuda.stream(self.stream), torch.inference_mode():
            for name, a in (("packed", packed), ("calibration", calibration)):
                self.buffers[name].copy_(torch.from_numpy(a))
            if not self.context.execute_async_v3(stream_handle=self.stream.cuda_stream):
                raise RuntimeError("TensorRT execution failed")
            rgb = self.buffers["rgb"][0].float().mul(255).round().clamp(0, 255).byte()
            self.host.copy_(rgb.permute(1, 2, 0), non_blocking=True)
        self.stream.synchronize()
        return self.host.numpy().copy()


class Camera:
    def __init__(self, graph):
        self.graph = graph
        self.reset()

    def reset(self):
        self.history = History()
        self.center = -math.inf

    def process(self, raw, center_s, light, exposure_ms, black=128, white=3968):
        if raw.shape != (216, 384) or raw.dtype != np.uint16 or raw.max() > 4095 or not 0 <= black < white <= 4095:
            raise ValueError("Expected unpacked 216x384 RGGB12 and valid black/white levels")
        if not np.isfinite([center_s, light, exposure_ms]).all() or center_s <= self.center or min(light, exposure_ms) <= 0:
            raise ValueError("Expected increasing time and positive calibrated exposure")
        sites = to8((raw.astype("f4") - black) * (255. / (white - black)))
        direct = to8(mhc(sites))
        filtered = to8(mhc(filter_planes(sites, light, exposure_ms)))
        past = self.history.update(filtered, light * exposure_ms / 8.)
        packed = np.ascontiguousarray(np.concatenate((direct, filtered, past), axis=2).transpose(2, 0, 1)[None], dtype="f4")
        calibration = np.array([[np.log2(light / 200) / 3, (exposure_ms - 12) / 8]], dtype="f4")
        self.center = center_s
        return self.graph(packed, calibration)
