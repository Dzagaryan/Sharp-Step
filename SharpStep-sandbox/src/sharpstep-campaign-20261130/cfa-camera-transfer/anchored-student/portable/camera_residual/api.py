"""A causal CPU stream for the calibrated RGGB12 input."""
from collections import deque
from pathlib import Path
import cv2
import numpy as np
import torch
from .operator import Residual, Stream


def configure_cpu(threads=1):
    """Call once at application startup. Torch and OpenCV thread counts are process-wide."""
    if type(threads) is not int or threads < 1:
        raise ValueError('threads must be a positive integer')
    cv2.setNumThreads(1)
    torch.set_num_threads(threads)


class CameraResidual:
    def __init__(self, training_fold='train', implementation='frozen'):
        if implementation not in ('frozen','optimized'):
            raise ValueError('Use frozen or optimized inference')
        self.implementation=implementation
        if training_fold not in ('train','holdout'):
            raise ValueError('Use one of the two frozen training folds')
        self.fold=training_fold
        self.model=Residual().eval().to(memory_format=torch.channels_last)
        path=Path(__file__).resolve().parent/(training_fold+'-residual.pt')
        self.model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        self.reset()

    def reset(self):
        """Start a new sequence. The first frame uses only its current RAW input."""
        if self.implementation=='optimized':
            from .optimized import Optimized
            self.stream=Optimized(self.fold,self.model)
            self.stream.calls=deque(maxlen=0)
        else:
            self.stream=Stream(self.fold,self.model)

    def process(self, code, center_s, electrons_per_8ms, exposure_ms):
        """Return full uint8 RGB, in scene-linear reference coding; consume one uint16 mosaic."""
        if not isinstance(code,np.ndarray) or code.dtype!=np.uint16 or code.shape!=(216,384):
            raise ValueError('Expected unpacked uint16 calibrated RAW12, shape (216,384)')
        return self.stream.process(code,center_s,electrons_per_8ms,exposure_ms)
