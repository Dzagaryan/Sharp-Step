"""Compile the authors' CUDA operators against the isolated CUDA 12.8 toolkit."""
from pathlib import Path
import sys

from torch.utils.cpp_extension import load

root = Path(__file__).resolve().parents[1]
packages = root / 'RSCD' / 'packages_from_deepunrollnet'
name = sys.argv[1]
if name == 'correlation':
    src = packages / 'package_correlation' / 'correlation_package_lib'
    sources = [src / name for name in ('corr_cuda_kernel.cu', 'corr_cuda.cpp', 'python_bind.cc')]
    module = 'correlation_package_lib'
elif name == 'warp':
    src = packages / 'package_forward_warp' / 'forward_warp_package_lib'
    sources = [src / name for name in ('cuda_arithmetic.cu', 'cuda_common.cu', 'cuda_renderer.cu',
                                       'flow_forward_shift.cpp', 'python_bind.cc')]
    module = 'forward_warp_package_lib'
else:
    assert name == 'deform'
    src = root / 'detectron2/detectron2/layers/csrc/deformable'
    sources = [src / 'deform_conv_cuda.cu', src / 'deform_conv_cuda_kernel.cu',
               root / 'jcd-build/deform_bind.cc']
    module = 'sharpstep_detectron_cuda'
load(module, [str(file) for file in sources], extra_include_paths=[str(src)],
     build_directory=str(root / 'jcd-build' / name),
     extra_cflags=['-O2', '-DWITH_CUDA'], extra_cuda_cflags=['-O2', '-DWITH_CUDA'], verbose=True)
