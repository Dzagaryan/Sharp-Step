#include <torch/extension.h>
#include "deform_conv.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("modulated_deform_conv_forward", &detectron2::modulated_deform_conv_forward);
}
