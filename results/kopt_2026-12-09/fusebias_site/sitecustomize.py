"""A/B only: every `cudnn_hacc.module_conv` override runs the conv + bias plan (`module_conv_fused_bias`)."""
import fastforks.kernels.cudnn_hacc as _h

_h.module_conv = _h.module_conv_fused_bias
