// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/core/extension.hpp"
#include "openvino/frontend/gguf/visibility.hpp"

namespace ov::frontend::gguf {

/// Keep Q5_K and Q6_K matrix weights as raw GGUF blocks.
///
/// Without this extension those weights are decoded and requantized to 8 bit. With it, a weight that is
/// the right-hand operand of a single MatMul becomes `GGUFDequantize(Constant u8 blocks)`, which a plugin with
/// kernels for the format (the GPU plugin's FullyConnectedGGUF) reads directly. Any other consumer of the
/// model gets the decoded values by constant folding, which makes the model larger and slower on it, so
/// register the extension only when the model is compiled for such a plugin.
class GGUF_FRONTEND_API NativeKQuantExtension : public ov::Extension {
public:
    OPENVINO_RTTI("gguf::NativeKQuantExtension", "", ov::Extension);

    NativeKQuantExtension();
    ~NativeKQuantExtension() override;
};

}  // namespace ov::frontend::gguf
