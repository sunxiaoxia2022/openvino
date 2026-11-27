// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Tests for the native k-quant weight path of MaterializeGGUFWeights: a Q5_K / Q6_K weight read by one MatMul
// stays raw GGUF blocks behind a GGUFDequantize, and the model computes what the decoded weight would.

#include <cstring>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "gtest/gtest.h"
#include "helper_ops/gguf_constant.hpp"
#include "op_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/gguf_dequantize.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "pass/materialize_weights.hpp"

namespace {
using namespace ov::frontend::gguf;
using ov::op::internal::GGUFDequantize;

constexpr size_t kCols = 512;  // two 256-value blocks per row
constexpr size_t kTokens = 3;

size_t block_bytes(GgufTensorType type) {
    return GGUFDequantize::block_bytes(type == GGUF_TYPE_Q5_K ? GGUFDequantize::Format::Q5_K
                                                              : GGUFDequantize::Format::Q6_K);
}

GGUFDequantize::Format format_of(GgufTensorType type) {
    return type == GGUF_TYPE_Q5_K ? GGUFDequantize::Format::Q5_K : GGUFDequantize::Format::Q6_K;
}

// Pseudo-random blocks with small finite f16 scales.
GgufWeight kquant(GgufTensorType type, size_t rows, uint32_t seed, const std::string& name) {
    GgufWeight weight;
    const size_t row_bytes = kCols / GGUFDequantize::block_size * block_bytes(type);
    weight.data = ov::Tensor(ov::element::u8, ov::Shape{rows * row_bytes});
    weight.shape = {rows, kCols};
    weight.qtype = type;
    weight.source_name = name;
    auto* bytes = weight.data.data<uint8_t>();
    uint32_t state = seed * 2654435761u + 1;
    for (size_t i = 0; i < rows * row_bytes; ++i) {
        state = state * 1664525u + 1013904223u;
        bytes[i] = static_cast<uint8_t>(state >> 24);
    }
    for (size_t block = 0; block < rows * kCols / GGUFDequantize::block_size; ++block) {
        auto* start = bytes + block * block_bytes(type);
        const auto d = ov::float16(0.001f * static_cast<float>(1 + block % 3)).to_bits();
        const size_t d_offset = type == GGUF_TYPE_Q5_K ? 0 : 208;
        std::memcpy(start + d_offset, &d, sizeof(d));
        if (type == GGUF_TYPE_Q5_K)
            std::memcpy(start + 2, &d, sizeof(d));
    }
    return weight;
}

ov::TensorVector evaluate(const std::shared_ptr<ov::Model>& model, const ov::TensorVector& inputs = {}) {
    ov::TensorVector outputs;
    for (const auto& output : model->outputs())
        outputs.emplace_back(output.get_element_type(), output.get_shape());
    EXPECT_TRUE(model->evaluate(outputs, inputs));
    return outputs;
}

// The weight as GGUFDequantize decodes it: [rows, kCols] f32.
std::vector<float> decode(const GgufWeight& weight) {
    const size_t rows = weight.shape[0];
    const size_t row_bytes = kCols / GGUFDequantize::block_size * block_bytes(weight.qtype);
    auto blocks = std::make_shared<ov::op::v0::Constant>(ov::element::u8,
                                                         ov::Shape{rows, row_bytes},
                                                         weight.data.data());
    auto dequantize = std::make_shared<GGUFDequantize>(blocks, format_of(weight.qtype), ov::element::f32);
    const auto decoded = evaluate(std::make_shared<ov::Model>(ov::OutputVector{dequantize}, ov::ParameterVector{}))[0];
    return {decoded.data<float>(), decoded.data<float>() + decoded.get_size()};
}

ov::Tensor activations() {
    ov::Tensor input(ov::element::f32, ov::Shape{kTokens, kCols});
    auto* data = input.data<float>();
    for (size_t i = 0; i < input.get_size(); ++i)
        data[i] = static_cast<float>((i * 37) % 23) / 11.0f - 1.0f;
    return input;
}

// y = x * W^T for decoded weights `w` of shape [rows, kCols].
void expect_projection(const ov::Tensor& output, const std::vector<float>& w, size_t rows) {
    ASSERT_EQ(output.get_shape(), (ov::Shape{kTokens, rows}));
    const auto input = activations();
    for (size_t token = 0; token < kTokens; ++token) {
        for (size_t row = 0; row < rows; ++row) {
            float expected = 0.0f;
            for (size_t col = 0; col < kCols; ++col)
                expected += input.data<float>()[token * kCols + col] * w[row * kCols + col];
            EXPECT_NEAR(output.data<float>()[token * rows + row], expected, 1e-3f * std::max(1.0f, std::abs(expected)))
                << "token " << token << " row " << row;
        }
    }
}

// MatMul(x, weight^T) with `users` independent MatMuls reading the weight.
std::shared_ptr<ov::Model> projection(const ov::Output<ov::Node>& weight, size_t users = 1) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{kTokens, kCols});
    ov::OutputVector outputs;
    for (size_t i = 0; i < users; ++i)
        outputs.push_back(std::make_shared<ov::op::v0::MatMul>(input, weight, false, true));
    return std::make_shared<ov::Model>(outputs, ov::ParameterVector{input});
}

std::shared_ptr<ov::Node> column_gather(const ov::Output<ov::Node>& weight, const std::vector<int64_t>& columns) {
    return std::make_shared<ov::op::v8::Gather>(
        weight,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{columns.size()}, columns),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {1}));
}

std::shared_ptr<GGUFDequantize> find_dequantize(const std::shared_ptr<ov::Model>& model) {
    for (const auto& node : model->get_ordered_ops())
        if (const auto dequantize = ov::as_type_ptr<GGUFDequantize>(node))
            return dequantize;
    return nullptr;
}

void materialize(const std::shared_ptr<ov::Model>& model, bool native = true) {
    pass::MaterializeGGUFWeights({}, native).run_on_model(model);
    EXPECT_EQ(count_ops_of_type<GGUFConstant>(model), 0);
    model->validate_nodes_and_infer_types();
}

const ov::Tensor& blocks_of(const std::shared_ptr<GGUFDequantize>& dequantize) {
    static ov::Tensor holder;
    const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(dequantize->get_input_node_shared_ptr(0));
    EXPECT_TRUE(constant);
    holder = constant->get_tensor_view();
    return holder;
}

constexpr GgufTensorType kTypes[] = {GGUF_TYPE_Q5_K, GGUF_TYPE_Q6_K};

}  // namespace

// The mapped bytes are used as they are, and the model computes with the decoded weight.
TEST(GGUFNativeKQuant, WholeWeightKeepsBlocks) {
    for (const auto type : kTypes) {
        const auto weight = kquant(type, 4, 1, "blk.0.ffn_down.weight");
        auto model = projection(std::make_shared<GGUFConstant>(weight));
        materialize(model);

        const auto dequantize = find_dequantize(model);
        ASSERT_TRUE(dequantize) << type;
        EXPECT_EQ(dequantize->get_format(), format_of(type));
        EXPECT_EQ(blocks_of(dequantize).data(), weight.data.data()) << "the blocks should not be copied";
        EXPECT_EQ(blocks_of(dequantize).get_shape(),
                  (ov::Shape{4, kCols / GGUFDequantize::block_size * block_bytes(type)}));
        expect_projection(evaluate(model, {activations()})[0], decode(weight), 4);
    }
}

// Without the extension every k-quant weight keeps its requantized form.
TEST(GGUFNativeKQuant, OffByDefault) {
    auto model = projection(std::make_shared<GGUFConstant>(kquant(GGUF_TYPE_Q6_K, 4, 2, "blk.0.ffn_down.weight")));
    materialize(model, false);
    EXPECT_FALSE(find_dequantize(model));
}

// A weight another consumer reads would be decoded whole by the plugin, so it is requantized instead.
TEST(GGUFNativeKQuant, SharedWeightIsNotNative) {
    auto model = projection(std::make_shared<GGUFConstant>(kquant(GGUF_TYPE_Q6_K, 4, 3, "blk.0.ffn_down.weight")), 2);
    materialize(model);
    EXPECT_FALSE(find_dequantize(model));
}

// Raw cgraph weights are not read from a mapped file and keep their own conversion.
TEST(GGUFNativeKQuant, CgraphWeightIsNotNative) {
    auto weight = kquant(GGUF_TYPE_Q6_K, 4, 4, "blk.0.ffn_down.weight");
    weight.native = false;
    auto model = projection(std::make_shared<GGUFConstant>(weight));
    materialize(model);
    EXPECT_FALSE(find_dequantize(model));
}

// Rows of several weights are joined in the order of the Concat.
TEST(GGUFNativeKQuant, ConcatenatedRowsAreJoined) {
    for (const auto type : kTypes) {
        const auto first = kquant(type, 2, 5, "blk.0.attn_q.weight");
        const auto second = kquant(type, 3, 6, "blk.0.attn_k.weight");
        auto concat = std::make_shared<ov::op::v0::Concat>(
            ov::OutputVector{std::make_shared<GGUFConstant>(first), std::make_shared<GGUFConstant>(second)},
            0);
        auto model = projection(concat);
        materialize(model);

        const auto dequantize = find_dequantize(model);
        ASSERT_TRUE(dequantize) << type;
        const auto& blocks = blocks_of(dequantize);
        ASSERT_EQ(blocks.get_byte_size(), first.data.get_byte_size() + second.data.get_byte_size());
        EXPECT_EQ(std::memcmp(blocks.data(), first.data.data(), first.data.get_byte_size()), 0);
        EXPECT_EQ(std::memcmp(static_cast<const uint8_t*>(blocks.data()) + first.data.get_byte_size(),
                              second.data.data(),
                              second.data.get_byte_size()),
                  0);

        auto expected = decode(first);
        const auto tail = decode(second);
        expected.insert(expected.end(), tail.begin(), tail.end());
        expect_projection(evaluate(model, {activations()})[0], expected, 5);
    }
}

// Swapping whole 256-value blocks only moves bytes: no operation is added to the activation.
TEST(GGUFNativeKQuant, BlockAlignedColumnsMoveBlocks) {
    for (const auto type : kTypes) {
        const auto weight = kquant(type, 4, 7, "blk.0.ssm_out.weight");
        std::vector<int64_t> columns(kCols);
        for (size_t col = 0; col < kCols; ++col)
            columns[col] = static_cast<int64_t>((col + 256) % kCols);
        auto model = projection(column_gather(std::make_shared<GGUFConstant>(weight), columns));
        materialize(model);

        ASSERT_TRUE(find_dequantize(model)) << type;
        EXPECT_EQ(count_ops_of_type<ov::op::v8::Gather>(model), 0);

        const auto decoded = decode(weight);
        std::vector<float> expected(decoded.size());
        for (size_t row = 0; row < 4; ++row)
            for (size_t col = 0; col < kCols; ++col)
                expected[row * kCols + col] = decoded[row * kCols + columns[col]];
        expect_projection(evaluate(model, {activations()})[0], expected, 4);
    }
}

// A permutation inside blocks cannot move bytes, so it is applied to the activation instead.
TEST(GGUFNativeKQuant, PermutationMovesToActivation) {
    for (const auto type : kTypes) {
        const auto weight = kquant(type, 4, 8, "blk.0.ssm_out.weight");
        std::vector<int64_t> columns(kCols);
        for (size_t col = 0; col < kCols; ++col) {
            const size_t group = col / 128;
            columns[col] = static_cast<int64_t>((group ^ 1) * 128 + col % 128);  // swaps neighbouring 128-groups
        }
        auto model = projection(column_gather(std::make_shared<GGUFConstant>(weight), columns));
        materialize(model);

        const auto dequantize = find_dequantize(model);
        ASSERT_TRUE(dequantize) << type;
        EXPECT_EQ(std::memcmp(blocks_of(dequantize).data(), weight.data.data(), weight.data.get_byte_size()), 0)
            << "the blocks keep the file order";
        EXPECT_EQ(count_ops_of_type<ov::op::v8::Gather>(model), 1);

        const auto decoded = decode(weight);
        std::vector<float> expected(decoded.size());
        for (size_t row = 0; row < 4; ++row)
            for (size_t col = 0; col < kCols; ++col)
                expected[row * kCols + col] = decoded[row * kCols + columns[col]];
        expect_projection(evaluate(model, {activations()})[0], expected, 4);
    }
}

// Repeating a column is neither a block move nor a permutation.
TEST(GGUFNativeKQuant, RepeatedColumnIsNotNative) {
    std::vector<int64_t> columns(kCols);
    for (size_t col = 0; col < kCols; ++col)
        columns[col] = static_cast<int64_t>(col);
    columns[1] = 0;
    auto model = projection(
        column_gather(std::make_shared<GGUFConstant>(kquant(GGUF_TYPE_Q5_K, 4, 9, "blk.0.ssm_out.weight")), columns));
    materialize(model);
    EXPECT_FALSE(find_dequantize(model));
}
