// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "materialize_weights.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <numeric>
#include <optional>

#include "helper_ops/gguf_constant.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/gguf_dequantize.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/variadic_split.hpp"
#include "quant/weights.hpp"
#include "shared_weights.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::frontend::gguf::pass {
namespace {

// Consecutive rows [first, first + count) of one GGUF leaf.
struct RowRun {
    std::shared_ptr<const GGUFConstant> leaf;
    size_t first;
    size_t count;

    const GgufWeight& source() const {
        return leaf->source();
    }
};

struct WeightPlan {
    ov::Shape shape;
    std::vector<RowRun> runs;
    std::vector<int64_t> columns;

    void append(const RowRun& run) {
        if (!runs.empty() && runs.back().leaf == run.leaf && runs.back().first + runs.back().count == run.first)
            runs.back().count += run.count;
        else
            runs.push_back(run);
    }
};

bool compatible(const WeightPlan& lhs, const WeightPlan& rhs) {
    if (lhs.shape.size() != rhs.shape.size() || lhs.shape.empty() || lhs.runs.empty() || rhs.runs.empty() ||
        !std::equal(lhs.shape.begin() + 1, lhs.shape.end(), rhs.shape.begin() + 1) || lhs.columns != rhs.columns)
        return false;
    const auto& a = lhs.runs.front().source();
    const auto& b = rhs.runs.front().source();
    return gguf_same_unpacked_layout(a, b) && same_weight_conversion_policy(a.source_name, b.source_name);
}

using Plans = std::map<ov::Node*, std::optional<WeightPlan>>;

std::optional<std::vector<int64_t>> constant_values(const std::shared_ptr<ov::Node>& node) {
    const auto value = ov::as_type_ptr<ov::op::v0::Constant>(node);
    if (!value || !value->get_element_type().is_integral_number())
        return std::nullopt;
    return value->cast_vector<int64_t>();
}

const std::optional<WeightPlan>& plan_weight(const std::shared_ptr<ov::Node>& node, Plans& plans) {
    if (const auto found = plans.find(node.get()); found != plans.end())
        return found->second;
    std::optional<WeightPlan> result;
    if (const auto leaf = ov::as_type_ptr<GGUFConstant>(node)) {
        const auto& source = leaf->source();
        if (source.native && !source.shape.empty() && source.shape.size() <= 2 && ov::shape_size(source.shape) != 0 &&
            (source.shape.size() == 2 || gguf_weight_group_size(source) == 1)) {
            result = WeightPlan{source.shape, {{leaf, 0, source.shape[0]}}, {}};
        }
    } else if (const auto concat = ov::as_type_ptr<ov::op::v0::Concat>(node)) {
        if (concat->get_axis() == 0 && concat->get_input_size() >= 2) {
            result = plan_weight(concat->get_input_node_shared_ptr(0), plans);
            for (size_t i = 1; result && i < concat->get_input_size(); ++i) {
                const auto& next = plan_weight(concat->get_input_node_shared_ptr(i), plans);
                if (!next || !compatible(*result, *next)) {
                    result.reset();
                    break;
                }
                for (const auto& run : next->runs)
                    result->append(run);
                result->shape[0] += next->shape[0];
            }
        }
    } else if (ov::is_type<ov::op::util::GatherBase>(node) || ov::is_type<ov::op::v8::Slice>(node)) {
        const auto& input = plan_weight(node->get_input_node_shared_ptr(0), plans);
        std::vector<int64_t> selection;
        int64_t axis = -1;
        bool valid = false;
        if (input && ov::is_type<ov::op::v8::Slice>(node) && node->get_input_size() == 5) {
            const auto start = constant_values(node->get_input_node_shared_ptr(1));
            const auto stop = constant_values(node->get_input_node_shared_ptr(2));
            const auto step = constant_values(node->get_input_node_shared_ptr(3));
            const auto axes = constant_values(node->get_input_node_shared_ptr(4));
            if (start && stop && step && axes && start->size() == 1 && stop->size() == 1 && step->size() == 1 &&
                axes->size() == 1 && (*step)[0] > 0) {
                axis = ov::util::normalize((*axes)[0], input->shape.size());
                if (axis >= 0 && static_cast<size_t>(axis) < input->shape.size()) {
                    const auto extent = static_cast<int64_t>(input->shape[axis]);
                    const auto begin = std::clamp(ov::util::normalize((*start)[0], extent), int64_t{0}, extent);
                    const auto end = std::clamp(ov::util::normalize((*stop)[0], extent), int64_t{0}, extent);
                    for (auto i = begin; i < end;) {
                        selection.push_back(i);
                        if ((*step)[0] >= end - i)
                            break;
                        i += (*step)[0];
                    }
                    valid = true;
                }
            }
        } else if (input) {
            const auto indices = constant_values(node->get_input_node_shared_ptr(1));
            const auto axes = constant_values(node->get_input_node_shared_ptr(2));
            const auto gather = ov::as_type_ptr<ov::op::util::GatherBase>(node);
            if (indices && axes && axes->size() == 1 && gather && gather->get_batch_dims() == 0 &&
                node->get_input_shape(1).size() == 1) {
                axis = ov::util::normalize((*axes)[0], input->shape.size());
                selection = *indices;
                valid = axis >= 0 && static_cast<size_t>(axis) < input->shape.size();
                if (valid) {
                    const auto extent = static_cast<int64_t>(input->shape[axis]);
                    for (auto& index : selection) {
                        index = ov::util::normalize(index, extent);
                        valid &= index >= 0 && index < extent;
                    }
                }
            }
        }
        if (valid && !selection.empty()) {
            if (axis == 0) {
                std::vector<size_t> ends;
                for (const auto& run : input->runs)
                    ends.push_back((ends.empty() ? 0 : ends.back()) + run.count);
                WeightPlan plan{input->shape, {}, input->columns};
                for (const auto index : selection) {
                    const auto run =
                        std::upper_bound(ends.begin(), ends.end(), static_cast<size_t>(index)) - ends.begin();
                    const auto offset = static_cast<size_t>(index) - (run == 0 ? 0 : ends[run - 1]);
                    plan.append({input->runs[run].leaf, input->runs[run].first + offset, 1});
                }
                plan.shape[0] = selection.size();
                result = std::move(plan);
            } else if (axis == 1 && input->shape.size() == 2) {
                WeightPlan plan{input->shape, input->runs, {}};
                for (const auto index : selection)
                    plan.columns.push_back(input->columns.empty() ? index : input->columns[index]);
                if (std::all_of(plan.runs.begin(), plan.runs.end(), [&](const auto& run) {
                        return gguf_column_groups_are_aligned(run.source(), plan.columns);
                    })) {
                    plan.shape[1] = selection.size();
                    result = std::move(plan);
                }
            }
        }
    } else if (ov::is_type<ov::op::v1::Reshape>(node) || ov::is_type<ov::op::v0::Convert>(node) ||
               ov::is_type<ov::op::v1::Transpose>(node)) {
        const auto& input = plan_weight(node->get_input_node_shared_ptr(0), plans);
        if (input && node->get_output_partial_shape(0).is_static() && node->get_output_shape(0) == input->shape &&
            node->get_output_element_type(0) == ov::element::f32) {
            if (ov::is_type<ov::op::v1::Transpose>(node)) {
                const auto order = constant_values(node->get_input_node_shared_ptr(1));
                bool identity = order && order->size() == input->shape.size();
                for (size_t i = 0; identity && i < order->size(); ++i)
                    identity &= (*order)[i] == static_cast<int64_t>(i);
                if (identity)
                    result = input;
            } else
                result = input;
        }
    }
    return plans.emplace(node.get(), std::move(result)).first->second;
}

std::array<ov::Tensor*, 3> components(WeightTensors& tensors) {
    return {&tensors.weight, &tensors.scales, &tensors.zero_point};
}

GgufWeight source_rows(const GgufWeight& source, size_t first, size_t count) {
    auto result = source;
    const size_t row_bytes = source.data.get_byte_size() / source.shape[0];
    result.shape[0] = count;
    auto* pointer = const_cast<uint8_t*>(static_cast<const uint8_t*>(source.data.data())) + first * row_bytes;
    const auto data_shape =
        source.data.get_element_type() == ov::element::u8 ? ov::Shape{count * row_bytes} : result.shape;
    auto view = ov::Tensor(source.data.get_element_type(), data_shape, pointer);
    result.data = ov::Tensor(view, std::make_shared<ov::Tensor>(source.data));
    return result;
}

std::shared_ptr<ov::Node> materialize_plan(const WeightPlan& plan) {
    const auto& first_source = plan.runs.front().source();
    auto output = allocate_gguf_weight(first_source, plan.shape);
    const auto outputs = components(output);
    size_t begin = 0;
    for (const auto& run : plan.runs) {
        const size_t end = begin + run.count;
        auto source = source_rows(run.source(), run.first, run.count);
        WeightTensors views;
        const auto destinations = components(views);
        for (size_t i = 0; i < outputs.size(); ++i) {
            if (!*outputs[i])
                continue;
            auto shape = outputs[i]->get_shape();
            const auto row_bytes = outputs[i]->get_byte_size() / shape[0];
            shape[0] = end - begin;
            *destinations[i] = ov::Tensor(outputs[i]->get_element_type(),
                                          shape,
                                          static_cast<uint8_t*>(outputs[i]->data()) + begin * row_bytes);
        }
        if (plan.columns.empty()) {
            unpack_gguf_weight_into(source, views);
            evict_gguf_weight(source);
        } else {
            auto unpacked = unpack_gguf_weight(source);
            const auto inputs = components(unpacked);
            const auto group = gguf_weight_group_size(source);
            for (size_t i = 0; i < inputs.size(); ++i) {
                if (!*inputs[i])
                    continue;
                const auto input_row_bytes = inputs[i]->get_byte_size() / (end - begin);
                const auto output_row_bytes = destinations[i]->get_byte_size() / (end - begin);
                const auto block_bytes = input_row_bytes / (source.shape.back() / group);
                const auto* in = static_cast<const uint8_t*>(inputs[i]->data());
                auto* out = static_cast<uint8_t*>(destinations[i]->data());
                for (size_t r = 0; r < end - begin; ++r)
                    for (size_t col = 0; col < plan.columns.size(); col += group)
                        std::memcpy(out + r * output_row_bytes + col / group * block_bytes,
                                    in + r * input_row_bytes + plan.columns[col] / group * block_bytes,
                                    block_bytes);
            }
        }
        begin = end;
    }
    return make_weight_node(output, first_source.qtype, first_source.source_name);
}

// A Q5_K / Q6_K projection kept as GGUF blocks; null when `node` is not the right-hand operand of exactly one MatMul.
// Any other consumer (a Gather, a second MatMul) would make the plugin decode the whole weight.
std::shared_ptr<ov::Node> materialize_native_kquant(const std::shared_ptr<ov::Node>& node, const WeightPlan& plan) {
    using ov::op::internal::GGUFDequantize;
    constexpr size_t block_size = GGUFDequantize::block_size;
    if (plan.shape.size() != 2 || plan.runs.empty())
        return nullptr;
    const auto& first = plan.runs.front().source();
    if (!first.native || (first.qtype != GGUF_TYPE_Q5_K && first.qtype != GGUF_TYPE_Q6_K) ||
        plan.shape[1] % block_size != 0 || first.shape.size() != 2 || first.shape[1] % block_size != 0)
        return nullptr;
    const auto targets = node->output(0).get_target_inputs();
    if (targets.size() != 1 || targets.begin()->get_index() != 1)
        return nullptr;
    const auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(targets.begin()->get_node()->shared_from_this());
    if (!matmul || matmul->get_transpose_a() || !matmul->get_transpose_b())
        return nullptr;

    // A column selection either moves whole blocks, or is a permutation of all columns, which is applied to
    // the activation instead: W[:, columns] x A == W x A[order].
    std::vector<size_t> block_columns;
    std::vector<int64_t> activation_order;
    if (!plan.columns.empty()) {
        if (plan.columns.size() != plan.shape[1])
            return nullptr;
        bool whole_blocks = true;
        for (size_t i = 0; whole_blocks && i < plan.columns.size(); i += block_size) {
            const auto base = static_cast<size_t>(plan.columns[i]);
            whole_blocks = base % block_size == 0;
            for (size_t j = 1; whole_blocks && j < block_size; ++j)
                whole_blocks = static_cast<size_t>(plan.columns[i + j]) == base + j;
            if (whole_blocks)
                block_columns.push_back(base / block_size);
        }
        if (!whole_blocks) {
            block_columns.clear();
            if (first.shape[1] != plan.shape[1])
                return nullptr;
            activation_order.assign(plan.columns.size(), -1);
            for (size_t j = 0; j < plan.columns.size(); ++j) {
                const auto column = static_cast<size_t>(plan.columns[j]);
                if (column >= activation_order.size() || activation_order[column] >= 0)
                    return nullptr;
                activation_order[column] = static_cast<int64_t>(j);
            }
        }
    }

    const auto format = first.qtype == GGUF_TYPE_Q5_K ? GGUFDequantize::Format::Q5_K : GGUFDequantize::Format::Q6_K;
    const size_t block_bytes = GGUFDequantize::block_bytes(format);
    const size_t source_row_bytes = first.shape[1] / block_size * block_bytes;
    const size_t row_bytes = plan.shape[1] / block_size * block_bytes;
    for (const auto& run : plan.runs) {
        const auto& source = run.source();
        if (source.data.get_byte_size() != source.shape[0] * source_row_bytes)
            return nullptr;
    }

    ov::Tensor blocks;
    const auto& whole = plan.runs.front();
    if (block_columns.empty() && plan.runs.size() == 1 && whole.first == 0 && whole.count == whole.source().shape[0]) {
        // The mapped file bytes are used as they are.
        const auto& data = whole.source().data;
        const ov::Tensor view(ov::element::u8, ov::Shape{plan.shape[0], row_bytes}, const_cast<void*>(data.data()));
        blocks = ov::Tensor(view, std::make_shared<ov::Tensor>(data));
    } else {
        blocks = ov::Tensor(ov::element::u8, ov::Shape{plan.shape[0], row_bytes});
        auto* out = static_cast<uint8_t*>(blocks.data());
        for (const auto& run : plan.runs) {
            const auto* rows = static_cast<const uint8_t*>(run.source().data.data()) + run.first * source_row_bytes;
            for (size_t r = 0; r < run.count; ++r, rows += source_row_bytes) {
                if (block_columns.empty()) {
                    std::memcpy(out, rows, row_bytes);
                    out += row_bytes;
                } else {
                    for (const auto column : block_columns) {
                        std::memcpy(out, rows + column * block_bytes, block_bytes);
                        out += block_bytes;
                    }
                }
            }
        }
    }
    if (!activation_order.empty()) {
        auto indices = ov::op::v0::Constant::create(ov::element::i64, {activation_order.size()}, activation_order);
        auto axis = ov::op::v0::Constant::create(ov::element::i64, {}, {-1});
        auto reordered = std::make_shared<ov::op::v8::Gather>(matmul->input_value(0), indices, axis);
        ov::copy_runtime_info(matmul, reordered);
        matmul->input(0).replace_source_output(reordered);
    }
    auto constant = std::make_shared<ov::op::v0::Constant>(blocks);
    return std::make_shared<GGUFDequantize>(constant, format, ov::element::f32);
}

void fuse_projections(const std::shared_ptr<ov::Model>& model) {
    using MatMul = ov::op::v0::MatMul;
    std::map<std::pair<ov::Node*, size_t>, std::vector<std::shared_ptr<MatMul>>> groups;
    Plans plans;
    for (const auto& node : model->get_ordered_ops()) {
        const auto matmul = ov::as_type_ptr<MatMul>(node);
        if (!matmul || matmul->get_transpose_a() || !matmul->get_transpose_b())
            continue;
        const auto& plan = plan_weight(matmul->get_input_node_shared_ptr(1), plans);
        if (!plan || plan->shape.size() != 2 || !gguf_is_q2_0_family(plan->runs.front().source().qtype))
            continue;
        const auto input = matmul->input_value(0);
        groups[{input.get_node(), input.get_index()}].push_back(matmul);
    }
    for (const auto& [input, candidates] : groups) {
        std::vector<bool> used(candidates.size());
        for (size_t first = 0; first < candidates.size(); ++first) {
            if (used[first])
                continue;
            const auto& first_plan = plan_weight(candidates[first]->get_input_node_shared_ptr(1), plans);
            std::vector<std::shared_ptr<MatMul>> projections{candidates[first]};
            ov::OutputVector weights{candidates[first]->input_value(1)};
            std::vector<int64_t> lengths{static_cast<int64_t>(first_plan->shape[0])};
            for (size_t i = first + 1; i < candidates.size(); ++i) {
                if (used[i])
                    continue;
                const auto& plan = plan_weight(candidates[i]->get_input_node_shared_ptr(1), plans);
                if (!compatible(*first_plan, *plan))
                    continue;
                projections.push_back(candidates[i]);
                weights.push_back(candidates[i]->input_value(1));
                lengths.push_back(plan->shape[0]);
                used[i] = true;
            }
            if (projections.size() == 1)
                continue;
            auto concat = std::make_shared<ov::op::v0::Concat>(weights, 0);
            auto merged = std::make_shared<MatMul>(projections.front()->input_value(0), concat, false, true);
            auto axis = ov::op::v0::Constant::create(ov::element::i64, {}, {-1});
            auto sizes = ov::op::v0::Constant::create(ov::element::i64, {lengths.size()}, lengths);
            auto split = std::make_shared<ov::op::v1::VariadicSplit>(merged, axis, sizes);
            ov::copy_runtime_info(ov::NodeVector(projections.begin(), projections.end()), {concat, merged, split});
            for (size_t i = 0; i < projections.size(); ++i)
                ov::replace_node(projections[i], ov::OutputVector{split->output(i)});
        }
    }
}

bool collect_projection_weights(const std::shared_ptr<ov::Node>& node, Plans& plans, ov::OutputVector& weights) {
    if (const auto& plan = plan_weight(node, plans)) {
        if (plan->shape.size() != 2)
            return false;
        weights.push_back(node);
        return true;
    }
    const auto concat = ov::as_type_ptr<ov::op::v0::Concat>(node);
    if (!concat || concat->get_axis() != 0)
        return false;
    for (const auto& input : concat->input_values())
        if (!collect_projection_weights(input.get_node_shared_ptr(), plans, weights))
            return false;
    return true;
}

void separate_incompatible_projections(const std::shared_ptr<ov::Model>& model) {
    Plans plans;
    for (const auto& node : model->get_ordered_ops()) {
        const auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(node);
        if (!matmul || matmul->get_transpose_a() || !matmul->get_transpose_b())
            continue;
        const auto concat = ov::as_type_ptr<ov::op::v0::Concat>(matmul->get_input_node_shared_ptr(1));
        if (!concat || concat->get_axis() != 0 || plan_weight(concat, plans))
            continue;
        ov::OutputVector weights;
        if (!collect_projection_weights(concat, plans, weights))
            continue;
        ov::OutputVector outputs;
        for (const auto& weight : weights) {
            auto projection = std::make_shared<ov::op::v0::MatMul>(matmul->input_value(0), weight, false, true);
            ov::copy_runtime_info(matmul, projection);
            outputs.push_back(projection);
        }
        auto replacement = std::make_shared<ov::op::v0::Concat>(outputs, -1);
        replacement->set_friendly_name(matmul->get_friendly_name());
        ov::copy_runtime_info(matmul, replacement);
        ov::replace_node(matmul, replacement);
    }
}

// Weights are deferred while GET_ROWS translates, so its packed-row lookup is applied once they exist.
void gather_packed_rows(const std::shared_ptr<ov::Model>& model) {
    for (const auto& node : model->get_ordered_ops()) {
        const auto gather = ov::as_type_ptr<ov::op::v8::Gather>(node);
        if (!gather || gather->get_batch_dims() != 0 ||
            constant_values(gather->get_input_node_shared_ptr(2)) != std::vector<int64_t>{0})
            continue;
        if (const auto packed = gather_packed_u2_rows(gather->input_value(0), gather->input_value(1)))
            ov::replace_node_update_name(gather, packed);
    }
}

}  // namespace

MaterializeGGUFWeights::MaterializeGGUFWeights(std::shared_ptr<SharedWeights> shared_weights, bool native_kquants)
    : m_shared_weights(std::move(shared_weights)),
      m_native_kquants(native_kquants) {}

bool MaterializeGGUFWeights::run_on_model(const std::shared_ptr<ov::Model>& model) {
    bool changed = false;
    for (const auto& node : model->get_ordered_ops())
        changed |= ov::op::util::process_subgraph(*this, node);
    separate_incompatible_projections(model);
    fuse_projections(model);
    Plans plans;
    const auto nodes = model->get_ordered_ops();
    std::vector<std::pair<std::shared_ptr<ov::Node>, const WeightPlan*>> roots;
    for (const auto& node : nodes) {
        if (ov::is_type<GGUFConstant>(node))
            continue;
        const auto& plan = plan_weight(node, plans);
        if (!plan)
            continue;
        bool root = false;
        for (const auto& consumer : node->output(0).get_target_inputs())
            root |= !plan_weight(consumer.get_node()->shared_from_this(), plans).has_value();
        if (root)
            roots.emplace_back(node, &*plan);
    }
    for (const auto& [node, plan] : roots) {
        auto materialized = m_native_kquants ? materialize_native_kquant(node, *plan) : nullptr;
        if (!materialized)
            materialized = materialize_plan(*plan);
        OPENVINO_ASSERT(materialized->get_output_shape(0) == node->get_output_shape(0) &&
                            materialized->get_output_element_type(0) == node->get_output_element_type(0),
                        "Folded GGUF weight has unexpected shape or type");
        ov::replace_node_update_name(node, materialized);
        changed = true;
    }
    for (const auto& node : model->get_ordered_ops())
        if (const auto weight = ov::as_type_ptr<GGUFConstant>(node)) {
            // A weight read straight by its MatMul has no wrapper node, so it is not among the roots above.
            if (m_native_kquants) {
                if (const auto& plan = plan_weight(weight, plans)) {
                    if (auto native = materialize_native_kquant(weight, *plan)) {
                        ov::replace_node_update_name(weight, native);
                        changed = true;
                        continue;
                    }
                }
            }
            // Raw cgraph weights only: llama.cpp converts the same weights once per graph topology.
            const auto& source = weight->source();
            const auto build = [&] {
                return weight->materialize()->output(0);
            };
            const auto materialized = m_shared_weights && !source.native
                                          ? m_shared_weights->get(source, build).get_node_shared_ptr()
                                          : build().get_node_shared_ptr();
            OPENVINO_ASSERT(materialized->get_output_partial_shape(0) == weight->get_output_partial_shape(0) &&
                                materialized->get_output_element_type(0) == weight->get_output_element_type(0),
                            "Materialized GGUF weight has unexpected shape or type: ",
                            weight->source().source_name);
            ov::replace_node_update_name(weight, materialized);
            changed = true;
        }
    if (changed)
        gather_packed_rows(model);
    return changed;
}

}  // namespace ov::frontend::gguf::pass
