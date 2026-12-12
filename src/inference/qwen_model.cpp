#include "model.hpp"
#include "safetensors.hh"

#include <cstring>
#include <stdexcept>

namespace llm_rpc
{
    namespace inference
    {
        void Model::load_qwen(const std::string &checkpoint)
        {
            safetensors::safetensors_t weights;
            std::string error;
            if (!safetensors::mmap_from_file(checkpoint, &weights, nullptr, &error) ||
                !safetensors::validate_data_offsets(weights, error))
                throw std::runtime_error("invalid Qwen safetensors: " + error);

            // Supported official BF16 profiles; every tensor shape is checked below.
            const bool qwen3 = weights.tensors.count("model.layers.0.self_attn.q_norm.weight") != 0;
            config_ = qwen3 ? Config{1024, 3072, 28, 16, 8, 151936, 256, 128}
                            : Config{896, 4864, 24, 14, 2, 151936, 256, 64};
            qwen_ = true;
            const std::size_t dim = config_.dim, hidden = config_.hidden_dim,
                              head = head_width(), query = head * config_.heads,
                              kv = head * config_.kv_heads;
            auto tensor = [&](const std::string &name, std::vector<std::size_t> shape)
            {
                safetensors::tensor_t info{};
                if (!weights.tensors.at(name, &info) || info.shape != shape ||
                    info.dtype != safetensors::kBFLOAT16)
                    throw std::runtime_error("missing or incompatible BF16 tensor: " + name);
                std::size_t count = 1;
                for (const auto n : shape)
                    count *= n;
                const auto begin = info.data_offsets[0], end = info.data_offsets[1];
                if (end < begin || end > weights.databuffer_size || end - begin != count * 2)
                    throw std::runtime_error("invalid tensor extent: " + name);
                const auto *bytes = weights.databuffer_addr + begin;
                std::vector<float> result(count);
                for (std::size_t i = 0; i < count; ++i)
                {
                    const std::uint32_t bits = (std::uint32_t(bytes[2 * i]) << 16) |
                                               (std::uint32_t(bytes[2 * i + 1]) << 24);
                    if ((bits & 0x7f800000U) == 0x7f800000U)
                        throw std::runtime_error("nonfinite tensor: " + name);
                    std::memcpy(&result[i], &bits, sizeof(bits));
                }
                return result;
            };
            embedding_ = tensor("model.embed_tokens.weight", {151936, dim});
            // Some exports preserve both copies of a tied output embedding.
            // Accept them only when they are byte-identical, without retaining
            // another FP32 vocabulary matrix in memory.
            if (weights.tensors.count("lm_head.weight"))
            {
                safetensors::tensor_t head{}, embedding{};
                weights.tensors.at("lm_head.weight", &head);
                weights.tensors.at("model.embed_tokens.weight", &embedding);
                const auto bytes = embedding_.size() * 2;
                if (head.shape != embedding.shape || head.dtype != safetensors::kBFLOAT16 ||
                    head.data_offsets[1] < head.data_offsets[0] ||
                    head.data_offsets[1] > weights.databuffer_size ||
                    head.data_offsets[1] - head.data_offsets[0] != bytes ||
                    std::memcmp(weights.databuffer_addr + head.data_offsets[0],
                                weights.databuffer_addr + embedding.data_offsets[0], bytes) != 0)
                    throw std::runtime_error("lm_head must match the tied Qwen embedding");
            }
            final_norm_ = tensor("model.norm.weight", {dim});
            layers_.resize(config_.layers);
            for (std::size_t i = 0; i < layers_.size(); ++i)
            {
                auto &layer = layers_[i];
                const auto base = "model.layers." + std::to_string(i) + ".";
                layer.attention_norm = tensor(base + "input_layernorm.weight", {dim});
                layer.ffn_norm = tensor(base + "post_attention_layernorm.weight", {dim});
                layer.q = tensor(base + "self_attn.q_proj.weight", {query, dim});
                layer.k = tensor(base + "self_attn.k_proj.weight", {kv, dim});
                layer.v = tensor(base + "self_attn.v_proj.weight", {kv, dim});
                if (qwen3)
                {
                    layer.q_norm = tensor(base + "self_attn.q_norm.weight", {head});
                    layer.k_norm = tensor(base + "self_attn.k_norm.weight", {head});
                }
                else
                {
                    layer.q_bias = tensor(base + "self_attn.q_proj.bias", {query});
                    layer.k_bias = tensor(base + "self_attn.k_proj.bias", {kv});
                    layer.v_bias = tensor(base + "self_attn.v_proj.bias", {kv});
                }
                layer.projection = tensor(base + "self_attn.o_proj.weight", {dim, query});
                layer.gate = tensor(base + "mlp.gate_proj.weight", {hidden, dim});
                layer.down = tensor(base + "mlp.down_proj.weight", {dim, hidden});
                layer.up = tensor(base + "mlp.up_proj.weight", {hidden, dim});
            }
            // Include a profile tag so different forward/KV semantics cannot share a snapshot.
            fingerprint_ = 14695981039346656037ULL;
            for (const char byte : std::string(qwen3 ? "qwen3-0.6b-fp32-kv256-v1"
                                                   : "qwen2.5-0.5b-fp32-kv256-v1"))
                fingerprint_ = (fingerprint_ ^ static_cast<unsigned char>(byte)) * 1099511628211ULL;
            for (std::size_t i = 0; i < weights.mmap_size; ++i)
                fingerprint_ = (fingerprint_ ^ weights.mmap_addr[i]) * 1099511628211ULL;
        }
    }
}
