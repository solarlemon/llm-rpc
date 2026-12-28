#include "generation.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace
{
    using namespace llm_rpc::inference;
    using Clock = std::chrono::steady_clock;

    int positive(const std::string &value)
    {
        std::size_t consumed = 0;
        const int result = std::stoi(value, &consumed);
        if (consumed != value.size() || result <= 0)
            throw std::invalid_argument("expected a positive integer: " + value);
        return result;
    }

    struct Run
    {
        Logits logits;
        PrefillMatmulTiming ops;
        double prefill_ms = 0;
    };

    Run measure(const Model &model, const std::vector<TokenId> &ids, KVCache &cache,
                std::size_t chunk, PrefillMatmul kernel)
    {
        // KV Cache 已提前分配，重置也放在计时之外。
        cache.reset();
        Run run;
        const auto begin = Clock::now();
        run.logits = model.prefill(ids, cache, chunk, {}, kernel, &run.ops);
        run.prefill_ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
        return run;
    }

    float difference(float a, float b)
    {
        if (!std::isfinite(a) || !std::isfinite(b))
            throw std::runtime_error("nonfinite value in prefill comparison");
        return std::abs(a - b);
    }

    float logit_error(const Logits &a, const Logits &b)
    {
        if (a.size() != b.size())
            throw std::runtime_error("logits size mismatch");
        float error = 0;
        for (std::size_t i = 0; i < a.size(); ++i)
            error = std::max(error, difference(a[i], b[i]));
        return error;
    }

    float kv_error(const KVCache &a, const KVCache &b, std::size_t positions)
    {
        if (a.valid_len() != positions || b.valid_len() != positions)
            throw std::runtime_error("KV length mismatch");
        const auto shape = a.shape();
        float error = 0;
        for (std::size_t layer = 0; layer < shape.layers; ++layer)
            for (std::size_t pos = 0; pos < positions; ++pos)
                for (std::size_t head = 0; head < shape.kv_heads; ++head)
                    for (std::size_t dim = 0; dim < shape.head_dim; ++dim)
                    {
                        error = std::max(error, difference(a.key(layer, pos, head, dim),
                                                           b.key(layer, pos, head, dim)));
                        error = std::max(error, difference(a.value(layer, pos, head, dim),
                                                           b.value(layer, pos, head, dim)));
                    }
        return error;
    }

    void print_run(const Run &run)
    {
        std::cout << "{\"prefill_ms\":" << run.prefill_ms
                  << ",\"matmul_ms\":" << run.ops.matmul_ms
                  << ",\"packing_ms\":" << run.ops.packing_ms
                  << ",\"q_proj_ms\":" << run.ops.query_ms
                  << ",\"gate_proj_ms\":" << run.ops.gate_ms
                  << ",\"matmul_calls\":" << run.ops.calls << '}';
    }
}

int main(int argc, char **argv)
{
    try
    {
        if (argc < 6)
            throw std::invalid_argument("Usage: llm_rpc_prefill_matmul_bench MODEL CHUNK REPS GEN LENGTH [LENGTH...]");
        const Model model(argv[1]);
        if (!model.uses_qwen())
            throw std::invalid_argument("benchmark expects a Qwen checkpoint");
        const int chunk = positive(argv[2]), reps = positive(argv[3]), gen = positive(argv[4]);
        const auto shape = model.cache_shape();
        std::vector<int> lengths;
        for (int i = 5; i < argc; ++i)
        {
            const auto length = positive(argv[i]);
            validate_budget(length, shape.capacity, gen);
            lengths.push_back(length);
        }
        KVCache baseline_cache(shape), packed_cache(shape);
        // 共用一份已加载的权重，两条路径各预热一次。
        const std::vector<TokenId> warmup(std::min<std::size_t>(chunk, shape.capacity), 1000);
        model.prefill(warmup, baseline_cache, chunk, {}, PrefillMatmul::baseline);
        model.prefill(warmup, packed_cache, chunk, {}, PrefillMatmul::packed);

        for (int length : lengths)
        {
            std::vector<TokenId> ids(length);
            for (int i = 0; i < length; ++i)
                ids[i] = 1000 + i;

            for (int rep = 0; rep < reps; ++rep)
            {
                Run baseline, packed;
                // 交替执行顺序，减少固定先后顺序对测量的影响。
                if (rep % 2 == 0)
                {
                    baseline = measure(model, ids, baseline_cache, chunk, PrefillMatmul::baseline);
                    packed = measure(model, ids, packed_cache, chunk, PrefillMatmul::packed);
                }
                else
                {
                    packed = measure(model, ids, packed_cache, chunk, PrefillMatmul::packed);
                    baseline = measure(model, ids, baseline_cache, chunk, PrefillMatmul::baseline);
                }

                const float logits = logit_error(baseline.logits, packed.logits);
                const auto first = Model::greedy(baseline.logits);
                if (logits > 1e-3f || first != Model::greedy(packed.logits))
                    throw std::runtime_error("prefill logits or greedy first token mismatch");
                if (baseline.ops.calls != packed.ops.calls || baseline.ops.calls == 0)
                    throw std::runtime_error("prefill operator call counts differ");

                std::cout << "{\"tokens\":" << length << ",\"rep\":" << rep
                          << ",\"baseline\":";
                print_run(baseline);
                std::cout << ",\"packed\":";
                print_run(packed);
                std::cout << ",\"max_logits_abs_error\":" << logits;

                // 每种输入长度在首轮逐元素比较有效 KV，再从各自的缓存开始 greedy 续写。
                // 这些校验在完整 Prefill 计时结束后执行。
                if (rep == 0)
                {
                    const float kv = kv_error(baseline_cache, packed_cache, length);
                    if (kv > 1e-4f)
                        throw std::runtime_error("prefill KV mismatch");
                    const auto a = generate(model, baseline_cache, first, gen);
                    const auto b = generate(model, packed_cache, first, gen);
                    const float decode_logits = logit_error(a.last_decode_logits, b.last_decode_logits);
                    if (a.tokens != b.tokens || std::strcmp(a.reason, b.reason) != 0 ||
                        a.decode_calls != b.decode_calls || decode_logits > 1e-3f)
                        throw std::runtime_error("greedy continuation mismatch");
                    std::cout << ",\"max_kv_abs_error\":" << kv
                              << ",\"max_decode_logits_abs_error\":" << decode_logits
                              << ",\"decode_calls\":" << a.decode_calls
                              << ",\"finish_reason\":\"" << a.reason << "\",\"output_ids\":[";
                    for (std::size_t i = 0; i < a.tokens.size(); ++i)
                        std::cout << (i == 0 ? "" : ",") << a.tokens[i];
                    std::cout << ']';
                }
                std::cout << '}' << std::endl;
            }
        }
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
