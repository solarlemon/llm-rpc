#include "inference_rpc.pb.h"
#include "snapshot.hpp"
#include "prompt_cache.hpp"
#include "generation.hpp"
#include "rpc_application.h"
#include "rpc_provider.h"
#include "rpc_controller.h"
#include "rpc_transport.h"

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <mutex>

namespace
{
    using namespace llm_rpc;
    using namespace llm_rpc::inference;

    using Clock = std::chrono::steady_clock; // 分段计时统一用单调时钟

    // 把时钟间隔折算成微秒，回传给客户端做分段统计
    std::uint32_t to_us(Clock::duration span)
    {
        return static_cast<std::uint32_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(span).count());
    }

    // 通用工作流包装器：处理互斥、取消（断连/超时）、异常捕获、回调
    template <class Reply, class Work>
    void RunWorker(std::mutex &slot, google::protobuf::RpcController *controller,
                   std::uint32_t timeout, Reply *reply,
                   google::protobuf::Closure *done, Work work)
    {
        const auto started = std::chrono::steady_clock::now();
        {
            // 1. 尝试加锁（std::try_to_lock），不阻塞等待。
            // 因为大模型占显存大，一个 Worker 进程通常只允许同时跑一个请求。
            std::unique_lock<std::mutex> lock(slot, std::try_to_lock);
            try
            {
                if (!lock)
                    throw std::runtime_error("inference worker busy");

                // 2. 校验超时时间（不能为 0，也不能超过 10 分钟）
                if (!timeout || timeout > 600000)
                    throw std::invalid_argument("invalid inference timeout");

                // 3. 取消条件有两个来源：
                //    a) 客户端断开连接（IO 线程置位 CancelToken，毫秒级生效）
                //    b) 超时 deadline（兜底：网络分区等场景不会收到 FIN）
                const auto deadline = std::chrono::steady_clock::now() +
                                      std::chrono::milliseconds(timeout);
                const Cancel cancelled = [controller, deadline]
                {
                    return (controller && controller->IsCanceled()) ||
                           std::chrono::steady_clock::now() >= deadline;
                };

                // 4. 执行真正的推理工作；内部每层/每 token 会检查取消
                work(cancelled);

                // 5. 结束后若已取消，结果作废（客户端已经不要了），但槽位照常释放
                if (cancelled())
                    throw std::runtime_error("inference cancelled");
            }
            catch (const std::exception &error)
            {
                // 6. 捕获任何异常，清空 Reply，并把错误信息返回给客户端
                const bool disconnected = controller && controller->IsCanceled();
                reply->Clear();
                reply->set_error(disconnected
                                     ? "request cancelled: client disconnected"
                                     : error.what());
                if (disconnected)
                {
                    const auto now = std::chrono::steady_clock::now();
                    const auto *owner = dynamic_cast<const RpcController *>(controller);
                    const auto stamp = owner ? owner->GetCancelToken() : nullptr;
                    const auto detected =
                        (stamp && stamp->DisconnectedAt())
                            ? std::chrono::duration_cast<std::chrono::milliseconds>(
                                  now.time_since_epoch() -
                                  std::chrono::steady_clock::duration(stamp->DisconnectedAt()))
                                  .count()
                            : -1LL;
                    std::clog << "[worker] cancelled: detected " << detected
                              << " ms after disconnect, slot held "
                              << std::chrono::duration_cast<std::chrono::milliseconds>(
                                     now - started)
                                     .count()
                              << " ms\n";
                }
            }
        } // 释放锁，允许下一个请求进入

        // 7. 执行 RPC 回调，把 Reply 发送回客户端（客户端已断开时由 provider 跳过发送）
        done->Run();
    }

    std::size_t prefill_cache_budget()
    {
        // 读取环境变量 LLM_RPC_PREFILL_CACHE_MIB 并将其换算为字节级缓存预算

        // 读取 Prefill Worker 的缓存预算环境变量（单位：MiB）。
        const char *value = std::getenv("LLM_RPC_PREFILL_CACHE_MIB");
        // 未设置时返回 0，表示禁用 PromptCache。
        if (!value)
            return 0;

        const std::string text(value);
        // 仅允许非负十进制整数；空串、符号、小数或附加单位均视为非法配置。
        if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
            throw std::invalid_argument("LLM_RPC_PREFILL_CACHE_MIB must be a nonnegative integer");

        // 解析为无符号 64 位整数（超范围时由 std::stoull 抛出 std::out_of_range）。
        const auto mib = std::stoull(text);

        // 换算为字节前先做上界除法检查，防止 std::size_t 乘法溢出。
        if (mib > std::numeric_limits<std::size_t>::max() / (1024 * 1024))
            throw std::invalid_argument("LLM_RPC_PREFILL_CACHE_MIB too large");

        // MiB -> Bytes（1 MiB = 1024 * 1024 bytes）。
        return static_cast<std::size_t>(mib) * 1024 * 1024;
    }

    // Prefill 工作节点：计算 KV Cache 并打包
    class PrefillWorker final : public PrefillService
    {
    public:
        explicit PrefillWorker(const std::string &path)
            : prefix_cache_(prefill_cache_budget()), model_(path) {}

        void RunPrefill(google::protobuf::RpcController *controller,
                        const PrefillRequest *request,
                        PrefillReply *reply, google::protobuf::Closure *done) override
        {
            RunWorker(slot_, controller, request->timeout_ms(), reply, done,
                      [&](const Cancel &cancelled)
                      {
                          // 1. 校验 Prompt 长度
                          if (request->prompt_size() <= 0 ||
                              request->prompt_size() > model_.config().capacity)
                              throw std::invalid_argument("invalid prompt length");

                          // 2. 把 Protobuf 的数组转成 C++ 的 vector
                          const std::vector<TokenId> prompt(request->prompt().begin(),
                                                            request->prompt().end());

                          // 3. 按缓存开关与请求级 bypass 标志查询最长公共前缀。
                          const bool use_cache = prefix_cache_.enabled() && !request->bypass_prefill_cache();
                          PromptCache::Match match;
                          if (use_cache)
                          {
                              const auto begin = Clock::now();
                              match = prefix_cache_.find(prompt);
                              reply->set_cache_lookup_us(to_us(Clock::now() - begin));
                          }

                          // 完整命中可直接编码只读缓存，跳过前向计算，本次请求仍使用自己的 request_id。
                          // 部分命中先拷贝已提交的前缀，再从该位置计算后缀。
                          std::unique_ptr<KVCache> working;
                          const KVCache *ready = match.cache;
                          TokenId first_token = match.first_token;
                          if (match.tokens != prompt.size())
                          {
                              auto begin = Clock::now();
                              working = std::make_unique<KVCache>(model_.cache_shape());
                              if (match.tokens)
                              {
                                  // 仅恢复可复用的前缀 KV，避免直接修改缓存中的只读条目。
                                  working->copy_prefix_from(*match.cache, match.tokens);
                                  reply->set_cache_restore_us(to_us(Clock::now() - begin));
                                  begin = Clock::now();
                              }
                              // 对未命中后缀（含严格前缀场景下的末位 token）执行前向计算。
                              const std::vector<TokenId> suffix(prompt.begin() + match.tokens, prompt.end());
                              const auto logits = model_.prefill(suffix, *working, 8, cancelled);
                              first_token = Model::greedy(logits);
                              reply->set_prefill_forward_tokens(suffix.size());
                              reply->set_prefill_us(to_us(Clock::now() - begin));
                              ready = working.get();
                          }
                          reply->set_reused_prompt_tokens(match.tokens);

                          // Decode 始终接收完整请求的有效 K/V；共享前缀只减少 Prefill 的计算。
                          if (cancelled())
                              throw std::runtime_error("mini_cancelled");
                          const auto encode_begin = Clock::now();
                          reply->set_snapshot(KVSnapshot::encode(
                              model_, *ready, first_token, request->request_id(),
                              rpc_max_frame - 4096, cancelled));
                          reply->set_encode_us(to_us(Clock::now() - encode_begin));
                          // 仅在发生过新计算、启用缓存且未被取消时回写完整前缀缓存。
                          if (working && use_cache && !cancelled())
                          {
                              const auto begin = Clock::now();
                              prefix_cache_.remember(prompt, *working, first_token);
                              reply->set_cache_store_us(to_us(Clock::now() - begin));
                          }
                          reply->set_request_id(request->request_id());
                      });
        }

    private:
        // 缓存只属于当前模型进程，查找、淘汰与编码均在 slot_ 持有期间执行。
        PromptCache prefix_cache_;
        Model model_;
        std::mutex slot_;
    };

    // Decode 工作节点：接收快照并连续生成
    class DecodeWorker final : public DecodeService
    {
    public:
        explicit DecodeWorker(const std::string &path) : model_(path) {}

        void RunDecode(google::protobuf::RpcController *controller,
                       const DecodeRequest *request,
                       DecodeReply *reply, google::protobuf::Closure *done) override
        {
            RunWorker(slot_, controller, request->timeout_ms(), reply, done,
                      [&](const Cancel &cancelled)
                      {
                          // 1. 从 RPC 包里解码出 KV Cache 快照
                          const auto import_begin = Clock::now();
                          auto state = KVSnapshot::decode(request->snapshot(), model_);
                          const auto import_end = Clock::now();

                          // 2. 校验 Request ID（防止路由错乱）
                          if (state.request_id != request->request_id())
                              throw std::invalid_argument("snapshot request ID mismatch");

                          // 3. 校验生成长度预算
                          if (request->max_tokens() == 0 ||
                              request->max_tokens() > model_.cache_shape().capacity + 1)
                              throw std::invalid_argument("invalid generation limit");
                          validate_budget(state.cache->valid_len(),
                                          model_.cache_shape().capacity,
                                          request->max_tokens());

                          // 4. 开始连续生成（复用 generation.hpp 的 generate 逻辑）
                          const auto generate_begin = Clock::now();
                          const auto result = generate(model_, *state.cache, state.first_token,
                                                       request->max_tokens(), cancelled);
                          const auto generate_end = Clock::now();

                          // 5. 把生成出来的所有 Token 塞进 Reply 返回
                          for (const auto token : result.tokens)
                              reply->add_tokens(token);
                          reply->set_finish_reason(result.reason);
                          reply->set_decode_forward_calls(result.decode_calls);
                          reply->set_prompt_forward_tokens(0); // Decode 阶段不需要前向 prompt
                          // 6. 回传分段耗时：快照导入 与 生成
                          reply->set_import_us(to_us(import_end - import_begin));
                          reply->set_generate_us(to_us(generate_end - generate_begin));
                          reply->set_request_id(request->request_id());
                      });
        }

    private:
        Model model_;
        std::mutex slot_;
    };

}

int main(int argc, char **argv)
{
    try
    {
        if (argc != 5 || std::string(argv[3]) != "-i")
            throw std::invalid_argument("Usage: llm_rpc_inference_worker prefill|decode MODEL -i CONFIG");

        const std::string role = argv[1]; // "prefill" 或 "decode"
        char *config_args[] = {argv[0], argv[3], argv[4], nullptr};
        RpcApplication::Init(3, config_args); // 初始化 RPC 框架（加载配置）

        RpcProvider provider;
        if (role == "prefill")
            //  读取 PrefillWorker 的 ServiceDescriptor，建立 service_map（保存服务名和方法描述符）。
            //  此时服务只在本地内存里
            provider.NotifyService(new PrefillWorker(argv[2]));
        else if (role == "decode")
            provider.NotifyService(new DecodeWorker(argv[2]));
        else
            throw std::invalid_argument("unknown inference worker role");

        // 启动 muduo 的 TcpServer 监听端口。创建 ZkClient 并连接 ZK，然后遍历刚才的 service_map，把服务注册到 ZK 上。
        // 对于大模型推理，留 2 个线程刚好能保证计算和序列化并行（一个在算，另一个在打包发送）。
        provider.Run(2);
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
