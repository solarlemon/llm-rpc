#pragma once

#include "model.hpp"
#include <algorithm>
#include <list>
#include <memory>

namespace llm_rpc
{
    namespace inference
    {
        // 每个 Prefill Worker 拥有独立缓存，与该进程加载的模型绑定。
        // 调用方串行访问，Match 的借用指针只在下一次写入前使用。
        class PromptCache
        {
        public:
            // find() 的查询结果结构体。
            struct Match
            {
                const KVCache *cache = nullptr; // 命中的只读 KV Cache 指针；未命中时为 nullptr
                std::size_t tokens = 0;         // 可直接复用的前缀 token 数量
                TokenId first_token = 0;        // 仅完整 prompt 命中（tokens == prompt.size()）时有效
            };

            // 以字节为单位设置缓存预算；budget_bytes == 0 表示禁用缓存。
            explicit PromptCache(std::size_t budget_bytes) : budget_bytes_(budget_bytes) {}

            // 判断缓存是否处于启用状态。
            bool enabled() const noexcept { return budget_bytes_ != 0; }

            // 在缓存中查找与 prompt 匹配度最高的条目（优先完整匹配，其次最长前缀匹配）。
            Match find(const std::vector<TokenId> &prompt)
            {
                // 为空直接返回默认构造
                if (prompt.empty())
                    return {};

                auto best = entries_.end();
                std::size_t matched = 0;
                // 遍历 entries_，对每个条目计算 same（新 prompt 与条目 prompt 的前缀匹配长度），
                // 记录最长的 same 及其条目迭代器 best。
                for (auto it = entries_.begin(); it != entries_.end(); ++it)
                {
                    // 比较实际 token 序列，搜索由字节预算限制的小型缓存。
                    const auto same = static_cast<std::size_t>(
                        std::mismatch(prompt.begin(), prompt.end(), it->prompt.begin(),
                                      it->prompt.end())
                            .first -
                        prompt.begin());

                    // 完整匹配：长度与内容完全一致，可直接复用 KV 及首 token。
                    if (same == prompt.size() && same == it->prompt.size())
                    {
                        best = it;
                        matched = same;
                        break;
                    }

                    // 即使新 prompt 是旧 prompt 的严格前缀，也要重算最后一个 token
                    // 才能得到新请求的首 token。旧条目只保存其完整 prompt 的首 token。
                    const auto reusable = std::min(same, prompt.size() - 1);
                    if (reusable > matched)
                    {
                        best = it;
                        matched = reusable;
                    }
                }
                // 说明没有找到匹配的条目
                if (best == entries_.end())
                    return {};

                // 命中后将该条目移动到链表头部，维护 LRU 访问顺序。
                entries_.splice(entries_.begin(), entries_, best);
                return {best->kv.get(), matched, matched == prompt.size() ? best->first_token : 0};
            }

            // 在 Prefill 完成后，把对齐的完整结果收缩为只读紧凑副本并写入缓存，同时在预算内执行 LRU 淘汰。
            void remember(const std::vector<TokenId> &prompt, const KVCache &source, TokenId first_token)
            {
                // 仅缓存启用、非空且 KV 有效长度与 prompt 完全对齐的完整结果。
                if (!enabled() || prompt.empty() || source.valid_len() != prompt.size())
                    return;

                // 估算条目总字节开销（未包含链表节点与 vector 分配器额外开销）。
                const auto bytes = source.valid_bytes() + prompt.size() * sizeof(TokenId) + sizeof(Entry);
                if (bytes > budget_bytes_)
                    return;

                // 使用减法判断避免 used_bytes_ + bytes 发生无符号整数溢出。
                while (used_bytes_ > budget_bytes_ - bytes)
                {
                    used_bytes_ -= entries_.back().bytes;
                    entries_.pop_back();
                }

                // 只为有效位置分配内存。共享条目发布后只读，续算时复制到请求自己的缓存。
                auto shape = source.shape();
                shape.capacity = prompt.size();
                auto compact = std::make_unique<KVCache>(shape);// 分配紧凑的只读 KV Cache
                compact->copy_prefix_from(source, prompt.size());
                entries_.push_front({prompt, std::move(compact), first_token, bytes});
                used_bytes_ += bytes;
            }

        private:
            // 缓存条目：保存完整 prompt 用于校验，保存只读紧凑 KV 供后续请求拷贝复用。
            struct Entry
            {
                std::vector<TokenId> prompt;
                std::unique_ptr<const KVCache> kv;
                TokenId first_token;
                std::size_t bytes;
            };

            std::list<Entry> entries_;   // 表头为最近使用，超预算时从表尾淘汰
            std::size_t budget_bytes_;   // 缓存字节预算上限
            std::size_t used_bytes_ = 0; // 当前已使用的估算字节数
        };
    }
}