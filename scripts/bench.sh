#!/usr/bin/env bash
# Stage timings and output consistency: single process and P/D.
# Usage: scripts/bench.sh [MODEL_DIRECTORY_OR_SAFETENSORS]
# MODE=all|single|rpc, PROMPT_TOKENS=64, GEN_TOKENS=64, REPS=3,
# WARMUP=1, TIMEOUT_MS=300000, START_WORKERS=1, READY_TIMEOUT=180,
# PROMPT_IDS=csv, CONFIG=bin/test.conf, WORK=/tmp/llm_bench, OUT=$WORK/result.md
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="${1:-/mnt/windowsD/szq/HuggingFaceWeights/Qwen3-0.6B}"
[[ ! -d "$MODEL" ]] || MODEL="$MODEL/model.safetensors"
MODE="${MODE:-all}"
PROMPT_TOKENS="${PROMPT_TOKENS:-64}"
GEN_TOKENS="${GEN_TOKENS:-64}"
REPS="${REPS:-3}"
WARMUP="${WARMUP:-1}"
TIMEOUT_MS="${TIMEOUT_MS:-300000}"
READY_TIMEOUT="${READY_TIMEOUT:-180}"
START_WORKERS="${START_WORKERS:-1}"
CONFIG="${CONFIG:-$ROOT/bin/test.conf}"
WORK="${WORK:-/tmp/llm_bench}"
OUT="${OUT:-$WORK/result.md}"
cd "$ROOT"
[[ "$MODE" =~ ^(all|single|rpc)$ ]] || { echo 'MODE 应为 all/single/rpc' >&2; exit 1; }
[[ "$START_WORKERS" =~ ^[01]$ ]] || { echo 'START_WORKERS 应为 0/1' >&2; exit 1; }
# Validate before allocating caches, launching workers, or overwriting reports.
IDS=$(python3 - "$PROMPT_TOKENS" "$GEN_TOKENS" "$REPS" "$WARMUP" "$TIMEOUT_MS" "$READY_TIMEOUT" "${PROMPT_IDS:-}" <<'PY'
import sys
try:
    prompt, gen, reps, warmup, timeout, ready = map(int, sys.argv[1:7])
    assert 1 <= prompt <= 256 and 1 <= gen <= 257 and 1 <= reps <= 1000
    assert 0 <= warmup <= 1000 and 1 <= timeout <= 600000 and 1 <= ready <= 3600
    ids = list(map(int, sys.argv[7].split(','))) if sys.argv[7] else list(range(1000, 1000 + prompt))
    assert ids and all(0 <= i < 151936 for i in ids)
    assert len(ids) + gen - 1 <= 256
except (ValueError, AssertionError):
    sys.exit('参数无效：检查正整数范围、token IDs，以及 prompt + GEN_TOKENS - 1 <= 256')
print(','.join(map(str, ids)))
PY
)
python3 - "$MODEL" <<'CHECK'
import json, struct, sys
from pathlib import Path
try:
    path = Path(sys.argv[1])
    with path.open('rb') as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError('safetensors 文件头不完整')
        size = struct.unpack('<Q', prefix)[0]
        if not 2 <= size <= 100 * 1024 * 1024:
            raise ValueError('safetensors 文件头长度无效')
        header = json.loads(handle.read(size))
    expected = 8 + size + max(v['data_offsets'][1] for k, v in header.items() if k != '__metadata__')
    if path.stat().st_size != expected:
        raise ValueError('权重文件大小不匹配，请等待下载完成')
except (OSError, ValueError, KeyError, TypeError) as error:
    sys.exit(str(error))
CHECK
if [[ "$MODE" != rpc ]]; then
    [[ -x ./bin/llm_rpc_generate ]] || { echo '缺少 bin/llm_rpc_generate，请先编译' >&2; exit 1; }
fi
if [[ "$MODE" != single ]]; then
    [[ -f "$CONFIG" && -x ./bin/llm_rpc_inference_client ]] || { echo '缺少 RPC 客户端或配置，请先编译' >&2; exit 1; }
    if [[ "$START_WORKERS" == 1 ]]; then
        [[ -x ./bin/llm_rpc_inference_worker ]] || { echo '缺少 RPC worker，请先编译' >&2; exit 1; }
    fi
fi
mkdir -p "$WORK/logs" "$(dirname "$OUT")"
WORK="$(cd "$WORK" && pwd)"
JSONL="$WORK/runs.jsonl"
: > "$JSONL"
cat > "$WORK/record.py" <<'RECORD'
import json, sys
mode, rep, warmup = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rows = [json.loads(line) for line in sys.stdin if line.strip()]
if not rows:
    sys.exit('推理程序没有输出 JSON')
for i, row in enumerate(rows):
    row.update(mode=mode, rep=rep + i, warmup=i < warmup)
    print(json.dumps(row))
RECORD
cat > "$WORK/report.py" <<'REPORT'
import json, statistics, sys
from pathlib import Path
rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()]
summary = {}
for mode in ['single', 'cold', 'hot']:
    selected = [r for r in rows if r['mode'] == mode and not r['warmup']]
    if not selected:
        continue
    outputs = [r['output_ids'] for r in selected]
    if any(ids != outputs[0] for ids in outputs):
        sys.exit(mode + ' 重复运行输出不一致')
    def median(values):
        return statistics.median(values)
    if mode == 'single':
        data = dict(prefill_ms=median([r['prefill_ms'] for r in selected]),
                    generate_ms=median([r['decode_ms'] for r in selected]),
                    total_ms=median([r['prefill_ms'] + r['decode_ms'] for r in selected]))
    else:
        data = {label: median([r[key] / 1000 for r in selected]) for label, key in
                [('prefill_ms', 'prefill_us'), ('encode_ms', 'encode_us'),
                 ('import_ms', 'import_us'), ('generate_ms', 'generate_us'), ('total_ms', 'total_us')]}
        data['transfer_ms'] = median([(r['prefill_rpc_us'] - r['prefill_us'] - r['encode_us']) / 1000 for r in selected])
        data['snapshot_mib'] = median([r['snapshot_bytes'] / 1024**2 for r in selected])
        if any(r['prompt_forward_tokens'] != 0 for r in selected):
            sys.exit('Decode 出现 prompt 重算')
    data.update(samples=len(selected), output_tokens=len(outputs[0]), output_ids=outputs[0])
    summary[mode] = data
if not summary:
    sys.exit('没有有效样本')
outputs = [r['output_ids'] for r in summary.values()]
if any(ids != outputs[0] for ids in outputs):
    sys.exit('不同模式的输出 token 不一致')
Path(sys.argv[2]).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
print('| 模式 | 样本 | 输出 tokens | Prefill (ms) | KV 编码 (ms) | 传输+序列化 (ms) | KV 导入 (ms) | 生成 (ms) | 总耗时 (ms) | 快照 (MiB) |')
print('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
for mode, data in summary.items():
    label = {'single': '单进程', 'cold': 'P/D 新客户端', 'hot': 'P/D 热态'}[mode]
    values = [f"{data[key]:.2f}" if key in data else '-' for key in
              ['prefill_ms', 'encode_ms', 'transfer_ms', 'import_ms', 'generate_ms', 'total_ms', 'snapshot_mib']]
    print('| ' + label + ' | ' + str(data['samples']) + ' | ' + str(data['output_tokens']) + ' | ' + ' | '.join(values) + ' |')
print('\n各项按请求取中位数，排除热态预热样本；所测模式输出 token 一致，Decode 无 prompt 重算。')
print('单进程总耗时不计模型加载；P/D 总耗时包含两段 RPC。提前 EOS 时按实际输出记录。')
REPORT
trap 'echo "基准执行失败，推理错误日志位于 $WORK/logs/" >&2' ERR
pids=()
cleanup() {
    local pid
    for pid in "${pids[@]}"; do
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    done
}
trap cleanup EXIT

single() {
    local limit="$1" rep="$2"
    LLM_RPC_BENCH=1 ./bin/llm_rpc_generate "$MODEL" --tokens "$IDS" "$limit" \
        2>> "$WORK/logs/single.log" |
        python3 "$WORK/record.py" single "$rep" 0 >> "$JSONL"
}
rpc() {
    local mode="$1" limit="$2" repeats="$3" warmup="$4" rep="$5"
    LLM_RPC_REPEAT="$repeats" ./bin/llm_rpc_inference_client -i "$CONFIG" "$IDS" "$limit" "$TIMEOUT_MS" "$((1000 + rep))" \
        2>> "$WORK/logs/client.log" |
        python3 "$WORK/record.py" "$mode" "$rep" "$warmup" >> "$JSONL"
}
if [[ "$MODE" != rpc ]]; then
    echo "单进程：$REPS 轮生成与分段计时（不计权重加载）"
    for ((i=0; i<REPS; i++)); do
        single "$GEN_TOKENS" "$i"
        echo "  第 $((i + 1)) 轮完成"
    done
fi
if [[ "$MODE" != single ]]; then
    if [[ "$START_WORKERS" == 1 ]]; then
        sed 's/^rpcserverport=.*/rpcserverport=8101/' "$CONFIG" > "$WORK/prefill.conf"
        sed 's/^rpcserverport=.*/rpcserverport=8102/' "$CONFIG" > "$WORK/decode.conf"
        ./bin/llm_rpc_inference_worker prefill "$MODEL" -i "$WORK/prefill.conf" > "$WORK/logs/prefill.log" 2>&1 &
        pids+=("$!")
        ./bin/llm_rpc_inference_worker decode "$MODEL" -i "$WORK/decode.conf" > "$WORK/logs/decode.log" 2>&1 &
        pids+=("$!")
        ready=0
        for ((i=0; i<READY_TIMEOUT; i++)); do
            for pid in "${pids[@]}"; do
                kill -0 "$pid" 2>/dev/null || { echo "worker 退出，查看 $WORK/logs/ 下的日志" >&2; exit 1; }
            done
            if grep -q 'RpcProvider start service' "$WORK/logs/prefill.log" &&
               grep -q 'RpcProvider start service' "$WORK/logs/decode.log"; then
                ready=1; break
            fi
            sleep 1
        done
        [[ "$ready" == 1 ]] || { echo "worker 未就绪，查看 $WORK/logs/ 下的日志" >&2; exit 1; }
    fi
    echo "P/D 新客户端：每轮创建新客户端进程；worker 保持运行"
    for ((i=0; i<REPS; i++)); do
        rpc cold "$GEN_TOKENS" 1 0 "$i"
    done
    echo "P/D 热态：每组预热 $WARMUP 次，再采样 $REPS 次"
    rpc hot "$GEN_TOKENS" "$((REPS + WARMUP))" "$WARMUP" 0
fi
python3 "$WORK/report.py" "$JSONL" "$WORK/summary.json" | tee "$OUT"
echo "模型：$MODEL"
echo "结果：$OUT；统计：$WORK/summary.json；原始数据：$JSONL"
