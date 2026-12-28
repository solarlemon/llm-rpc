#!/usr/bin/env bash
# Load with: source scripts/env.sh
export LLM_RPC_DEPS_ROOT="${LLM_RPC_DEPS_ROOT:-$HOME/.local/share/llm-rpc/env/usr}"
if [[ ! -x "$LLM_RPC_DEPS_ROOT/bin/cmake" ]]; then
    echo "未找到本地依赖目录：$LLM_RPC_DEPS_ROOT" >&2
    return 1 2>/dev/null || exit 1
fi
export JAVA_HOME="$LLM_RPC_DEPS_ROOT/lib/jvm/java-17-openjdk-amd64"
export PATH="$LLM_RPC_DEPS_ROOT/bin:$JAVA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$LLM_RPC_DEPS_ROOT/lib:$LLM_RPC_DEPS_ROOT/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="$LLM_RPC_DEPS_ROOT/lib:$LLM_RPC_DEPS_ROOT/lib/x86_64-linux-gnu${LIBRARY_PATH:+:$LIBRARY_PATH}"
export CPATH="$LLM_RPC_DEPS_ROOT/include:$LLM_RPC_DEPS_ROOT/include/x86_64-linux-gnu${CPATH:+:$CPATH}"
export CMAKE_PREFIX_PATH="$LLM_RPC_DEPS_ROOT${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
export LLM_RPC_STATE_DIR="${LLM_RPC_STATE_DIR:-$HOME/.local/share/llm-rpc/run}"
