#!/usr/bin/env bash
# Local, loopback-only ZooKeeper. Usage: scripts/zookeeper.sh start|status|stop
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
python3 - "${1:-status}" <<'PY'
import fcntl
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

state = Path(os.environ['LLM_RPC_STATE_DIR']) / 'zookeeper'
state.mkdir(parents=True, exist_ok=True)
pidfile = state / 'server.pid'
config = state / 'zoo.cfg'
log = state / 'server.log'
prefix = Path(os.environ['LLM_RPC_DEPS_ROOT'])

def owned_pid():
    try:
        pid = int(pidfile.read_text())
        cmd = Path(f'/proc/{pid}/cmdline').read_bytes()
        if b'org.apache.zookeeper.server.quorum.QuorumPeerMain' in cmd and os.fsencode(config) in cmd:
            return pid
    except (OSError, ValueError):
        pass
    return None

def healthy():
    try:
        with socket.create_connection(('127.0.0.1', 2181), timeout=1) as conn:
            conn.sendall(b'ruok')
            return conn.recv(32) == b'imok'
    except OSError:
        return False

with (state / 'control.lock').open('w') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    action = sys.argv[1]
    pid = owned_pid()
    if action == 'status':
        ok = bool(pid and healthy())
        print(f'ZooKeeper {"running" if ok else "stopped"}; PID={pid}; 127.0.0.1:2181; log={log}')
        sys.exit(0 if ok else 1)
    if action == 'stop':
        if pid:
            os.kill(pid, signal.SIGTERM)
            for _ in range(100):
                if not owned_pid():
                    break
                time.sleep(.1)
            if owned_pid():
                sys.exit(f'ZooKeeper 仍未退出，请查看 {log}')
        pidfile.unlink(missing_ok=True)
        print('本地 ZooKeeper 已停止')
    elif action == 'start':
        if pid:
            if healthy():
                print(f'本地 ZooKeeper 已运行，PID={pid}')
                sys.exit(0)
            sys.exit(f'本地 ZooKeeper 进程仍在但未就绪，请查看 {log}')
        try:
            with socket.create_connection(('127.0.0.1', 2181), timeout=.5):
                sys.exit('2181 端口已被其他服务占用，本脚本不会停止它')
        except OSError:
            pass
        (state / 'data').mkdir(exist_ok=True)
        config.write_text(f'tickTime=2000\ndataDir={state}/data\nclientPort=2181\n'
                          'clientPortAddress=127.0.0.1\nmaxClientCnxns=60\n'
                          'autopurge.snapRetainCount=3\nautopurge.purgeInterval=1\n')
        jars = ['zookeeper.jar', 'slf4j-api.jar', 'slf4j-simple.jar', 'log4j-1.2.jar', 'jline.jar']
        classpath = ':'.join(str(prefix / 'share/java' / name) for name in jars)
        command = [str(Path(os.environ['JAVA_HOME']) / 'bin/java'), '-Xms32m', '-Xmx128m',
                   '-Dzookeeper.preAllocSize=1024', '-cp', classpath,
                   'org.apache.zookeeper.server.quorum.QuorumPeerMain', str(config)]
        with log.open('ab') as output:
            proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output,
                                    stderr=subprocess.STDOUT, start_new_session=True, cwd=state)
        pidfile.write_text(str(proc.pid))
        for _ in range(100):
            if proc.poll() is not None:
                sys.exit(f'ZooKeeper 启动失败，请查看 {log}')
            if healthy():
                print(f'ZooKeeper ready: 127.0.0.1:2181; PID={proc.pid}; log={log}')
                break
            time.sleep(.1)
        else:
            proc.terminate()
            sys.exit(f'ZooKeeper 就绪超时，请查看 {log}')
    else:
        sys.exit('用法：scripts/zookeeper.sh start|status|stop')
PY
