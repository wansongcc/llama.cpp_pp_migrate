#!/usr/bin/env python3
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('/home/cc/llama.cpp')
SEED = os.environ.get('PP_RESEARCH_SEED', '')
if not SEED.isdigit():
    raise SystemExit('PP_RESEARCH_SEED must be a nonnegative integer')
OUT = ROOT / f'artifacts/pp-jetson-stage3/async-chain-state-real-seed{SEED}-{int(time.time())}-{os.getpid()}'
MODEL = ROOT / 'Qwen_Qwen3.5-35B-A3B-Q4_K_M.gguf'
PORTS = range(55301, 55305)
GPU_MIN_FREE_MIB = 2048
HOST_MIN_AVAILABLE_KIB = 20 * 1024 * 1024


def check_idle():
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True, timeout=5)
    gpu = [tuple(int(value) for value in line.split(',')) for line in output.splitlines()]
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True, timeout=5)
    if {row[0] for row in gpu} != set(range(4)) or any(used > 256 or utilization > 5 for _, used, utilization in gpu) or processes.strip():
        raise RuntimeError('four idle GPUs are required before the experiment starts')


def resources():
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True, timeout=5)
    gpu = {int(a): int(b) for a, b in (line.split(',') for line in output.splitlines())}
    with open('/proc/meminfo') as file:
        host = next(int(line.split()[1]) for line in file if line.startswith('MemAvailable:'))
    return gpu, host


def check_resources(log):
    gpu, host = resources()
    log.write(f'{time.time():.3f} free_mib={gpu} host_available_kib={host}\n')
    log.flush()
    if set(gpu) != set(range(4)) or min(gpu.values()) < GPU_MIN_FREE_MIB or host < HOST_MIN_AVAILABLE_KIB:
        raise RuntimeError('resource threshold reached')


def stop(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def run():
    check_idle()
    OUT.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith(('LLAMA_PP_', 'GGML_RPC_', 'GGML_SCHED_'))}
    env['NVIDIA_TF32_OVERRIDE'] = '0'
    env['GGML_RPC_GRAPH_CACHE'] = '1'
    servers = []
    files = []
    proc = None
    with (OUT / 'resources.log').open('w') as monitor:
        check_resources(monitor)
        for port in PORTS:
            with socket.socket() as sock:
                if sock.connect_ex(('127.0.0.1', port)) == 0:
                    raise RuntimeError(f'port {port} is already in use')
        try:
            for gpu, port in enumerate(PORTS):
                rpc_env = dict(env, CUDA_VISIBLE_DEVICES=str(gpu))
                log = (OUT / f'rpc-{gpu}.log').open('w')
                files.append(log)
                cmd = [str(ROOT / 'build-pp-cuda/bin/ggml-rpc-server'), '--device', 'CUDA0', '--host', '127.0.0.1', '--port', str(port)]
                servers.append(subprocess.Popen(cmd, env=rpc_env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                if any(server.poll() is not None for server in servers):
                    raise RuntimeError('RPC server exited during startup')
                listeners = subprocess.check_output(['ss', '-lnt'], text=True)
                if all(f'127.0.0.1:{port} ' in listeners for port in PORTS):
                    break
                time.sleep(0.5)
            else:
                raise RuntimeError('RPC listeners did not start')
            test_env = dict(env, CUDA_VISIBLE_DEVICES='', LLAMA_PP_DIRECT_FENCE='1', LLAMA_PP_REPLAY_ONE_FENCE='1',
                            LLAMA_PP_GDN_COMPARE='1', LLAMA_PP_GDN_GPU_BUILD='1', LLAMA_PP_GDN_GPU_RESIDENT='1',
                            LLAMA_PP_GDN_GPU_CHAIN='1', LLAMA_PP_GDN_GPU_REUSE='1', LLAMA_PP_GDN_GPU_ONLY='1',
                            LLAMA_PP_GDN_PACK_CAPTURE='1', LLAMA_PP_GDN_PACK_COPY='1', LLAMA_PP_GDN_PACK_PREWARM='1')
            for name, suffix, rounds in [('async-read', 16, 1)]:
                phase_env = dict(test_env)
                if name == 'async-read':
                    phase_env['LLAMA_PP_GDN_ASYNC_CAPTURE'] = '1'
                    phase_env['LLAMA_PP_GDN_ASYNC_CHAIN'] = '1'
                    phase_env['LLAMA_PP_GDN_PACK_COMPARE'] = '1'
                    phase_env['LLAMA_PP_STATE_CHECK'] = '1'
                    phase_env['LLAMA_PP_GDN_PROGRESS_WAIT_US'] = '5000'
                cmd = ['/tmp/llama-pp-laptop-sm86/bin/test-llama-archs', '--pp-rpc-list', ','.join(f'127.0.0.1:{port}' for port in PORTS),
                       '--pp-split', '12.5,13.5,9,6', '--pp-model', str(MODEL), '--pp-async', '128', '8', '12', '13',
                       str(suffix), '0', str(rounds), '65536', '--pp-async-prepare', '--pp-async-prepare-warm',
                       '--pp-async-prepare-transfer', '--pp-async-prepare-replay', '--seed', SEED]
                print(f'starting {name}', flush=True)
                with (OUT / f'{name}.log').open('w') as log:
                    proc = subprocess.Popen(cmd, env=phase_env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    deadline = time.monotonic() + 600
                    while proc.poll() is None:
                        check_resources(monitor)
                        if time.monotonic() > deadline or any(server.poll() is not None for server in servers):
                            raise RuntimeError(f'{name} timeout or RPC server exited')
                        time.sleep(1)
                    if proc.returncode != 0:
                        raise RuntimeError(f'{name} exited {proc.returncode}')
                    proc = None
                print(f'{name} completed', flush=True)
        finally:
            if proc is not None:
                stop(proc)
            for server in servers:
                stop(server)
            for file in files:
                file.close()
            check_resources(monitor)


if __name__ == '__main__':
    try:
        run()
    except Exception as error:
        print(f'experiment stopped: {error}', file=sys.stderr)
        sys.exit(1)
