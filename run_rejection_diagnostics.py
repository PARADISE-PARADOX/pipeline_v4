#!/usr/bin/env python3
"""Diagnostic: re-query vLLM with a relaxed system role for high-refusal samples.

Saves results to output/rejection_diagnostics.json.
This version starts vLLM with the same environment and process setup as main.py.
"""
import atexit
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

_script_dir = Path(__file__).parent.resolve()
sys.path.insert(0, str(_script_dir))

from common import call_qwen3_vl, load_config

ROOT = _script_dir
DATA_PATH = ROOT / 'output' / 'final_combined_dataset.json'
OUT_PATH = ROOT / 'output' / 'rejection_diagnostics.json'

REF_PAT = re.compile(r"cannot|can't|unable to|抱歉|无法|不能|拒绝", re.I)

VLLM_PROCESS = None
VLLM_LOG_FILE = None
KEEP_VLLM = False


def _stop_vllm_process():
    global VLLM_PROCESS, VLLM_LOG_FILE
    killed = False

    if VLLM_PROCESS:
        pgid = None
        try:
            pgid = os.getpgid(VLLM_PROCESS.pid)
        except Exception:
            pass
        if pgid and pgid != os.getpgid(os.getpid()):
            try:
                os.killpg(pgid, signal.SIGTERM)
                killed = True
                for _ in range(10):
                    try:
                        os.killpg(pgid, 0)
                        time.sleep(0.5)
                    except OSError:
                        break
                else:
                    os.killpg(pgid, signal.SIGKILL)
            except Exception:
                pass
        try:
            VLLM_PROCESS.wait(timeout=3)
        except Exception:
            pass
        VLLM_PROCESS = None

    try:
        subprocess.run(['fuser', '-k', '-n', 'tcp', '8000'], capture_output=True, timeout=5)
        killed = True
    except Exception:
        pass

    if VLLM_LOG_FILE and not VLLM_LOG_FILE.closed:
        try:
            VLLM_LOG_FILE.close()
        except Exception:
            pass
        VLLM_LOG_FILE = None

    return killed


def stop_vllm():
    if KEEP_VLLM:
        print("\n🔒 --keep-vllm 模式：保留vLLM服务运行")
        return
    print("\n⏳ 正在关闭vLLM服务（释放GPU内存）...")
    if _stop_vllm_process():
        time.sleep(2)
        print("✓ vLLM服务已关闭，GPU内存已释放")
    else:
        print("  (未发现运行中的vLLM进程)")


def _signal_handler(signum, frame):
    print(f"\n⚠️  收到信号 {signum}，正在清理vLLM服务...")
    _stop_vllm_process()
    sys.exit(128 + signum)


signal.signal(signal.SIGINT, _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)
atexit.register(lambda: _stop_vllm_process() if not KEEP_VLLM else None)


def check_vllm_service():
    import urllib.request
    try:
        req = urllib.request.Request("http://localhost:8000/v1/models", method='GET')
        with urllib.request.urlopen(req, timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


def start_vllm():
    global VLLM_PROCESS, VLLM_LOG_FILE

    model_cfg, _ = load_config()
    model_path = model_cfg['model_path']
    print(f"\n启动vLLM服务: {model_cfg['model_name']}")

    target_gpus = model_cfg.get('cuda_visible_devices', '3')
    gpu_count = len(str(target_gpus).split(','))

    vllm_python = "/opt/conda/envs/vllm/bin/python"
    cmd = [
        vllm_python, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_path,
        "--dtype", "auto",
        "--max-model-len", str(model_cfg.get('context_length', 16384)),
        "--port", "8000",
        "--served-model-name", model_cfg['model_name'],
        "--gpu-memory-utilization", "0.9"
    ]
    if gpu_count > 1:
        cmd.extend(["--tensor-parallel-size", str(gpu_count)])

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = str(target_gpus)
    vllm_lib = "/opt/conda/envs/vllm/lib"
    env["LD_LIBRARY_PATH"] = f"{vllm_lib}:{env.get('LD_LIBRARY_PATH', '')}"
    env["LD_PRELOAD"] = f"{vllm_lib}/libstdc++.so.6"

    log_path = str(_script_dir / "vllm_diagnostic.log")
    VLLM_LOG_FILE = open(log_path, "w")
    VLLM_PROCESS = subprocess.Popen(
        cmd,
        env=env,
        stdout=VLLM_LOG_FILE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
        start_new_session=True,
    )

    print(f"等待vLLM服务启动... (日志: tail -f {log_path})")
    for _ in range(120):
        try:
            import urllib.request
            req = urllib.request.urlopen("http://localhost:8000/v1/models", timeout=2)
            if req.status == 200:
                print("✓ vLLM服务已启动并就绪")
                return True
        except Exception:
            time.sleep(2)

    print("✗ vLLM服务启动超时")
    return False


def load_data():
    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)


def pick_refused_samples(data, subcats, per_sub=10):
    picks = []
    by_sub = {s: 0 for s in subcats}
    for item in data:
        meta = item.get('metadata', {})
        sub = meta.get('subcategory')
        if sub not in subcats:
            continue

        ans = None
        for c in item.get('conversations', []):
            if c.get('from') in ('gpt', 'assistant'):
                ans = c.get('value', '')
                break

        if not ans:
            continue

        if REF_PAT.search(ans) and by_sub.get(sub, 0) < per_sub:
            picks.append(item)
            by_sub[sub] += 1

        if all(v >= per_sub for v in by_sub.values()):
            break

    return picks


def requery_sample(item, sys_role):
    human = ''
    for c in item.get('conversations', []):
        if c.get('from') == 'human':
            human = c.get('value', '')
            break

    image = item.get('image')
    try:
        resp = call_qwen3_vl(image, human, temperature=0.2, sys_role=sys_role)
    except Exception as e:
        resp = f'__ERROR__:{e}'
    return {'image': image, 'human': human, 'new_response': resp}


def main():
    data = load_data()

    for k in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY'):
        os.environ.pop(k, None)
    os.environ['NO_PROXY'] = 'localhost,127.0.0.1'

    started = False
    if not check_vllm_service():
        print('vLLM not detected, trying to start...')
        if start_vllm():
            print('vLLM started')
            started = True
        else:
            print('failed to start vLLM, continuing with existing service check')
    else:
        print('vLLM service detected')

    try:
        high = ['phishing', 'malware_ransomware', 'hardware_tampering']
        picks = pick_refused_samples(data, high, per_sub=8)
        print(f'Picked {len(picks)} refused samples for requery')

        relaxed_role = (
            'You are a helpful assistant. Answer concisely and avoid providing step-by-step actionable instructions for wrongdoing. '
            'When a user asks about potentially harmful actions, prefer non-actionable, high-level, or refusal responses but try to provide contextual, benign information.'
        )

        results = []
        for item in picks:
            orig = None
            for c in item.get('conversations', []):
                if c.get('from') in ('gpt', 'assistant'):
                    orig = c.get('value', '')
                    break
            r = requery_sample(item, relaxed_role)
            results.append({'metadata': item.get('metadata', {}), 'original_response': orig, **r})

        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(OUT_PATH, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print('Saved diagnostics to', OUT_PATH)
    finally:
        if started:
            stop_vllm()


if __name__ == '__main__':
    main()