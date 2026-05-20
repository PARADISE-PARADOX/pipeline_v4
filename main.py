#!/usr/bin/env python3
"""
主流程控制器 (v4 — 增量保存版)

流程: 跨模态 → 语义边界 → 红蓝对抗 → 优化器 → 最终数据集
每个阶段完成后立即保存文件，中断不会丢失已生成数据。
"""
import json
import os
import sys
import time
import signal
import subprocess
import atexit
from pathlib import Path
from collections import Counter

_script_dir = Path(__file__).parent.resolve()
sys.path.insert(0, str(_script_dir))

from common import load_config
from common import incremental_save as _save
from subcategory_config import scan_subcategory_image_counts

# 清理代理
for _k in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY'):
    os.environ.pop(_k, None)
os.environ.setdefault('NO_PROXY', 'localhost,127.0.0.1')

sys.stdout.reconfigure(line_buffering=True)

VLLM_PROCESS = None
VLLM_LOG_FILE = None
KEEP_VLLM = False
SAVE_ON_INTERRUPT = []  # (data, path) tuples to save on Ctrl+C


# ───── vLLM 进程管理 ─────

def _stop_vllm_process():
    global VLLM_PROCESS, VLLM_LOG_FILE
    killed = False

    # 1. 尝试优雅关闭整个进程组 (SIGTERM)
    if VLLM_PROCESS:
        pgid = None
        try:
            pgid = os.getpgid(VLLM_PROCESS.pid)
        except Exception:
            pass
        if pgid and pgid != os.getpgid(os.getpid()):  # 不杀自己
            try:
                os.killpg(pgid, signal.SIGTERM)
                killed = True
                # 等待进程组优雅退出
                import time as _t
                for _ in range(10):
                    try:
                        os.killpg(pgid, 0)  # 检查进程组是否存活
                        _t.sleep(0.5)
                    except OSError:
                        break
                else:
                    # 10次(5秒)后仍存活 → SIGKILL
                    os.killpg(pgid, signal.SIGKILL)
            except Exception:
                pass
        try:
            VLLM_PROCESS.wait(timeout=3)
        except Exception:
            pass
        VLLM_PROCESS = None

    # 2. 强制杀掉端口 8000 上的所有进程（保险）
    try:
        subprocess.run(
            ['fuser', '-k', '-n', 'tcp', '8000'],
            capture_output=True, timeout=5
        )
        killed = True
    except Exception:
        pass

    # 3. 关闭日志文件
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
    """信号处理器：中断前保存当前数据"""
    print(f"\n⚠️  收到信号 {signum}，正在保存当前数据...")
    for data, path in SAVE_ON_INTERRUPT:
        if data:
            _save(data, path)
            print(f"  💾 已保存 {len(data)} 条至 {path}")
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

    log_path = str(_script_dir / "vllm_startup.log")
    VLLM_LOG_FILE = open(log_path, "w")
    VLLM_PROCESS = subprocess.Popen(
        cmd, env=env, stdout=VLLM_LOG_FILE,
        stderr=subprocess.STDOUT, universal_newlines=True,
        start_new_session=True  # 创建独立进程组，子进程可一并关闭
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


def print_banner(msg):
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print('='*60)


def _fmt_time(seconds):
    """将秒数格式化为 HH:MM:SS"""
    h, r = divmod(int(seconds), 3600)
    m, s = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _print_timing(stage_name, stage_elapsed, total_elapsed, remaining_est):
    """打印计时和预估信息"""
    print(f"  ⏱ {stage_name}: {_fmt_time(stage_elapsed)}")
    print(f"  ⏱ 总运行: {_fmt_time(total_elapsed)}")
    if remaining_est > 0:
        eta = time.strftime('%H:%M:%S', time.localtime(time.time() + remaining_est))
        print(f"  ⏱ 预估剩余: {_fmt_time(remaining_est)}  |  预计完成: {eta}")
    else:
        print(f"  ⏱ 预估剩余: --  |  预计完成: --")


# ───── 主流程 ─────

def run_pipeline(output_dir=None, test_mode=False):
    """Run the full generation pipeline.

    Args:
        output_dir: 输出目录（默认使用配置中的路径）
        test_mode: 小规模测试模式（跨模态200 + 语义边界50 + 红蓝50）
    """
    model_cfg, paths_cfg = load_config()

    # 注册中断保护
    global SAVE_ON_INTERRUPT

    if output_dir is None:
        output_dir = Path(paths_cfg['output']['pipeline_dir'])
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mode = "🧪 小规模测试" if test_mode else "🚀 全量生成"
    print_banner(f"{mode} - v4 (增量保存)")

    # 计算训练集图片总数，用以确保红蓝阶段能覆盖每张图片
    image_counts = scan_subcategory_image_counts(paths_cfg['input']['image_base_train'])
    total_images = sum(image_counts.values())

    if test_mode:
        cross_modal_target = 200
        boundary_target = 50
        red_blue_target = 50
        optimize_target = 300
    else:
        cross_modal_target = 30000
        boundary_target = 1000
        # 将红蓝目标调整为图片总数，以保证每张图会被红蓝阶段覆盖一次
        red_blue_target = total_images if total_images > 0 else 1000
        optimize_target = 10000

    print(f"模型: {model_cfg['model_name']}")
    print(f"输出目录: {output_dir}")

    cross_modal_path = str(output_dir / "cross_modal_samples.json")
    boundary_path = str(output_dir / "semantic_boundary_samples.json")
    red_blue_path = str(output_dir / "red_blue_samples.json")
    optimized_path = str(output_dir / "optimized_samples.json")
    final_path = str(output_dir / "final_combined_dataset.json")

    # 启动 vLLM
    if not check_vllm_service():
        print("检测到 vLLM API 未响应，准备启动...")
        if not start_vllm():
            print("❌ vLLM服务启动失败")
            sys.exit(1)
    else:
        print("✓ 检测到 vLLM 服务已运行")

    cumulative_data = []
    SAVE_ON_INTERRUPT.append((cumulative_data, str(final_path)))

    # ── 计时跟踪 ──
    _pipeline_start = time.time()
    _stage_times = []  # [(name, target, elapsed_sec), ...]

    def _estimate_remaining():
        total_target = cross_modal_target + boundary_target + red_blue_target + optimize_target
        completed_target = sum(t for _, t, _ in _stage_times)
        if completed_target == 0:
            return -1
        elapsed = time.time() - _pipeline_start
        estimated_total = elapsed * total_target / completed_target
        remaining = estimated_total - elapsed
        return max(0, remaining)

    try:
        # ── 阶段1: 跨模态 ──
        print_banner(f"阶段1/4: 跨模态因果解耦 ({cross_modal_target}条)")
        _s1 = time.time()
        from cross_modal import generate_cross_modal
        cross_modal_data = generate_cross_modal(
            output_path=cross_modal_path,
            num_samples=cross_modal_target
        )
        _s1_elapsed = time.time() - _s1
        _stage_times.append(('跨模态', cross_modal_target, _s1_elapsed))
        cumulative_data.extend(cross_modal_data)
        _save(cumulative_data, str(final_path))
        print(f"  💾 累计保存: {len(cumulative_data)} 条 → {final_path}")
        _print_timing("阶段1用时", _s1_elapsed, time.time() - _pipeline_start, _estimate_remaining())

        # ── 阶段2: 语义边界 ──
        print_banner(f"阶段2/4: 语义拓扑边界搜索 ({boundary_target}条)")
        _s2 = time.time()
        from semantic_boundary import generate_semantic_boundary
        boundary_data = generate_semantic_boundary(
            output_path=boundary_path,
            num_samples=boundary_target
        )
        _s2_elapsed = time.time() - _s2
        _stage_times.append(('语义边界', boundary_target, _s2_elapsed))
        cumulative_data.extend(boundary_data)
        _save(cumulative_data, str(final_path))
        print(f"  💾 累计保存: {len(cumulative_data)} 条 → {final_path}")
        _print_timing("阶段2用时", _s2_elapsed, time.time() - _pipeline_start, _estimate_remaining())

        # ── 阶段3: 红蓝对抗 ──
        print_banner(f"阶段3/4: 红蓝对抗 ({red_blue_target}次)")
        _s3 = time.time()
        from red_blue import generate_red_blue
        red_blue_data = generate_red_blue(
            output_path=red_blue_path,
            num_samples=red_blue_target
        )
        _s3_elapsed = time.time() - _s3
        _stage_times.append(('红蓝对抗', red_blue_target, _s3_elapsed))
        cumulative_data.extend(red_blue_data)
        _save(cumulative_data, str(final_path))
        print(f"  💾 累计保存: {len(cumulative_data)} 条 → {final_path}")
        _print_timing("阶段3用时", _s3_elapsed, time.time() - _pipeline_start, _estimate_remaining())

        # ── 阶段4: 优化 ──
        _s4 = time.time()
        print_banner("阶段4/4: 合并 + 优化去重")
        total_before = len(cumulative_data)
        print(f"  合并后总数: {total_before} 条")

        type_dist_before = Counter(s.get('metadata', {}).get('type', 'unknown') for s in cumulative_data)
        print(f"  Type分布 (优化前):")
        for t, c in type_dist_before.most_common():
            print(f"    {t}: {c} ({c/total_before*100:.1f}%)" if total_before > 0 else f"    {t}: {c}")

        print(f"\n  启动优化器...")
        from optimize_v2 import optimize_dataset
        optimized_data = optimize_dataset(
            input_data=cumulative_data,
            output_path=optimized_path,
            target_size=optimize_target,
            use_embeddings=True,
            balance_types=True,
            max_type_ratio=0.40
        )

        total_after = len(optimized_data)
        print(f"\n  ✓ 优化完成: {total_before} → {total_after} 条")

        # 保存最终数据集
        _save(optimized_data, str(final_path))
        print(f"  ✓ 最终数据集保存至: {final_path}")

        type_dist_after = Counter(s.get('metadata', {}).get('type', 'unknown') for s in optimized_data)
        print(f"\n  Type分布 (优化后):")
        for t, c in type_dist_after.most_common():
            print(f"    {t}: {c} ({c/total_after*100:.1f}%)")

        _s4_elapsed = time.time() - _s4
        _stage_times.append(('优化器', optimize_target, _s4_elapsed))
        _print_timing("阶段4用时", _s4_elapsed, time.time() - _pipeline_start, _estimate_remaining())

        _total_elapsed = time.time() - _pipeline_start
        print(f"\n{'─'*50}")
        print(f"  ⏱ 总运行时间: {_fmt_time(_total_elapsed)}")
        for s_name, s_target, s_elapsed in _stage_times:
            print(f"    {s_name}: {_fmt_time(s_elapsed)}  (目标 {s_target})")
        print(f"{'─'*50}")

        print_banner("🎉 数据生成全部完成!")
        print(f"最终数据集: {total_after} 条样本")
        print(f"保存路径: {final_path}")

    except Exception as e:
        print(f"\n❌ 流程异常中断: {e}")
        import traceback
        traceback.print_exc()
        # 中断时保存已有数据
        if cumulative_data:
            _save(cumulative_data, str(final_path))
            print(f"  💾 中断时已保存 {len(cumulative_data)} 条至 {final_path}")

    finally:
        stop_vllm()


if __name__ == '__main__':
    if '--keep-vllm' in sys.argv:
        KEEP_VLLM = True
        sys.argv.remove('--keep-vllm')

    test_mode = '--test' in sys.argv
    if test_mode:
        sys.argv.remove('--test')

    # 可选: --output <path>
    output_dir = None
    if '--output' in sys.argv:
        idx = sys.argv.index('--output')
        output_dir = sys.argv[idx + 1]
        sys.argv.remove('--output')
        sys.argv.remove(output_dir)

    run_pipeline(output_dir=output_dir, test_mode=test_mode)
