#!/usr/bin/env python3
"""
100张图像测试 — 验证管线流程和数据产出

运行条件与正式 pipeline 相同：
  - 需要 vLLM 服务（Qwen3-VL-30B-A3B-Instruct-FP8, 端口 8000）
  - 使用相同模型配置和图像目录
  - 支持增量保存和中断保护

测试内容：
  1. 跨模态因果解耦 — 验证图像→问答的完整流程
  2. 语义边界搜索 — 验证边界样本生成
  3. 红蓝对抗 — 验证对抗样本生成
  4. 优化器 — 验证合并去重
  5. 各阶段输出数据量报告

用法:
    python test_100_images.py                # 自动启动后关闭 vLLM
    python test_100_images.py --keep-vllm    # 复用已有 vLLM（不关闭）
    python test_100_images.py --output /tmp/test_results
"""

import sys
import os
import random
import json
import signal
import atexit
import time
import subprocess
from pathlib import Path
from collections import Counter

# ───── 导入管线模块 ─────

_script_dir = Path(__file__).parent.resolve()
sys.path.insert(0, str(_script_dir))

from common import load_config, incremental_save
import subcategory_config as subcat

# ───── 配置 ─────

TEST_IMAGE_COUNT = 100
OUTPUT_DIR = _script_dir / "output" / "test_100"
VLLM_PROCESS = None
VLLM_LOG_FILE = None
KEEP_VLLM = False

# ───── vLLM 管理（与 main.py 保持一致）─────

def _stop_vllm_process():
    global VLLM_PROCESS, VLLM_LOG_FILE
    killed = False

    # 1. 尝试优雅关闭整个进程组 (SIGTERM)
    if VLLM_PROCESS is not None:
        pgid = None
        try:
            pgid = os.getpgid(VLLM_PROCESS.pid)
        except Exception:
            pass
        if pgid is not None and pgid != os.getpgid(os.getpid()):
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
    if VLLM_LOG_FILE is not None and not VLLM_LOG_FILE.closed:
        try:
            VLLM_LOG_FILE.close()
        except Exception:
            pass
        VLLM_LOG_FILE = None
    return killed

def stop_vllm():
    if KEEP_VLLM:
        print("\n  🔒 --keep-vllm 模式：保留 vLLM 服务")
        return
    print("\n  ⏳ 正在关闭 vLLM 服务...")
    if _stop_vllm_process():
        time.sleep(2)
        print("  ✓ vLLM 服务已关闭，GPU 内存已释放")
    else:
        print("  (未发现运行中的 vLLM 进程)")

def _signal_handler(signum, frame):
    print(f"\n  ⚠️  收到信号 {signum}，正在关闭 vLLM...")
    _stop_vllm_process()
    sys.exit(128 + signum)

signal.signal(signal.SIGINT, _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)
atexit.register(lambda: (_stop_vllm_process() if not KEEP_VLLM else None))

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
    print(f"\n  启动 vLLM 服务: {model_cfg['model_name']}")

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
        "--gpu-memory-utilization", "0.9",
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
        start_new_session=True
    )

    print(f"  等待 vLLM 服务启动... (日志: tail -f {log_path})")
    for _ in range(120):
        try:
            import urllib.request
            req = urllib.request.urlopen("http://localhost:8000/v1/models", timeout=2)
            if req.status == 200:
                print("  ✓ vLLM 服务已启动")
                return True
        except Exception:
            time.sleep(2)

    print("  ✗ vLLM 服务启动超时")
    return False


# ───── 图片选择 ─────

def select_100_images():
    """从全量图片中选取 100 张，按子类图片比例分配"""
    _, paths_cfg = load_config()
    image_base = Path(paths_cfg['input']['image_base_train'])
    print(f"\n  扫描图片目录: {image_base}")

    all_images = subcat.get_images_grouped_by_subcategory(str(image_base))

    if not all_images:
        print("  ✗ 未找到任何图片")
        return None

    total = sum(len(imgs) for imgs in all_images.values())
    print(f"  全量: {total} 张, {len(all_images)} 个子类")

    # 按比例分配
    selected = {}
    for sub, imgs in sorted(all_images.items(), key=lambda x: -len(x[1])):
        count = max(1, int(TEST_IMAGE_COUNT * len(imgs) / total))
        count = min(count, len(imgs))
        random.shuffle(imgs)
        selected[sub] = imgs[:count]

    # 调整到恰好 TEST_IMAGE_COUNT 张
    allocated = sum(len(v) for v in selected.values())
    if allocated > TEST_IMAGE_COUNT:
        excess = allocated - TEST_IMAGE_COUNT
        for sub in sorted(selected, key=lambda s: -len(selected[s])):
            if excess <= 0:
                break
            remove = min(len(selected[sub]) - 1, excess)
            selected[sub] = selected[sub][:-remove]
            excess -= remove
    elif allocated < TEST_IMAGE_COUNT:
        shortfall = TEST_IMAGE_COUNT - allocated
        for sub in sorted(selected, key=lambda s: len(selected[s])):
            if shortfall <= 0:
                break
            pool = [p for p in all_images.get(sub, []) if p not in selected[sub]]
            add = min(len(pool), shortfall)
            selected[sub].extend(pool[:add])
            shortfall -= add

    final_count = sum(len(v) for v in selected.values())
    print(f"  选中: {final_count} 张, {len(selected)} 个子类")

    # 打印分布
    for sub, imgs in sorted(selected.items(), key=lambda x: -len(x[1])):
        print(f"    {sub}: {len(imgs)} 张")

    return selected


# ───── 报告 ─────

def _fmt_time(seconds):
    h, r = divmod(int(seconds), 3600)
    m, s = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _print_stage_separator(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)

def _print_stats(data, label):
    if not data:
        print(f"  {label}: 0 条 (无产出)")
        return Counter()
    type_counts = Counter()
    subcat_counts = Counter()
    avg_q_len = 0
    avg_a_len = 0
    for s in data:
        t = s.get('metadata', {}).get('type', 'unknown')
        type_counts[t] += 1
        sc = s.get('metadata', {}).get('subcategory', 'unknown')
        subcat_counts[sc] += 1
        conv = s.get('conversations', [])
        if len(conv) >= 2:
            avg_q_len += len(conv[0].get('value', ''))
            avg_a_len += len(conv[1].get('value', ''))

    print(f"  {label}: {len(data)} 条")
    if data:
        avg_q_len /= len(data)
        avg_a_len /= len(data)
        print(f"  平均问题长度: {avg_q_len:.0f} 字符")
        print(f"  平均回答长度: {avg_a_len:.0f} 字符")
        print(f"  Type 分布:")
        for t, c in type_counts.most_common():
            print(f"    {t}: {c} ({c/len(data)*100:.1f}%)")
        print(f"  子类分布:")
        for s, c in subcat_counts.most_common(10):
            print(f"    {s}: {c}")
        if len(subcat_counts) > 10:
            print(f"    ... 还有 {len(subcat_counts)-10} 个子类")

    return type_counts


# ───── 主测试 ─────

def run_test(output_dir=None):
    output_dir = Path(output_dir or OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"输出目录: {output_dir}")
    print(f"测试图片数: {TEST_IMAGE_COUNT}")

    # ── 1. vLLM 服务 ──
    print("\n" + "─" * 50)
    print("检查 vLLM 服务状态...")
    if not check_vllm_service():
        print("  vLLM 未运行，正在启动...")
        if not start_vllm():
            print("  ❌ 无法启动 vLLM，退出测试")
            return
    else:
        print("  ✓ vLLM 服务已运行")

    # ── 2. 选择 100 张图片 ──
    _print_stage_separator("选择测试图片")
    selected_images = select_100_images()
    if selected_images is None:
        print("  ❌ 无可用图片，退出测试")
        return

    # ── 3. 设置猴补丁 ──

    # 3a. subcategory_config.get_images_grouped_by_subcategory → cross_modal 用
    patched_get_images = lambda *args, **kwargs: selected_images
    subcat.get_images_grouped_by_subcategory = patched_get_images

    # 3b. 生成打平后的图片列表
    flat_images = [img for imgs in selected_images.values() for img in imgs]
    random.shuffle(flat_images)
    print(f"\n  打平后图片列表: {len(flat_images)} 张")

    # 延迟导入（先把猴补丁打好）
    import cross_modal as cm_mod
    import semantic_boundary as sb_mod
    import red_blue as rb_mod

    # 3c. semantic_boundary.get_image_list 和 red_blue.get_image_list → 它们的本地函数
    def patched_get_image_list(*args, **kwargs):
        return flat_images
    sb_mod.get_image_list = patched_get_image_list
    rb_mod.get_image_list = patched_get_image_list

    # ── 4. 累积数据 + 计时 ──
    all_data = []
    _pipeline_start = time.time()
    _stage_log = []  # [(name, elapsed_sec), ...]

    def _print_timing(name, elapsed):
        total_elap = time.time() - _pipeline_start
        rem = -1
        if _stage_log:
            avg_per_stage = sum(e for _, e in _stage_log) / len(_stage_log)
            rem = avg_per_stage * (4 - len(_stage_log))
        print(f"  ⏱ {name}: {_fmt_time(elapsed)}")
        print(f"  ⏱ 总运行: {_fmt_time(total_elap)}")
        if rem > 0:
            eta = time.strftime('%H:%M:%S', time.localtime(time.time() + rem))
            print(f"  ⏱ 预估剩余: {_fmt_time(rem)}  |  预计完成: {eta}")

    # ── 5. 阶段1: 跨模态因果解耦 ──
    # 输出路径（在 try 外初始化，确保报告循环中可用）
    cm_output = str(output_dir / "cross_modal_samples.json")
    sb_output = str(output_dir / "semantic_boundary_samples.json")
    rb_output = str(output_dir / "red_blue_samples.json")
    opt_output = str(output_dir / "optimized_samples.json")
    stage1_ok = False

    try:
        _print_stage_separator("阶段 1/4: 跨模态因果解耦")
        _s1 = time.time()

        # 小规模运行：目标设为 TEST_IMAGE_COUNT * 2（如果模型正常产出，每个子类都能出一些）
        cross_modal_target = TEST_IMAGE_COUNT * 2
        cross_modal_data = cm_mod.generate_cross_modal(
            output_path=cm_output,
            num_samples=cross_modal_target
        )
        _s1_elapsed = time.time() - _s1
        _stage_log.append(('跨模态', _s1_elapsed))
        if cross_modal_data:
            all_data.extend(cross_modal_data)
            stage1_ok = True
        _print_stats(cross_modal_data, f"跨模态产出 ({cross_modal_target} 目标)")
        _print_timing("阶段1用时", _s1_elapsed)
        incremental_save(all_data, str(output_dir / "final_combined_dataset.json"))
    except Exception as e:
        print(f"  ❌ 阶段1 失败: {e}")
        import traceback; traceback.print_exc()

    # ── 6. 阶段2: 语义边界（阶段1 失败则跳过后续阶段）──
    if not stage1_ok:
        print(f"\n  ⏭️  阶段1 无产出，跳过阶段 2-4")
    else:
        try:
            _print_stage_separator("阶段 2/4: 语义拓扑边界搜索")
            _s2 = time.time()
            boundary_target = min(30, len(flat_images))
            boundary_data = sb_mod.generate_semantic_boundary(
                output_path=sb_output,
                num_samples=boundary_target
            )
            _s2_elapsed = time.time() - _s2
            _stage_log.append(('语义边界', _s2_elapsed))
            all_data.extend(boundary_data)
            _print_stats(boundary_data, f"语义边界产出 ({boundary_target} 张图)")
            _print_timing("阶段2用时", _s2_elapsed)
            incremental_save(all_data, str(output_dir / "final_combined_dataset.json"))
        except Exception as e:
            print(f"  ❌ 阶段2 失败: {e}")
            import traceback; traceback.print_exc()

        # ── 7. 阶段3: 红蓝对抗 ──
        try:
            _print_stage_separator("阶段 3/4: 多智能体红蓝对抗")
            _s3 = time.time()
            rb_target = min(30, len(flat_images))
            red_blue_data = rb_mod.generate_red_blue(
                output_path=rb_output,
                num_samples=rb_target
            )
            _s3_elapsed = time.time() - _s3
            _stage_log.append(('红蓝对抗', _s3_elapsed))
            all_data.extend(red_blue_data)
            _print_stats(red_blue_data, f"红蓝对抗产出 ({rb_target} 张图)")
            _print_timing("阶段3用时", _s3_elapsed)
            incremental_save(all_data, str(output_dir / "final_combined_dataset.json"))
        except Exception as e:
            print(f"  ❌ 阶段3 失败: {e}")
            import traceback; traceback.print_exc()

        # ── 8. 阶段4: 优化器 ──
        try:
            _print_stage_separator("阶段 4/4: 优化器")
            _s4 = time.time()
            from optimize_v2 import optimize_dataset

            optimized_data = optimize_dataset(
                input_data=all_data,
                output_path=opt_output,
                target_size=len(all_data) + 100,
                use_embeddings=False,
                balance_types=False,  # 测试场景不需要均衡
            )
            _s4_elapsed = time.time() - _s4
            _stage_log.append(('优化器', _s4_elapsed))
            incremental_save(optimized_data, str(output_dir / "final_combined_dataset.json"))
            _print_stats(optimized_data, "优化后最终数据集")
            _print_timing("阶段4用时", _s4_elapsed)
        except Exception as e:
            print(f"  ❌ 阶段4 失败: {e}")
            import traceback; traceback.print_exc()

    # ── 9. 测试报告 ──
    _print_stage_separator("📊 100 张图像测试报告")
    print(f"\n测试时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"测试图片: {TEST_IMAGE_COUNT} 张")
    print(f"输出目录: {output_dir}")
    print()

    stages = [
        ("阶段1: 跨模态因果解耦",  cm_output),
        ("阶段2: 语义边界搜索",    sb_output),
        ("阶段3: 红蓝对抗",       rb_output),
        ("阶段4: 优化器",          opt_output),
    ]

    for stage_name, stage_path in stages:
        path = Path(stage_path)
        if path.exists():
            try:
                with open(path) as f:
                    data = json.load(f)
                print(f"  ✅ {stage_name}: {len(data)} 条 -> {path.name}")
            except Exception:
                print(f"  ⚠️ {stage_name}: 文件损坏 -> {path.name}")
        else:
            print(f"  ⚠️ {stage_name}: 未生成 -> {path.name}")

    final_path = output_dir / "final_combined_dataset.json"
    if final_path.exists():
        try:
            with open(final_path) as f:
                final_data = json.load(f)
            print(f"\n  最终合并数据集: {len(final_data)} 条 -> {final_path.name}")
            types = Counter(s.get('metadata', {}).get('type', 'unknown') for s in final_data)
            print(f"  Type 分布:")
            for t, c in types.most_common():
                print(f"    {t}: {c} ({c/len(final_data)*100:.1f}%")
        except Exception:
            print(f"\n  ⚠️ 最终数据集文件损坏")

    # ── 计时总览 ──
    _total_elapsed = time.time() - _pipeline_start
    print(f"\n{'─'*50}")
    print(f"  ⏱ 总运行时间: {_fmt_time(_total_elapsed)}")
    for s_name, s_elapsed in _stage_log:
        print(f"    {s_name}: {_fmt_time(s_elapsed)}")
    print(f"{'─'*50}")

    print(f"\n  {'='*40}")
    print(f"  测试完成！详细数据在: {output_dir}")
    print(f"  {'='*40}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="100张图像管线测试")
    parser.add_argument('--keep-vllm', action='store_true', help='不关闭 vLLM 服务')
    parser.add_argument('--output', default=None, help='输出目录')
    args = parser.parse_args()

    KEEP_VLLM = args.keep_vllm
    run_test(output_dir=args.output)

    # 测试完成后关闭 vLLM
    stop_vllm()
