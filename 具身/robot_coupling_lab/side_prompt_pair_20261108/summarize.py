"""Summarize only this isolated pilot; never import or modify the main campaign."""
from pathlib import Path
import json
import numpy as np

here = Path(__file__).resolve().parent
root = here / 'downloaded/side_prompt_pair_20261108'
rows = []
for folder in sorted(root.glob('worker*/init*')):
    left, right = [json.loads((folder / f'{s}_result.json').read_text()) for s in ['left', 'right']]
    b, f = [json.loads((folder / f'diagnostic_{p}.json').read_text()) for p in ['bfloat16', 'float32']]
    with np.load(folder / 'left_trajectory.npz') as l, np.load(folder / 'right_trajectory.npz') as r:
        assert len(l['action']) == len(r['action']) == 220
        assert all(np.isfinite(z[k]).all() for z in [l, r] for k in z.files)
        different = np.any(l['action'] != r['action'], axis=1)
        ever = {s: any(np.all(z['proxy'][i:i+10]) for i in range(211)) for s, z in [('left', l), ('right', r)]}
        first = int(np.flatnonzero(different)[0])
    with np.load(folder / 'diagnostic_bfloat16.npz') as a, np.load(folder / 'diagnostic_float32.npz') as c:
        assert np.array_equal(a['image'], c['image'])
        assert np.array_equal(a['tokens'], c['tokens'])
    row = {'initial_state': left['initial_state'], 'left': left, 'right': right,
           'BF16_diagnostic': b, 'FP32_diagnostic': f, 'first_different_command_step_zero_based': first,
           'different_command_steps': int(different.sum()), 'ever_ten_step_proxy': ever}
    rows.append(row)
record = {'scope': 'Six physical simulation rollouts; same model; only left/right differs in prompt',
          'physical_rollout_precision': 'bfloat16', 'FP32_scope': 'fixed-prefix diagnostics only, not physical rollout',
          'control_steps_per_rollout': 220, 'results': rows,
          'limits': ['Exploratory geometric proxy, not LIBERO official success',
                     'Only three previously used initial states, no statistical or generalization claim',
                     'Placement feasibility not independently checked with an oracle',
                     'No experience compression, training, route intervention, or failure-cause attribution']}
(here / 'SUMMARY.json').write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
lines = ['# 只改变 left/right 的配对测试', '',
         '日期：2026-11-08。华为云现有两张 A100；六条真实运行的 MuJoCo 仿真轨迹。没有实机实验，没有付费模型 API。', '',
         '两条完整指令仅 left/right 一词不同：', '',
         '```text', rows[0]['left']['prompt'], rows[0]['right']['prompt'], '```', '',
         '## 实验设计', '',
         '- 固定 OpenVLA 基础模型，无 LoRA 或参数更新；LIBERO 任务 0 的初态 0、1、2，各运行左右两条指令。',
         '- 每一对恢复同一模拟器检查点，并断言初始处理图像和 qpos 完全相同；每条固定执行 220 步，不因原任务完成而提前结束。',
         '- 左右指相机视角，使用相机水平轴在桌面上的投影评价位置。BF16 用于实际执行；同一初始图像、同一动作前缀另外进行 FP32 诊断。',
         '- 重复相同 prompt 的 logit 差应为零。记录左右条件分布 KL，并在物体 x 位置 ±2 毫米处计算固定候选对数比的中心差分。',
         '- 预先写定的终点代理判据：目标侧横向距离至少 6 厘米、距盘中心水平距离 10–24 厘米、已抬升至少 3 厘米、已移动至少 4 厘米、最终高度回到初始高度 ±4 厘米、末端与物体至少相距 8 厘米，并连续满足 10 步。',
         '- 该判据是探索性的几何代理，未经过新 BDDL 或 oracle 可行性验证，不称为官方任务成功。', '',
         '## 模型输出差异', '',
         '| 初态 | BF16 第一 token KL | FP32 第一 token KL | BF16 交互量 /m | FP32 交互量 /m |',
         '|---|---:|---:|---:|---:|']
for row in rows:
    b, f = row['BF16_diagnostic'], row['FP32_diagnostic']
    lines.append(f"| {row['initial_state']} | {b['left_to_right_conditional_KL_per_token'][0]:.5f} | {f['left_to_right_conditional_KL_per_token'][0]:.5f} | {b['task_physics_interaction_per_m']:.2f} | {f['task_physics_interaction_per_m']:.2f} |")
lines += ['', 'KL 比较使用相同动作前缀，表中只列第一动作 token 的分布，不是完整动作联合 KL。BF16 和 FP32 的同指令重复分数差在三个初态均为 0。',
          'FP32 下三个初态仍有 prompt 效应；但初态 2 的物理交互量变号，中心差分的方向和数值仍需稳定性检查。', '',
          '## 实际物理执行', '',
          '相对盘中心的相机水平位置，单位厘米；负值为左，正值为右。', '',
          '| 初态 | left 指令终点 | right 指令终点 | 最大抬升 left / right | 终点代理 left / right |',
          '|---|---:|---:|---:|---|']
for row in rows:
    l, r = row['left'], row['right']
    lines.append(f"| {row['initial_state']} | {100*l['final_camera_right_offset_m']:.2f} | {100*r['final_camera_right_offset_m']:.2f} | {100*l['peak_lift_m']:.2f} / {100*r['peak_lift_m']:.2f} | {l['stable_endpoint_proxy']} / {r['stable_endpoint_proxy']} |")
lines += ['', '三组均从第 0 步开始出现不同命令，220 步中命令不同的步数分别为 ' + ', '.join(str(r['different_command_steps']) for r in rows) + '。六条轨迹均未达到终点代理判据；历史中是否曾连续十步达到同一代理判据见 SUMMARY.json。',
          '初态 0 两条指令均曾触发原 LIBERO 的“放到盘子上”目标，说明旧成功标签不能评价新左右任务。初态 1、2 的抬升均不足 3 厘米，不能仅凭左右终点归因于放置理解错误。', '',
          '## 能支持的结论', '',
          '1. 可以研究仿真机器人层，并非只能停留在 LLM 层：动作已经实际进入控制器和物理环境。',
          '2. 只改变一个有语义意义的词，足以改变动作概率和闭环轨迹；FP32 诊断支持整体 prompt 效应不是纯 BF16 取整现象。',
          '3. 输出变化并不等于成功遵从：本次没有观察到可靠左右放置，且缺少可行性 oracle，不能将失败定位为语言、抓取、控制中的某一环。',
          '4. 物理交互量对精度敏感，尚不能当成稳定语义耦合指标。这次未测试经验压缩，也未证明新方法有效。', '',
          '所有视频、逐步动作和物体位置在 downloaded/side_prompt_pair_20261108/worker*/init*/ 下；SUMMARY.json 汇总原始数值。']
(here / 'RESULTS_zh.md').write_text('\n'.join(lines) + '\n')
print(json.dumps({'episodes': 6, 'steps': 1320, 'ever_proxy': [r['ever_ten_step_proxy'] for r in rows], 'report': str(here / 'RESULTS_zh.md')}, ensure_ascii=False))
