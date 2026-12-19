"""Build the local evidence index, with no network or simulation. Python 3.9+."""
import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
GROUPS = ['对象与时序', '提示改变与选择', '假编辑、精度与词频', '分叉救伤与动作代理', '延迟目标与预算', '仅供附录的机制']
ITEMS = []
def item(group, title, sample, finding, limit, use, *files):
    ITEMS.append((group, title, sample, finding, limit, use, files))

body = '../具身/'
lab = body + 'robot_coupling_lab/'
side = lab + 'side_prompt_pair_20261108/'
runs = lab + 'cloud_results/snapshot_20261108_complete/runs/'
audit = 'outputs/MOSAIC_Audit/'
kv = 'outputs/KV_Mechanism_20261216/'
rec = 'outputs/Recovery_Decisions/'
late = 'outputs/Delayed_Instruction/'
acl = 'outputs/ACL_KV_20261215/formal/'
native = 'outputs/Agent_Diagnosis_v6/source/native/'
def files(folder, names):
    return [folder+n for n in names.split()]

item(1,'事件归属与误报','3 种子，每种同分布及噪声变化测试各 2,000 条','同为 192 B，绑定与无绑定的 AUPRC 为 0.857 和 0.737。噪声改变后绑定模型误报率达 27.4%。','目标从首步给出，读出另有当前信号。','绑定消融和分布变化对照。',
     *files(body+'toy_experiment/', 'results/summary.csv results/paired_bootstrap.csv experiment.py'))
item(1,'严格配对的顺序与绑定','3 种子，每种顺序与绑定各 800 对','丢失指定关系后准确率均 50%。路径滤波器依次为 92.8%、92.5%，GRU 为 73.3%、71.6%。','人为配平，滤波器预知拓扑。目标是编号。','验证只改关系时观测相同、动作价值不同。',
     *files(body+'dynamic_failure_experiment/', 'results/summary.csv results/information_loss_bounds.csv results/paired_bootstrap.csv results/learning_curve_all_seeds.csv experiment.py'))
item(2,'只换左右一词','3 对初态，每条执行 220 步','命令不同 219、220、220 步，六条均未连续十步满足侧放代理。初态 2 的固定候选交互量从 BF16 的 +31.25 变为 FP32 的 −4.12 每米。','第零步给目标。侧放代理未经专家验证。','按新目标验收成功谓词。分开记录动作和完成率。',
     *files(side,'SUMMARY.json test_pair.py'),audit+'folder_check.json')
item(2,'固定前缀换指令并移动碗','同一第 40 步状态，5 档位移','首词元固定候选 236、239 的中心差分仅在 0.25 mm 时跨指令反号，0.5、1、2、5 mm 均未反号。','替代指令改动多处，只有单例。新指令的正负端 logits 未完整归档。','在多个扰动尺度复核方向。',
     runs+'path_patch_fp32_v3/results.jsonl',lab+'diagnose.py')
item(2,'单来源跨任务迁移','24 项任务，96 次配对初态核验','单提示基线 3/24，单提示 RL 为 4/24，SFT 为 2/24。预设的物理分支 0/6 完成。','每任务仅一个初态，训练模型变动。','复用配对检查，未执行项单列。',lab+'transfer24_20261109/SUMMARY.json')
item(2,'同图换抓取目标','64 个初态，两指令，两组噪声方向','全层各自前缀下 9/64 反转，4 个偏向指定物。分方向都重现且方向一致仅 1 个，方向与预期相反。','视觉图块有全图上下文。加噪不等于删除。','先区分提示敏感性和位置偏好的反转。',
     audit+'target.csv',kv+'results/pairs.csv',kv+'results/pairs.json')
item(2,'同预算交换与条件排序','与 E06 共用 64 对场景，128 帧，1,536 个四格','至少一轴反转 200 格，分半复现 107 格。预测和实测同向反转仅 26/215 条实测反转轴。','此处改 K/V 位宽，固定指令。轴和格的分母不同。','分别报告反转频率、预测命中和留出选择代价。',
     *files(audit,'squares.csv audit.json'),kv+'interaction/summary.json')
item(2,'同指令跨初态打乱','与 E06 共用 64 对场景，128 帧','相对组内置换，当前状态分数的整包 KL 低 40.25%，56/64 对改善。','末层离线排序。简单优先分配 K 仍是强对照。','只换分数，保持观测、处理对象与字节数不动。',
     *files(kv+'results/','quant.csv quant.json'))
item(3,'等词频交换与地标改写','两组各 32 个来源，31 个其他目标，2 种子','两词均重合相对均不重合的强度比由 2.14、2.03 降至 1.04、1.19。扣背景后同类地标更敏感，真答案得分上升仅 53.35%、47.77%。','虚构登记表上的受限 LoRA 训练，交换也改变了邮局对照。','平衡指令与动作频率，核对改写和有符号效果。',
     *files('outputs/lm_coupling_20261214/results/','matched_summary.csv true_label_relations.csv context_contrasts.csv'))
item(3,'移除方向与等距假编辑','三组各 992 个有序事实对，2 种子','移除来源方向相对旋转无关分量，真答案响应变号率高 28.23、33.62、35.94 个百分点。','前两组沿用 E09。测的是适配器读出方向。','保持改动距离与向量长度，另设精确复制。',
     *files('outputs/qwen_dynamics/results/','summaries.csv activation_A.csv activation_B.csv activation_C.csv'))
item(3,'舍入造成的非加性','72 个旧状态，各 16 个等字节组合','概率变异中加性模型未解释的比例由 FP32 后段的 5.66% 升到仅末次转 BF16 的 42.07%，原生为 61.49%。','仅第一组转换隔离了最后一次舍入。掩码按 FP32 设计。','用同掩码、同精度参照检查交互。',
     *files(native,'factorial.csv factorial_pairs.csv'))
item(3,'评价路径改变排序','GUI 两模型末层各 1,200 对，机器人另 2,000 状态','以 FP32 尾部为参照，居中使 GUI 反转由 207、456 降至 9、16。机器人八选一错误由 390 降至 2，改用原生参照则由 347 升至 396。','两个领域独立计数。排名变化无法直接换算为命中。','事先锁定参照路径并补原生复核。',
     'outputs/GUI_Zenith/records/zenith_20261216/recount.json',acl+'attribution/winner_summary.csv')
item(4,'Long 的方向分叉','10 任务共 40 世界，继续和六个方向','继续 26 次成功，逐世界事后最多 34 次。固定 −Z 救 6 伤 8。','同一终局用于选优和评分，每个分支只观测一次。','先估可救空间。固定动作和继续都须比较。',
     *files(rec,'e1_summary.json e1_pairs.csv e1_decisions.csv'))
item(4,'历史与干预时机','沿用 E13，整任务留出，3 种子','限定 −Z 时，主种子一步与八步 GRU 同为 32/40，去任务 02 后八步与继续同为 26/36。另一个七选一协议中当前观测 M1 成功率 69.17%，真实八步 M2 为 60.00%。秩 4 投影相对全局投影换向净增 3 次成功，新增干预净减 3 次。','三个种子的 120 次选择共享同一批世界。不要把效用 dU 当作成功数 dY。','比较当前、重复、乱序和错配历史，分开核算时机和选向。',
     'E2/result/metrics.csv',*files('devnext/results/history/','averages.csv by_seed.csv worlds.csv'),'devnext/results/projection/rank4_switches.csv','cpplus/GATE_RANKING_DECOMPOSITION.csv')
item(4,'Spatial 的成败与分叉','120 世界，每个两时点，主取第 40 步','规范继续 95 次成功，25 个失败中 10 个可救，95 个成功中 23 个有被误伤风险。任务 03 有两例所需动作不相交。','原轨迹和规范继续在第 40 步有 13 个终局不一致。两例当前观测不同。','并查原路重放和重复继续。报告一致子集。',
     *files(rec,'gct_scores.csv gct_points.csv gct_conflicts.csv gct_summary.json'))
item(4,'第十二步进展与终局','32 个分层开发世界，76 次实际编辑','短时进展超过 +0.5 mm 的 36 次无救回。两次救回的进展分别为 −2.81 和 −1.41 mm。','两次救回都来自任务 08。这里按实际编辑筛选。','保留代理判断有害的样本，按续控方式配对。',audit+'feedback.csv')
item(4,'首段一致与闭环成功','2,000 个初态，各四个控制器','WF3 到 Correct3 前五步一致率由 52.70% 升至 64.30%，成功率由 75.00% 降至 74.15%。共同匹配的 926 例中 197 例成败不同。','差异区间跨零。共同匹配属于事后分层。','动作代理和终局并报。按初态配对。',
     *files(acl+'focus/','episodes.csv rates.csv paired.csv command_agreement.csv'),*files(acl+'preserve/','prefix.csv endpoint_switches.csv'))
item(4,'尾部代价与提前终止','另一个第 80 步面板，2,000 个状态','11 选 1 命中 1,959 次，按 early=96 计，191 个状态贡献 84.20% 选择损失。','逐状态按 early=commands 计则有 198 个，另 7 个命令数不足 96 且损失均为零。终止后固定末位置。','给出选择损失分布和提前结束分层。',
     *files(acl+'late/','conditions.csv rates.csv summary.csv regret.csv'))
item(5,'先写定长码再揭示请求','沿用 E02 的普通遮挡测试，共 6,000 段历史','样本上精确复现既有策略，目标已知、目标延迟、目标和禁令延迟分别需 2、4、6 bit。2 bit 预留禁令令成本从 0.24912 降至 0.23990，成功率从 86.52% 降至 86.10%。','固定策略、固定请求支持集，解码表共享。只用对象和禁令编号。','风险、成本和成功分列。另计共享表和读写开销。',
     *files(late,'pattern_counts.csv restricted_results.csv restricted_contrasts.csv restricted_books.json'))
item(5,'延迟禁令改变可合并性','沿用 E13，20 对近邻及 7 种清单','一对世界全开放可共用 −Z，禁用后无法共用成功动作。两清单等权损失 25 个百分点。全部组合仅从 237/280 降至 235/280。','事后上限。变更允许动作集合，没有实际更换语言。','同时给出突出案例和完整分母。',
     *files(late,'long.json menu.py menu.csv menu_summary.json'))
item(6,'路径外信息与局部代理','G10 共 72 个状态。另一个读出诊断共 44 个状态','G10 中贪心一致的 69 例仍有 32 例换选。另 44 例中 Y 读出误差下降 41 例，其中位置分布误差下降 14 例、上升 25 例、持平 2 例。','两批独立计量，G10 和 E11 复用。另附 14 个首分歧点的 logit 交换表，原生路径 44/56 轴在不同背景下变号，样本按分歧筛选。','拆分读出、动作概率与物理响应。',
     kv+'results/g10.csv',*files('outputs/Transfer/results/','y_real.csv y_real_summary.csv'),audit+'logit_swaps.csv')
item(6,'物理非加性与可达性','31 个严格复现世界，1,302 个动作四格，另查其中一个触杯状态','39 格有接触非加性。单例人工重配令触杯概率高 22.19 个百分点，真实 K/V 编辑仅约 0.064 个百分点。','单状态的采样期望不代表闭环抓取成功率。','对照理论最优、可实现干预和实际执行。',
     *files('outputs/ActionGeometry/results/','summary.json interactions.csv'),*files('outputs/JointKV/','analysis/commands.csv g2/rotation/intervals.csv'))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, help='Robot directory. Omit to rebuild from the archived files.')
    args = p.parse_args()
    rows, checks, blobs = [], [], {}
    doc = ['# 指令、记忆与机器人行为的证据索引','',
           '建议先读 E02 的严格配对、E19 的延迟写入和 E15 的物理终局。三者各自检验一项条件，尚未在同一批自然语言任务中同时满足。新物理实验及静态移植双差另见同级目录，均未重复收录。','',
           '表格链接指向包内摘录。[完整索引](index.csv) 按条目列出原始相对路径和包内路径。[逐文件校验](files.csv) 记录对应关系、字节数与 SHA-256。原路径以 Robot 为根，../具身 指其同级目录。复算表保留其实际出自的分析目录。','',
           '六组中的样本有复用，不宜相加。救回指继续失败且干预成功，误伤指继续成功且干预失败。选择上限使用已知终局。数据均为既有实验，未新增仿真或训练。','']
    for number,(group,title,sample,finding,limit,use,sources) in enumerate(ITEMS,1):
        code = f'E{number:02d}'
        if number == 1 or ITEMS[number-2][0] != group:
            doc.extend([f'## {group}　{GROUPS[group-1]}', '',
                        '| 证据与随附表 | 样本 | 读数 | 解释限度 | 建议用途 |',
                        '|---|---|---|---|---|'])
        targets, links = [], []
        for source in sources:
            filename = Path(source).name
            target = f'{code}/{filename}'
            if target in blobs or Path(target).suffix not in {'.json','.jsonl','.csv','.py'}:
                raise ValueError(target)
            data = ((args.source / source) if args.source else (HERE / target)).read_bytes()
            if args.source and source == acl+'late/regret.csv':
                lines = data.splitlines(keepends=True)
                data = lines[0] + b''.join(line for line in lines[1:] if line.split(b',',3)[1:3] == [b'11',b'var_contrast/mix'])
            content = data.decode('utf-8-sig')
            if re.search(r'/(Users|root|home|tmp)/|@\w+\.\w+|BEGIN [A-Z ]*PRIVATE KEY|api_key\s*=|password\s*=',content,re.I):
                raise ValueError('Review source ' + source)
            if filename.endswith('.json'):
                json.loads(content)
            elif filename.endswith('.jsonl'):
                for line in content.splitlines():
                    json.loads(line)
            elif filename.endswith('.csv'):
                reader=csv.reader(io.StringIO(content))
                if not next(reader) or not next(reader):
                    raise ValueError(source)
            blobs[target]=data
            targets.append(target)
            links.append(f'[{filename}]({target})')
            checks.append([code,source,target,len(data),hashlib.sha256(data).hexdigest()])
        rows.append([code,group,GROUPS[group-1],title,sample,finding,limit,use,'\n'.join(sources),'\n'.join(targets)])
        doc.append(f'| **{code} {title}** <br>'+' · '.join(links)+f' | {sample} | {finding} | {limit} | {use} |')
    def table(path):
        return list(csv.DictReader(io.StringIO(blobs[path].decode('utf-8-sig'))))
    cond = {r['uid']:r for r in table('E18/conditions.csv')}
    selected = table('E18/regret.csv')
    tail = [r for r in selected if cond[r['uid']]['early']=='96']
    fraction = sum(float(r['regret']) for r in tail)/sum(float(r['regret']) for r in selected)
    short = [r for r in selected if cond[r['uid']]['early']==cond[r['uid']]['commands']!='96']
    if len(short)!=7 or any(float(r['regret'])!=0 for r in short):
        raise ValueError('Variable command count check')
    if len(selected)!=2000 or len(tail)!=191 or round(fraction*100,2)!=84.20:
        raise ValueError('Stopping-time check')
    total = sum(map(len,blobs.values()))
    if total > 24500000:
        raise ValueError(total)
    if args.source:
        for target,data in blobs.items():
            path=HERE/target
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(data)
    else:
        with (HERE/'files.csv').open(encoding='utf-8-sig',newline='') as f:
            if list(csv.reader(f))[1:] != [list(map(str,r)) for r in checks]:
                raise ValueError('Evidence digest mismatch')
    for name,fields,records in [('index.csv','编号 组号 类别 证据 样本 结论 局限 建议角色 原始相对路径 包内路径',rows),
                                ('files.csv','编号 原始相对路径 包内路径 字节 SHA256',checks)]:
        with (HERE/name).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(fields.split())
            writer.writerows(records)
    doc.extend(['','## 如何复核','',
                f'共 {len(rows)} 项，{len(checks)} 个源文件，合计 {total:,} 字节。E18 的 regret.csv 仅保留 pool=11 且 rule=var_contrast/mix 的 2,000 条记录，其他按原字节保留。E20 的 menu.py 可用本目录中的 long.json 独立重算。其他历史脚本用于核对生成规则，原运行环境和模型未打包。','',
                '在本目录运行 `python3 build.py`，用 Python 3.9 或以上版本的标准库核验随包文件并重建索引。若仍在原工作区，运行 `python3 build.py --source ../../..` 从指定的 Robot 根目录重新摘取清单中的文件。脚本只整理证据，不重新训练或估算原实验指标。',''])
    (HERE/'README_ZH.md').write_text('\n'.join(doc),encoding='utf-8')
    print(f'{len(rows)} items, {len(checks)} files, {total} bytes')

if __name__=='__main__':
    main()
