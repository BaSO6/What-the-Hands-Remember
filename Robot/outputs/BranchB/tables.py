"""Turn verified results into tables without excluding failed queries."""
from score import *
names={'gemma':'Gemma 4 12B IT','qwen':'Qwen4 35B A3B'}
labels={'W11':'完整 W+I+A','W01':'去 I','W10':'去 A','W00':'仅 W','U11':'去 W','U10':'仅 I','U01':'仅 A','U00':'三项关闭','W-wrongA':'中性对照错位','W-wrongLink':'姿态绑定错位'}
for s,title in [('U','首中尾'),('L','末三帧'),('W','W 选帧')]:
    for u,v in [('direct','提示 1'),('prompt2','提示 2'),('ensemble','双提示集成')]:labels[s+'-'+u]=title+' / '+v
def pp(n):return '0.00' if abs(n)<1e-10 else f'{n*100:+.2f}'
def ci(z):return f"{pp(z['avg'])} [{pp(z['ci'][0])}, {pp(z['ci'][1])}]"
def pct(v):return f'{100*v:.2f}%'
def summary():
    head=read(R/'p0.json');p=read(R/'p2.json');p1=read(R/'p1.json');audit=read(R/'diagnostic.json')
    doc=['# 逐项对照与资源核算','[返回主报告](README_ZH.md) · [逐项选择](by_question.csv) · [统计文件](p2.json) · [分组方案](groups.json)',
        '每个模型 17 组，每组 4 个暂停作业，每个作业两条人写描述。每个策略共 136 个判定。95% 区间按整组配对重抽，仅描述这批场景，实际独立站点和作者可能更少。每条语言单独解码，没有利用另一种说法的预测。下列成功率为一次仿真回位。']
    for m in models:
        f=p[m];stats=f['methods'];r=audit[m];d=p1[m]
        doc+=['## '+names[m],'### P0 与 P1','| 对照 | 成功 | 有效自由首词/调用 | 受限分数并列 | 并列项均分后的成功率 |','|---|---:|---:|---:|---:|']
        for typ,tit in [('rich','各 9 帧'),('tail','每条一张尾帧'),('last','整组一张尾帧'),('null','空白')]:
            row=head[m][typ]
            doc+=[f'''| {tit} | {row['success_count']} / 136 | {row['legal']} / {row['calls']} | {row['tied']} | {pct(r['P0'][typ]['tie_fair'])} |''']
        doc+=['',f"""丰富历史相对整组末帧为 {ci(head[m]['vs_last'])} 个百分点，相对各自保留尾帧为 {ci(head[m]['vs_tail'])} 个百分点。保持画面和选择不变，姿态键分别循环偏移 0、1、2、3 格，对应回位次数为 {r['P0']['rich']['all_shift_success']}。预先指定的一格错位另见 p0.json。""",
            f"""同一记录的两种描述使 {d['all']['pass_to_fail']} 对由成功转为失败，{d['all']['fail_to_pass']} 对反向。两句均成功占 {pct(d['all']['both']['avg'])}。不同记录、成功动作互斥时，两边都成功占 {pct(d['different']['avg'])}（共 {d['different']['n']} 个配对判定）。严格复核的 {d['strict']['flips']['n']} 对来自 {d['strict']['flips']['groups']} 组。""",
            '### P2 对照','| 固定方法 | 回位 | 成功率 | 双句都成功 | 调用数 | 总输入 token | 完整法减本行，百分点及区间 |','|---|---:|---:|---:|---:|---:|---:|']
        for k in ['U-direct','U-prompt2','U-ensemble','L-direct','L-prompt2','L-ensemble','W-direct','W-prompt2','W-ensemble','U00','U01','U10','U11','W00','W01','W10','W11','W-wrongA','W-wrongLink']:
            a=stats[k]
            doc+=[f"| {labels[k]} | {a['success_count']} | {pct(a['success'])} | {pct(a['both'])} | {a['calls']:,} | {a['tokens']:,} | {ci(r['gaps'][k]) if k!='W11' else '—'} |"]
        best=f['best'];ab=f['ablation'];v=f['tests'][best]
        doc+=['',f"""最高预定对照为 {labels[best]}，完整法相对它救回 {v['saves']} 次、误伤 {v['harms']} 次。点差与常规区间为 {ci(v)} 个百分点，18 项预定比较的 Bonferroni 校正下界为 {pp(v['lower'])} 个百分点。完整法相对更便宜的各作业一张尾帧为 {ci(r['vs_one_per_job'])} 个百分点。该项额外比较不进入原判定。""",
             '### 三个模块','| 模块 | 留一差值及 95% 区间，百分点 | 救回 | 误伤 | Shapley 分摊及 95% 区间，百分点 |','|---|---:|---:|---:|---:|']
        for lab in ['W','I','A']:
            u=ab[lab]
            doc+=[f"| {lab} | {ci(u)} | {u['saves']} | {u['harms']} | {ci(f['shapley'][lab])} |"]
        doc+=['',f"""中性对照对齐相对故意错一格为 {ci(ab['wrongA'])} 个百分点。完整法相对同一选择下错误姿态绑定为 {ci(ab['wrongLink'])} 个百分点。""",
              '| 项目 | 全部组合上的平均差及区间，百分点 |','|---|---:|']
        for k,z0 in f['effects'].items():doc+=[f"| {k} | {ci(z0)} |"]
        doc+=['','### 分数格式','| 写入 | 直接提示 1 | 直接提示 2 | 逆向判断 | 无指令直接 | 无指令逆向 |','|---|---:|---:|---:|---:|---:|']
        for key,items in f['components'].items():
            doc+=['| '+key+' | '+' | '.join(str(t['legal'])+'/'+str(t['calls']) for t in items)+' |']
        doc+=['','表中为给定首词集合内的自由首词次数。主评分始终按约定词元的相对分数解码，没有删掉其余输出。']
    doc+=['## 方法边界','差值符号统一为完整法减对照。留一比较在另两项开启时加入该模块，Shapley 对全部六种加入次序取平均，主效应则平均另两项的四种开关组合。二阶和三阶为差的差及其延伸。消融只能解释这里的实现与数据，不等于证明相关研究思想普遍有效或无效。','128 KiB 为分配上限。完整法每问 8 次调用，另有每组 8 次中性提示。双提示集成每问 8 次，无中性提示。多方法复用同一批原始输出，表格给出各自单独部署需要的推理次数。输入 token 取每次 attention mask 之和，含图像与文字。计算上限一致，实际开销不同。']
    (R/'TABLES_ZH.md').write_text('\n'.join((s+('\n' if not s.startswith('|') else ''))for s in doc))
if __name__=='__main__':summary()
