"""Only counts until the matched 8,000 episodes have passed the complete-case check."""
from pathlib import Path
import json,datetime,collections
p=Path('formal');sync=p/'focus_archive'
out=Path('../../outputs/ACL_KV_20261215/formal');home=out/'focus'
c=json.loads((p/'focus.json').read_text())
suites=['spatial','object','goal','10']
arm=c['arms'];counts=collections.Counter()
for folder in [p/'harchive/closed',p/'harchive/extra_closed',p/'zarchive/corr/closed',p/'recover/closed']:
    for f in folder.glob('*_?_?_*.json'):
        s,t,g,m=f.stem.split('_',3);counts[m,s]+=10
def total(m):return sum(counts[m,s] for s in suites)
n=sum(total(m) for m in arm)
previous=['LocalJ4','KVTuner_search','KIVI4','Turbo4','WF4','Correct4']
z=json.loads((out/'live_local.json').read_text())
when=datetime.datetime.fromisoformat(z['utc']).astimezone(datetime.timezone(datetime.timedelta(hours=8)))
stamp=(sync/'hw.time').read_text().strip()
state='**四组共 8,000 条闭环已全部归档。**' if n==8000 else f'**已归档 {n:,} / 8,000 次，尚缺 {8000-n:,} 次。**'
rows=['# OpenVLA 7B 核心闭环','',f'{state} 2026 年 12 月 17 日 20:55 起只保留四个控制器。旧计划中其余轨迹单独封存，均不计入本表。','',f'华为云快照为北京时间 {stamp[:19].replace("T"," ")}，Zenith 备份为 {when.strftime("%Y-%m-%d %H:%M:%S")}。仅计完整批次，跨服务器传输不重复计数。','',
'|方法|Spatial|Object|Goal|Long|合计|剩余|','|---|---:|---:|---:|---:|---:|---:|']
for k,m in zip(['未压缩 BF16','公开方法适配 KVQuant3','内部分配 WF3','独立验证的 Correct3'],arm):
    rows.append('|'+k+'|'+'|'.join(map(str,[counts[m,s]for s in suites]+[total(m),2000-total(m)]))+'|')
rows+=['','## 选择依据','',
'按已完成的 2,000 个官方首帧原生联合 KL 选择对照。KVQuant3 在纳入的 3 bit 公开适配方法中最低，WF3 在补偿前的内部分配方法中最低。主方法 Correct3 具有独立姿态检验证据。尚未证明两组对照在整段控制中最强。候选集和检验规则是在首帧分析后、全组闭环分析前缩小的。','',
'四组均为 40 个任务，每任务 50 个初态，种子 7，批量 10。三种压缩控制器在所有 32 层上逐提示支付相同 KV 字节，含动态元数据。解码前重建 BF16。原生成功率、部署内存与离线 KL 分开解释。','',
'[四组方案](focus/focus.json) · [对照选择及开发核验](focus/BASELINES_ZH.md) · [首帧结果](RESULTS_ZH.md) · [独立验证](tiles/README_ZH.md) · [第 80 步精度与选择检验](late/README_ZH.md) · [跨组检验](../../../KV_Mechanism_20261216/interaction/README_ZH.md)'.replace('../../../KV_Mechanism','../../KV_Mechanism'),'',
'## 停止的扩展','',f'保留以下 {sum(total(m) for m in previous):,} 条已完成的非核心闭环，不计算不完整组的正式成功率。未开始的配置已从队列移除。物理选择器停止优化。V 整数码的追加验证停在 311 个面板，不汇总其正式结果。','',
'|已暂停配置|归档条数|','|---|---:|']
for m in previous:rows.append(f'|{m}|{total(m)}|')
rows+=['','以上表格替代原 34,000 条进度表。未完成的原协议、计划与原始结果保留。']
rows+=['',f"Zenith 离线前已归档 1,960 个 Correct3 起点。华为云接续同一方案，仅补 Long 任务 9 的第 10–49 号起点，已同步 {total('Correct3')-1960} / 40 条。"]
if n==8000 and (home/'rates.csv').exists():
    rows[3:3]=['','[查看核验后的成功率、区间和动作一致性](focus/README_ZH.md)']
    rows+=['','[正式结果](focus/README_ZH.md) · [分套件成功率](focus/rates.csv) · [配对区间](focus/paired.csv)']
tmp=out/'focus.tmp';tmp.write_text('\n'.join(rows)+'\n');tmp.replace(out/'STATUS_ZH.md')
print(stamp,n,[total(m)for m in arm],sum(total(m)for m in previous),flush=True)
if n==8000 and all(total(m)==2000 for m in arm) and len((sync/'hw.sha').read_text().splitlines())>=1408 and z['rollouts']['Correct3']==1960 and len(list((p/'recover/closed').glob('10_9_?_Correct3.json')))==4:(sync/'ready').touch()
