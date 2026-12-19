"""Generate readable metric tables from the frozen scorer without any model choice."""
import json,sys
from pathlib import Path

NAMES={
'original':'旧 ExtraTrees＋反演','original_no_inverse':'旧 ExtraTrees 去反演','old6000':'旧读出器 6,000 棵树',
'sorted':'按动作排序、旧读出器重训','vote24':'旧读出器平均 24 种排列','hand':'原手工几何与接触规则',
'nearest':'标定最近位置慢提','attempt':'复用历史最优试探','fixed':'训练集最常成功动作','flat160':'单用 160 棵候选回归树',
'flat200':'单用 200 棵候选回归树','flat160_slow':'160 棵候选回归树，仅慢提','flat200_slow':'200 棵候选回归树，仅慢提',
'primary_slow':'完整分数，仅慢提','pose160':'候选回归仅用初始几何与设计','tiny195':'精简读出器，195 次树遍历',
'broken_binding':'仅测试时错配动作与读数','no_touch':'去掉双指触觉、重训','no_gap':'去掉实测开度、重训',
'no_rgb_motion':'去掉后续 RGB 变化、重训','disagree_only':'比较变胜负的动作，不要求另一个冲突历史',
'W1I1A1':'完整模型','W0I1A1':'去 W','W1I0A1':'去 I','W1I1A0':'去 A','oracle':'事后最优'}
GROUP={'all':'全部目标','failed':'四次试探全失败','prior':'曾有试探成功','failed_solvable':'四败且事后可救','slip':'历史发生滑落'}
def F(x):return f"{x:+.2f}"
def show(v):return f"{v['success']:,}（{v['rate_pct']:.2f}%）"
def ci(d):return '['+', '.join(F(x) for x in d['ci95'])+']'
def main(root):
    base=Path(root)
    load=lambda f:json.loads((base/(f+'.json')).read_text())
    p=json.loads(Path('plan.json').read_text())
    s=load('counts');blocks=load('by_block');C=load('intervals');mech=load('mechanism');gate=load('gate')
    read=p['main'];old=p['baseline']
    total=sum(b[1] for b in p['blocks'])
    lines=['# 逐项统计表' if not gate['dry'] else '# 旧数据格式检查，禁止用作新结果']
    def add(*rows):
        lines.extend(['',*rows])
    def table(header,rows):
        def line(r):return '| '+' | '.join(map(str,r))+' |'
        add(line(header),line(['---']+['---:']*(len(header)-1)),*[line(r) for r in rows])
    add('相同目标、相同检查点、相同候选动作库。表中的差值单位均为**绝对百分点**。除特别注明外，差值为完整模型减行内对照。救回表示原对照失败、完整模型成功，误伤则相反。终局以 MuJoCo 实际分支为准。')
    add('## 1　两个预定主指标')
    rows=[]
    for name in ('all','failed'):
        d=s[name];e=C[name][old]
        rows.append([GROUP[name],d['n'],show(d[old]),show(d[read]),F(e['pp']),ci(e),F(e['adjusted_lower'])])
    table(['组别','分母','旧基线','完整方法','差值','95% 场景区间','校正下界'],rows)
    if not gate['dry']:
        add('按预定的两个主指标共同判定。点估计至少 5 且校正下界为正的工程门槛**'+('通过' if gate['point_and_positive'] else '未通过')+'**。两个校正下界都至少为 5 的更强标准**'+('通过' if gate['lower_at_least_five'] else '未通过')+'**。')
    rows=[]
    for name in ['all','failed','prior','failed_solvable','slip']:
        d=s[name]
        if not d['n']:continue
        v=d[old];g=v['main_rescues'];h=v['main_harms']
        rows.append([GROUP[name],d['n'],v['success'],d[read]['success'],d['oracle']['success'],g,h,g-h])
    table(['组别','分母','旧基线','完整','事后最优','救回','误伤','净增'],rows)
    add('后两个子组是回看物理结果后的描述，存在重叠。事后最优是 15 个动作中至少有一个成功的目标数，不能部署。')
    rows=[]
    for key,d in blocks.items():
        for name in ['all','failed']:
            x=d[name];o=x[old]
            rows.append([key+' · '+GROUP[name],x['n'],o['success'],x[read]['success'],o['main_rescues'],o['main_harms'],F(o['main_minus_pp'])])
    table(['独立批次','分母','旧基线','完整','救回','误伤','差值'],rows)
    add('## 2　等输入对照与实际收益')
    tags=['original','old6000','sorted','vote24','original_no_inverse','nearest','hand','attempt','fixed','flat160','flat200','flat160_slow','flat200_slow','primary_slow','pose160','tiny195','disagree_only','W1I1A1','oracle']
    rows=[]
    for k in tags:
        d=s['all'][k]
        rows.append([NAMES[k],show(d),show(s['failed'][k]),d['main_rescues'],d['main_harms'],F(d['main_minus_pp']),ci(C['all'][k])])
    table(['对照','全体','四败','全体救回','全体误伤','全体差值','95% 区间'],rows)
    add('## 3　见证、响应反演与归因')
    add('W 控制是否要求存在成功集合不相交且对两动作偏好相反的历史。I 控制是否读出动作对应的动态反应。A 控制是否只拟合单因素交换，再把两条路径平均。三个开关都关闭仍保留初始几何、试探设计与普通比较树。')
    rows=[]
    for k in sorted(k for k in s['all'] if k.startswith('W')):
        rows.append([k,show(s['all'][k]),show(s['failed'][k]),show(s['prior'][k]),F(C['all'][k]['pp']),ci(C['all'][k])])
    table(['开关','全体','四败','曾成功','与完整的差距','95% 区间'],rows)
    rows=[]
    for k in p['secondary']:
        v=C['all'][k]
        rows.append([NAMES[k],F(v['pp']),ci(v),F(v['adjusted_lower']),'是' if v['lower_positive'] else '否'])
    table(['预定次级对照','差值','95% 区间','七项校正下界','下界为正'],rows)
    rows=[]
    for k in ('W','I','A'):
        z=[C[g]['phi_'+k] for g in ['all','failed','prior']]
        rows.append([k,*[F(b['pp'])+' '+ci(b) for b in z]])
    table(['六种加入顺序的平均增量','全体','四败','曾成功'],rows)
    add('删去单项与平均边际贡献回答不同问题。后者及 95% 区间仅作描述，预定贡献检验看七项校正下界。')
    rows=[]
    for k in ['no_touch','no_gap','no_rgb_motion','broken_binding']:
        v=C['all'][k];a=C['failed'][k]
        rows.append([NAMES[k],show(s['all'][k]),F(v['pp']),ci(v),F(a['pp']),ci(a)])
    table(['测量干预','全体成功','全体差值','95% 区间','四败差值','95% 区间'],rows)
    add('错配实验只把响应数组循环移位，保留各个读数和动作编号，形成训练时未见的错配。传感器删项包含重训。二者不能等同于历史信息的理论必要性。')
    add('## 4　可救却失败的分支')
    rows=[]
    for name in ['all','failed','prior']:
        m=mech[name]
        for label,k in [('旧基线','baseline_missed'),('完整','main_missed')]:
            e=m[k]
            assert sum(e[t] for t in ('position_only','profile_only','either','both_needed'))==e['n']
            rows.append([GROUP[name]+' · '+label,e['n'],e['position_only'],e['profile_only'],e['either'],e['both_needed']])
    table(['人群与方法','漏救','仅位置可单改','仅配置可单改','任一种单改均可','必须两项都改'],rows)
    add('从该方法实际选择的失败动作出发，固定一个因素，检查改变另一个因素时是否存在成功动作。配置是夹爪开度与起升时长的组合。')
    rows=[]
    for name in ['all','failed','prior']:
        m=mech[name]
        total_gain=m['gain_position']+m['gain_profile']
        total_harm=m['harm_position']+m['harm_profile']
        assert total_gain==s[name][old]['main_rescues'] and total_harm==s[name][old]['main_harms']
        rows.append([GROUP[name],m['choices_changed'],m['gain_position'],m['gain_profile'],m['harm_position'],m['harm_profile'],m['credit_dominance_correct'],m['unique_cause_when_changing_both']])
    table(['组别','选项改变','救回归于位置','救回归于配置','误伤归于位置','误伤归于配置','主因预测对','可判定数'],rows)
    add('两条路径的实际终局差各占一半，所以会出现小数。右两列只统计同时改变两个因素、成败翻转、且两项归因绝对值不等的情况。这不是对模型内部机制的直接测量。')
    m=mech['all']
    add(f"在 24 种等价记录顺序下，旧读出器有 {m['baseline_permutation_action_changed']:,} 个目标改变动作，{m['baseline_permutation_win_changed']:,} 个目标改变成败。新读出器规范排序后的输入对全部排列一致。这是设计保证的顺序不变性。")
    if not gate['dry']:
        add('## 5　统计口径')
        add(f"固定样本 {total:,} 个场景，各有三个目标。按随机批分层、整场景配对重采样 {p['reps']:,} 次。分组分母在每次重抽时重算。两个主指标的单侧错误率预算共 0.02，七项次级比较共 0.005。其余区间仅供诊断。训练样本固定，未涵盖训练集重新抽样的波动。")
    add('[预设验收](../PROTOCOL_ZH.md) · [逐目标清单](paired.csv) · [成败数](counts.json) · [区间](intervals.json) · [交换诊断](mechanism.json) · [验收结果](gate.json)')
    (base/'TABLES_ZH.md').write_text('\n'.join(lines).rstrip()+'\n')
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'results')
