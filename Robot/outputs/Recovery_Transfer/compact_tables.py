"""Render a human-readable audit of frozen counts. No inference or re-scoring."""
from pathlib import Path
import sys,json,csv,argparse,math

ROOT=Path(__file__).resolve().parent/'compact'
names={'original':'原 ExtraTrees＋反演','compact':'受限读出','no_W':'去 W','no_I':'去 I','no_A':'去 A',
       'nearby':'近邻替代冲突见证','plain':'去全部辅助监督','sorted':'原读出按动作排序重训',
       'nearest':'标定 +10 mm 慢提','hand':'原几何接触规则','full6000':'首轮完整法 6,000 遍历',
       'flat200':'普通候选回归 200 树','simple_slow':'单纯慢提回归 40 树 × 5 位置',
       'nearest4':'标定 +4 mm 慢提','tiny195':'精简首轮读出 195 遍历',
       'oracle':'15 动作中有可行解','cover':'选中的 9 动作中有可行解'}
groups={'all':'全部','failed':'四次试探均失败','prior':'试探曾成功','failed_solvable':'四败且有可行解'}
def render(dry=False):
    base=ROOT/('dry' if dry else 'results')
    def read(n):return json.loads((base/(n+'.json')).read_text())
    c,blocks,cost,ci,gate=map(read,['counts','blocks','cost','intervals','gate'])
    p=json.loads((ROOT/'plan.json').read_text())
    assert gate['dry']==dry
    assert set(names)==set(c['all'])-{'n'}
    assert dry or (c['all']['n']==14400 and set(blocks)=={'jade','coral'})
    lines=[]
    put=lines.append
    def table(head,rows):
        put('| '+' | '.join(head)+' |')
        put('| --- |'+' ---: |'*(len(head)-1))
        for row in rows:
            assert len(row)==len(head)
            put('| '+' | '.join(map(str,row))+' |')
        put('')
    cnt=lambda z,k:f"{z[k]['hits']:,}"
    def rate(z,k):
        return f"{cnt(z,k)}（{z[k]['hits']/z['n']:.2%}）"
    def interval(x):
        return f"[{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}]"
    def pp(z,k):return f"{z[k]['pp']:+.2f}"
    def verdict(b):return '通过' if b else '未通过'
    put('# '+('开发数据排版检查，不能作为正式结果' if dry else '同预算独立验证 · 已知目标后一次纠正'))
    put('')
    if not dry:
        put('华为云独立生成 4,800 个新场景、14,400 个请求、57,600 条历史试探和 216,000 条候选分支。先公开两批全部选择，再开分。训练标签、正式协议和场景种子都在看到首轮新成绩前锁定。该组单独判断，不和首轮合并择优。')
        put('')
    put('每组三杯使用 27,254 字节，同一条历史、同样 4 次试探、同一物理检查点。拟合只用旧 60 个场景的 2,700 条二元终局。一个目标只执行一次高层选择。输入包含标定视觉轨迹和接触读数，语言已化为槽位，不能由此声称处理了自然语言或真机纠正。')
    put('')
    put('## 1　主比较与验收')
    put('')
    put('表中差值均为受限方法减对照的**绝对百分点**。救回是对照失败而受限方法成功，误伤是相反情况。两项主指标包含 15 个动作都无解的目标。')
    put('')
    table(['组别','分母','原基线','受限方法','救回','误伤','净增','95% 配对区间','校正下界'],
      [(groups[k],f"{z['n']:,}",rate(z,'original'),rate(z,'compact'),z['original']['gains'],z['original']['harms'],
        pp(z,'original'),interval(ci[k]['original']),f"{ci[k]['original']['lower']:+.2f}")
        for k,z in c.items() if k in ('all','failed')])
    put('**计算预算'+verdict(gate['budget'])+'。工程门槛'+verdict(gate['engineering'])+'。两项下界都达到 5 个百分点的强标准'+verdict(gate['at_least_five'])+'。**')
    put('')
    if not dry:
        for key in p['primary_masks']:
            z=c[key];b=z['original'];u=z['n'];need=math.ceil(u/20);net=b['gains']-b['harms']
            put(f"- {groups[key]}净增 {net:,} 个，达到 5 个百分点至少需 {need:,} 个。还有 {z['oracle']['hits']-z['compact']['hits']:,} 个有可行解却漏救的目标，另有 {u-z['oracle']['hits']:,} 个在整个动作库中无解。")
        put('')
    table(['批次及子组','分母','原基线','受限方法','救回','误伤','净增'],
       [(b+' · '+groups[k],z['n'],cnt(z,'original'),cnt(z,'compact'),z['original']['gains'],z['original']['harms'],pp(z,'original'))
         for b in blocks for k,z in blocks[b].items()])
    table(['范围','分母','原基线','受限方法','15 动作可救','9 动作可救','候选裁剪损失'],
       [(groups[k],z['n'],cnt(z,'original'),cnt(z,'compact'),cnt(z,'oracle'),cnt(z,'cover'),
          z['oracle']['hits']-z['cover']['hits']) for k,z in c.items()])
    put('后两组与前两组有重叠。可救数是事后看完整分支的上限。候选裁剪损失为从 15 个动作减到 9 个后失去所有可行解的目标数。')
    put('')
    put('## 2　哪些成分真的有用')
    put('')
    put('W 在训练时突出没有共同成功位置和配置的历史，I 表示加入按候选位置对齐的实测动态响应，A 固定夹持配置比较横向位置。独立增益只看预定对照的同时下界。')
    put('')
    z=c['all'];f=c['failed']
    table(['预定次级对照','全部成功','四败成功','全体救回','全体误伤','全体差值','95% 配对区间','校正下界'],
       [(names[k],rate(z,k),rate(f,k),z[k]['gains'],z[k]['harms'],pp(z,k),interval(ci['all'][k]),
         f"{ci['all'][k]['lower']:+.2f}") for k in p['secondary']])
    pos=gate['secondary']
    put('- W 的特定冲突设计须同时胜过去 W 和近邻对照，'+verdict(pos['no_W'] and pos['nearby'])+'。')
    put('- I 加入实测动态响应的检验'+verdict(pos['no_I'])+'。这里估计候选行动价值，未把恢复隐含摩擦系数作为检验对象。')
    put('- A 相对于去 A 的检验'+verdict(pos['no_A'])+'。W 与 A 相对不使用辅助监督的联合检验'+verdict(pos['plain'])+'。')
    put('')
    other=[k for k in p['descriptive'] if k not in ('oracle','cover')]
    table(['描述性比较','全部成功','全体差值','95% 区间','四败成功','四败差值','95% 区间'],
      [(names[k],rate(z,k),pp(z,k),interval(ci['all'][k]),rate(f,k),pp(f,k),interval(ci['failed'][k])) for k in other])
    put('上述描述性区间不用于选择替代主基线或追加显著性结论。40 树慢提回归每目标也只有 200 次遍历。普通 200 树候选回归为 3,000 次。')
    put('')
    put('## 3　同预算核查')
    put('')
    measures=[('trees','树数'),('traversals','每目标树遍历'),('nodes','树节点总数'),('tree_bytes','节点与值数组字节'),
        ('sum_visits','测试内部节点实际比较总数'),('mean_visits','每目标平均比较'),('p95_visits','每目标比较第 95 百分位'),('max_visits','最大比较')]
    def fmt(v):return f'{v:,}' if isinstance(v,int) else f'{v:,.2f}'
    table(['计算指标','原基线','受限读出','相对变化'],
       [(h,fmt(cost['original'][k]),fmt(cost['compact'][k]),f"{cost['compact'][k]/cost['original'][k]-1:+.2%}") for k,h in measures])
    comparisons=[int(x['compact_visits'])-int(x['original_visits']) for x in csv.DictReader((base/'paired.csv').open())]
    assert sum(comparisons)==cost['compact']['sum_visits']-cost['original']['sum_visits']
    put(f"仍有 {sum(v>0 for v in comparisons):,}/{len(comparisons):,} 个目标的内部节点比较较多。预定预算比较总数，不能声称每一次选择总比基线快。节点与值数组没有计入工作内存和特征构造，也不能折算为完全相同的总计算量。")
    put('')
    lat=json.loads((ROOT/'cloud_latency.json').read_text())['results']
    table(['旧 288 目标、单线程中位数','原基线','受限读出'],
         [(h,*[f'{lat[k][key]:.4f}' for k in ('original','compact')]) for key,h in
             [('three_queries_ms','三目标一组 ms'),('batch_ms_per_target','整批每目标 ms')]])
    put('不同机器的耗时不能直接比较。计时重做 20 遍，不计模拟、图像采集、训练或网络传输。[云端计时](cloud_latency.json) · [本地计时](local_latency.json)')
    put('')
    if not dry:
        put('## 4　统计与复算')
        put('')
        put('按批次分层，在各批内部按完整场景配对抽样 50,000 次，每次随场景携带三只杯子并重算四败分母。主比较为两个单侧 1% 下界。八项次级对照各占 0.005/8。95% 区间均为逐项区间。置信范围条件于训练集、控制器和当前生成分布。')
        put('')
        put('[协议](PROTOCOL_ZH.md) · [冻结文件](LOCK.sha256) · [事前选择](PREDICTIONS.sha256) · [开分摘要](RESULTS.sha256) · [完整配对表](results/paired.csv) · [分批](results/blocks.json) · [所有计数](results/counts.json) · [所有区间](results/intervals.json) · [成本](results/cost.json) · [门槛](results/gate.json) · [独立复算](recount.json)')
        put('')
        put('在实验根目录执行 python compact_verify.py 可用标准库重数终局。安装依赖后，python compact_verify.py --all 会在临时目录重训并核对所有选择和结果摘要。python compact_tables.py 可重建本页。')
    return '\n'.join(lines).strip()+'\n'

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--dry',action='store_true')
    parser.add_argument('--out',type=Path)
    a=parser.parse_args()
    s=render(a.dry)
    if a.out:a.out.write_text(s)
    elif a.dry:print(s,end='')
    else:(ROOT/'TABLES_ZH.md').write_text(s)
