from report_layout import *
import pandas as pd,numpy as np
from pathlib import Path
R=Path(__file__).resolve().parent
def read(file):return pd.read_csv(R/'results'/f'{file}.csv')
metrics=read('metrics')
def row(name,split='test',bal=0,mode='raw',dose=1.,step=16):
    return metrics.query('split==@split and bal==@bal and measure==@mode and dose==@dose and step==@step and seed=="both" and model==@name').iloc[0]
def table(titles,lines):
    return '<table class="compact"><tr>'+''.join('<th>'+t+'</th>' for t in titles)+'</tr>'+''.join('<tr>'+''.join('<td>'+str(a)+'</td>' for a in line)+'</tr>' for line in lines)+'</table>'
names={'zero':'零预测','semantic_ols':'语义相似度','question_ols':'仅问题语义','knowledge_cos_ols':'知识梯度余弦','data_cos_ols':'数据梯度余弦','projection_ols':'梯度内积','fb_local':'多步局部 FB','fb_finite':'多步有限 FB','fb_finite_ols':'校准后有限 FB','overlap_ols':'答案重叠数'}
def main_table():
    rows=[]
    for n in ['zero','semantic_ols','question_ols','knowledge_cos_ols','data_cos_ols','projection_ols','overlap_ols','fb_local','fb_finite','fb_finite_ols']:
        v=row(n)
        rows.append([names[n],f'{v.mae:.4f}',f'{v.magnitude_mae:.4f}',f'{v.hit:.2%}' if n!='zero' else '—',f'{v.r:.3f}' if n!='zero' else '—'])
    return table(['留出 A · 16 步','响应 MAE ↓','幅度 MAE ↓','同号率','相关 r'],rows)
def dose_plot():
    bits=[]
    for i,dose in enumerate([.02,.2,1.]):
        left=54+205*i
        bits.append(f'<text x="{left+84}" y="18" text-anchor="middle" font-weight="600">混合比例 {dose:.0%}</text>')
        for j,x in enumerate([0,.5,1,1.5]):
            y=164-x*85
            bits.append(f'<line x1="{left-6}" x2="{left+175}" y1="{y}" y2="{y}" stroke="{("#81939d" if x==1 else "#d9e4e7")}"/>')
            if i==0:bits.append(f'<text x="37" y="{y+4}" text-anchor="end">{x:.1f}</text>')
        for j,(name,color) in enumerate([('semantic_ols','#93a8b8'),('knowledge_cos_ols','#bd744b'),('data_cos_ols','#3f76a4'),('fb_finite','#007a70')]):
            v=row(name,dose=dose);ratio=v.mae/v.zero;h=ratio*85
            leftx=left+6+42*j
            bits.append(f'<rect x="{leftx}" y="{164-h}" width="28" height="{h}" fill="{color}"/><text fill="{color}" x="{leftx+14}" y="{158-h}" text-anchor="middle">{ratio:.2f}</text>')
    for i,(name,c) in enumerate([('语义相似度','#93a8b8'),('知识梯度余弦','#bd744b'),('数据梯度余弦','#3f76a4'),('有限 FB','#007a70')]):
        x=56+i*155
        bits.append(f'<rect x="{x}" y="183" width="12" height="10" fill="{c}"/><text x="{x+18}" y="193">{name}</text>')
    return '<svg viewBox="0 0 678 204" font-size="12" fill="#234355">'+''.join(bits)+'</svg>'
def heatmap():
    pieces=[]
    mat=read('all_16step_full')
    mat=mat.query('split=="test" and measure=="raw" and bal==0')
    for pos,(title,c) in enumerate([('实测响应','y'),('多步有限 FB','fb_finite'),('校准后有限 FB','fb_finite_ols')]):
        a=mat.pivot_table(index='k',columns='j',values=c).values
        xoff=24+223*pos
        pieces.append(f'<text x="{xoff+96}" y="16" text-anchor="middle" font-weight="600">{title}</text>')
        for i in range(32):
            for j in range(32):
                val=a[i,j]
                if i==j:continue
                col='#00796e' if val>=0 else '#bc532a'
                strength=min(abs(val)/4,1)
                pieces.append(f'<rect x="{xoff+6*j}" y="{26+6*i}" width="5.85" height="5.85" opacity="{strength:.3f}" fill="{col}"/>')
        for tick in range(0,32,8):
            pieces.append(f'<text x="{xoff+6*tick+3}" y="233" text-anchor="middle">{tick}</text>')
            if pos==0:pieces.append(f'<text x="19" y="{33+6*tick}" text-anchor="end">{tick}</text>')
    return '<svg viewBox="0 0 678 238" font-size="11" fill="#274656">'+''.join(pieces)+'</svg>'
def swap_table():
    names1=['zero','semantic_ols','knowledge_cos_ols','data_cos_ols','fb_finite','fb_finite_ols']
    lines=[]
    for n in names1:
        cells=[names[n]]
        for group in ['test','new']:
            v=row(n,split=group,bal=1)
            cells.extend([f'{v.mae:.5f}',f'{v.hit:.1%}' if n!='zero' else '—'])
        lines.append(cells)
    return table(['等词频 · 16 步','A 的 MAE','A 同号率','B 的 MAE','B 同号率'],lines)
page('01　主检验　/　真实语言模型上的合成知识','多步 FB 能预测方向，幅度取决于扰动大小',f"""
<p class="lead">在 Qwen2.5-0.5B-Instruct 的 992 个留出知识对上，16 步有限 FB 在小扰动下同时预测对了方向和量级。完整扰动下，同号率仍有 <em>83.47%</em>，预测的绝对值却平均达到实测的 <b>2.16 倍</b>，整体误差超过零预测。</p>
<h3>完整扰动下的配对终点预测</h3>
{main_table()}
<p class="small">每个方法共 1,984 个响应，来自 32 个来源 × 31 个其他目标 × 2 个初始化。响应 MAE 为平均 |预测 − 实测|，幅度 MAE 为平均 ||预测| − |实测||，单位为 nat。除零预测和两种未校准 FB，其余方法仅用开发集拟合斜率和截距。零预测不提供方向。</p>
<h3>为什么主检验不能只看相关系数</h3>
<p>实测平均绝对响应为 1.454 nat，有限 FB 预测为 3.137 nat。方向与大小的排序有信息，直接外推却偏大。按来源成块重采样，未校准 FB 相对零预测的 MAE 差是 +0.513 nat，95% 区间为 [+0.223, +0.817]。</p>
<div class="box"><b>最强的主检验基线</b>　数据梯度余弦直接使用来源训练分布引起的梯度变化，MAE 为 0.711。用开发集校准的 FB 为 0.780，差值 +0.069，95% 区间 [+0.007, +0.131]。不能宣称多步 FB 在完整扰动下全面胜出。</div>
<h3>知识之间的关系</h3>
<p>单来源训练中，答案词共享与更强的变化相关。经等词频交换、同答案背景扣除和候选答案配平后，同类地标仍表现出较强的耦合。这个结果支持特定任务内的共享学习方向，尚不能外推到开放域知识依赖。</p>
<p class="small">本报告中，A 为预先设定的留出集。B 是看到 A 的结果后为补充实验单独构造的全新留出集。两组结果分别报告。</p>
""")
page('02　实验设计　/　来源与探针分离','一个来源只训练它自己的事实，其他事实只测量',"""
<p class="lead">主实验将虚构城镇、地标类别和两词徽记组成登记表。例如 Iverna 的花园分配到 blue star，Jorvik 的花园分配到 red star。登记表中的对应关系是随机指定的，事实之间没有预设逻辑蕴含。</p>
<h3>三套互不重叠的事实</h3>
<table class="compact left"><tr><th>用途</th><th>地标类别，每组另有 8 个城镇</th><th>可用信息</th></tr>
<tr><td>开发集</td><td>港口、果园、图书馆、天文台</td><td>只用于确定预测尺度</td></tr>
<tr><td>留出 A</td><td>花园、车站、博物馆、剧院</td><td>封存预测后测量终点</td></tr>
<tr><td>留出 B</td><td>学校、桥梁、宫殿、喷泉</td><td>追加对照的全新面板</td></tr></table>
<p>每组 8 × 4 = 32 条事实。4 种颜色 × 4 种图案组成 16 个答案，各出现两次。组间共享词表和问法框架，实体、地标类别与事实均分开。这里的“未见”指未用于拟合预测器、未在来源训练中包含目标事实。预测时已知目标及其正确答案，可读取其探针梯度。</p>
<h3>Teacher 的条件响应</h3>
<p>同一个冻结的 Qwen 在未提供记录和提供正确记录时各生成一棵两层概率树。第一步在四种颜色中归一化，第二步在给定颜色后对四种图案归一化。枚举全部叶，不按 Teacher 是否答对筛选。A 中正确答案均值从 6.71% 升至 28.93%，30/32 上升，平均叶 TV 为 0.648。</p>
<div class="formula">p<sub>λ</sub> = (1 − λ)p<sub>N</sub> + λp<sub>C</sub>　　　 λ ∈ {0.02, 0.20, 1.00}<br>
Y<sub>j←k</sub> = H<sub>j,T</sub>(p<sub>λ,k</sub>) − H<sub>j,T</sub>(p<sub>N,k</sub>)</div>
<h3>Student 的真实训练终点</h3>
<p>Student 从相同预训练权重出发，仅学习末层 MLP 的 down_proj 上 rank 4、α = 8 的 LoRA，共 23,040 个可训练参数。全批 AdamW，学习率 0.0005，权重衰减 0.01，种子 7219 和 7220。用两种英文训练问法，按 16 叶期望最小化受限候选的逐词交叉熵，测量第 1、4、16 步。</p>
<p>独立两种探针问法从未进入训练。每个位置取正确词的 logit 减去其余三词 logit 的均值，再跨位置与问法平均。第二词给定正确颜色。正值表示相对中性训练，正确答案的相对得分提高。另用第三种问法计算知识梯度。</p>
<div class="box">主检验排除矩阵对角线。A 的完整条件下，来源自身读出有 56/64 提高。扣除无关背景后是 47/64。所有来源进入分析，包括自身未学好的情况。</div>
<p class="small">补充按每个探针的 16 个完整答案联合概率取第一名。单来源条件下，来源正确率在 A 从 7.81% 升至 21.88%，在 B 从 7.81% 升至 32.81%。其他目标的准确率变化为 −0.50、−1.49 个百分点。此项只核对实际选择，不用于拟合。</p>
""")
page('03　幅度与方向　/　留出 A','同一条分布方向，外推距离改变预测精度',f"""
<p class="lead">横向比较固定 16 步中性参考轨迹，只改变中性与条件叶分布的混合比例。纵轴为各方法 MAE 除以零预测 MAE，低于 1 表示优于零预测。FB 使用完整导数，未在开发集校准。</p>
{dose_plot()}
{table(['混合比例','零预测 MAE','有限 FB MAE','同号率','相关 r','较零预测降幅'],[[f'{d:.0%}',f'{v.zero:.5f}',f'{v.mae:.5f}',f'{v.hit:.2%}',f'{v.r:.4f}',f'{v.gain:.2%}'] for d in (.02,.2,1.) for v in [row('fb_finite',dose=d)]])}
<p>在 2% 与 20% 两档，FB 相对数据梯度余弦的 MAE 差分别为 −0.0315 和 −0.1298 nat，来源分块区间为 [−0.0345, −0.0284] 与 [−0.1656, −0.0935]。混合比例指两个概率分布的插值系数，不能理解成修改了相同比例的训练文本。</p>
<h3>完整扰动的跨知识响应矩阵</h3>
{heatmap()}
<p class="small">行是来源 k，列是目标 j，编号 0 至 31，每四项属于一个城镇。每格取两种子的有符号均值。<em>绿色为正</em>，<span class="red">橙色为负</span>，白色为零，±4 nat 以上颜色饱和，对角留空。统计指标使用完整精度逐条计算。</p>
<p class="small">固定完整扰动，1、4、16 步的未校准有限 FB 同号率依次为 64.36%、73.29%、83.47%。对应 MAE 分别为 0.00878、0.11693、1.96680 nat。不同预算的真实响应尺度也随之改变。</p>
""")
page('04　追加对照　/　分离答案偏好与配对信息','保持徽记词频相同，再看知识之间的影响',f"""
<p class="lead">从每个目标扣除同答案在六个无关问题上的平均变化，A 的平均绝对响应从 1.454 降至 0.0406 nat。这提示全局答案偏好很强，差值不能解释为因果比例。</p>
<h3>同一个附加实验，在两套留出事实上运行</h3>
<p>为每个来源 k 增加一个无关的邮局问题 b。两组训练看到相同的问题，以相同权重学习同一组完整徽记概率。唯一的分布变化是问题与答案分布的配对。其他 31 个目标仍不受监督。</p>
{table(['训练对照','来源 k','无关邮局 b','合并叶分布'],[['中性臂','pN','pC','(pN + pC) / 2'],['条件臂','pC','pN','(pN + pC) / 2']])}
<p class="small">两棵树共同贡献导数。邮局的监督也变了，全部效应不能单独归因给 k。</p>
{swap_table()}
<p>上表为扣除背景前的跨知识实测响应。A 的未校准 FB 比零预测低 24.2%，但按来源分块的 MAE 差区间 [−0.0648, +0.0405] 跨零。两个种子的降幅为 −9.0% 和 +60.5%。B 的降幅为 58.5%，区间 [−0.0582, −0.0361] nat，两个种子的降幅分别为 58.4% 和 58.5%。</p>
<h3>扣除同答案背景后</h3>
{table(['交换实验','零预测','数据梯度余弦','有限 FB','FB 同号率','FB 相关 r'],[[name,f'{v.zero:.5f}',f'{row("data_cos_ols",group,1,"adjusted").mae:.5f}',f'{v.mae:.5f}',f'{v.hit:.2%}',f'{v.r:.3f}'] for group,name in [('test','留出 A'),('new','留出 B')] for v in [row('fb_finite',group,1,'adjusted')]])}
<div class="box"><b>需要保留的负结果</b>　交换实验的来源自身读出只有 A 27/64、B 22/64 提高。可预测的跨条件响应不保证来源知识已经学会。B 的普通单来源复核也出现幅度高估，未校准 FB 的 MAE 为 1.797，零预测为 1.522 nat。</div>
""")
page('05　内部关系　/　探索性机制分析','共享地标类别的影响更强，方向并不固定',"""
<p class="lead">在未扣背景的 16 候选诊断中，单来源训练时，与来源徽记两词相同的候选比两词均不同的候选变化更大。在 A、B 上分别为 2.14 和 2.03 倍。把完整答案分布配平后，倍数变为 1.04 和 1.19，两组差值区间均跨零。</p>
<h3>排除答案构成差异后，比较目标上下文</h3>
<p>固定来源和训练终点，对每个目标枚举全部 16 个候选，逐一扣除相同答案的六背景均值，再平均绝对变化。这样每个目标的答案构成严格相同。这里只把候选当作诊断读出，不把它们算作新增事实。</p>
<table class="compact"><tr><th>等词频交换</th><th>两者不同</th><th>同城镇</th><th>同地标类别</th><th>同类别 / 两者不同</th></tr>
<tr><td>A 原问法</td><td>0.01295</td><td>0.02101</td><td>0.02270</td><td class="num">1.75 倍</td></tr>
<tr><td>A 改写地标</td><td>0.01483</td><td>0.02079</td><td>0.02589</td><td class="num">1.75 倍</td></tr>
<tr><td>B 原问法</td><td>0.01196</td><td>0.01835</td><td>0.02819</td><td class="num">2.36 倍</td></tr>
<tr><td>B 改写地标</td><td>0.01234</td><td>0.01915</td><td>0.02456</td><td class="num">1.99 倍</td></tr></table>
<p>以 Iverna 的花园为例，另一座城镇的花园与它共享地标类别，同城的博物馆只共享城镇。每个来源有 7 个同类异城目标、3 个同城异类目标、21 个城镇和类别均不同的目标。原问法下，同类组相对均不同组的平均差分别为 +0.00975 和 +0.01624 nat，来源分块区间分别为 [0.00675, 0.01290]、[0.01027, 0.02318]。逐来源有 29/32、30/32 更强。</p>
<p>改写将 school 换为 academy、theater 换为 playhouse 等，结果仍在。改写不是严格同义验证。仅看真实指定答案时，同类地标组的正响应比例分别为 53.3% 和 47.8%。强影响也可能是负向的。</p>
<h3>内部激活的重叠能否解释哪些目标更敏感</h3>
<p>在训练前，取末层 MLP 降维投影的输入。来源用“来源减邮局”的特征差，目标用“目标减背景”的特征差。两者取内积绝对值，颜色位置权重 1/2，四个图案前缀各 1/8。固定来源，在 31 个目标上计算它与上表所用强度的 Spearman 相关，再平均 32 个来源。</p>
<table class="compact"><tr><th>平均秩相关</th><th>特征差内积绝对值</th><th>特征差余弦绝对值</th><th>句子语义余弦</th></tr>
<tr><td>留出 A</td><td class="num">0.666</td><td>0.543</td><td>0.335</td></tr>
<tr><td>留出 B</td><td class="num">0.707</td><td>0.654</td><td>0.340</td></tr></table>
<div class="box">在相同来源和相同关系类别内去均值后，特征差内积与强度的 Pearson 相关仍为 0.583、0.708。它同时保留方向重叠和激活大小。这是事后关联，不能据此认定特定神经元存储了共享知识。</div>
""")
page('06　数值核验　/　解释边界','把树恒等式、轨迹导数与实际终点分开验证',"""
<h3>两层概率树如何进入多步预测</h3>
<p>对目标 j 的两种探针读出 H，在中性训练轨迹上反向传播，求 16 个叶概率对应的导数 w。传播穿过 LoRA 两个因子、AdamW 两阶矩、偏差校正和衰减。系数已包含学习率。代码用读出线性组合一次计算多个目标的树配对。</p>
<div class="formula">B = wᵀ(p<sub>λ</sub> − p<sub>N</sub>) = ∑<sub>h,a</sub> μ<sub>λ</sub>(h) ΔK(a|h) A<sub>N</sub>(h,a)<br>
Y − L = (B − L) + (Y − B)</div>
<p>L 使用中性占用率。B 用条件占用率，精确计算同一固定 w 的期望差。对 H 而言它仍为局部项。A 的 16 步完整扰动下，核项的平均绝对值 0.995，训练余项 1.967，局部预测总误差 2.075 nat。颜色与图案两部分预测有 42.7% 反号，误差项也可能相互抵消。</p>
<h3>独立数值检查</h3>
<table class="compact left"><tr><th>检查</th><th>方法与范围</th><th>最大绝对差</th></tr>
<tr><td>树配对</td><td>开发集与 A，叶差点积对照两位置求和</td><td>4.00×10⁻¹⁴</td></tr>
<tr><td>中性终点</td><td>可微更新对照原生 torch.optim.AdamW</td><td>4.45×10⁻¹⁵ nat</td></tr>
<tr><td>重训差分</td><td>开发集与 A，ε 为 10⁻⁵、10⁻⁶、10⁻⁷、10⁻⁸</td><td>12.69、0.00526、5.18×10⁻⁵、1.49×10⁻⁶</td></tr>
<tr><td>追加实验</td><td>沿单来源或交换方向，ε 为 10⁻⁸</td><td>2.67×10⁻⁵</td></tr>
<tr><td>整模回放</td><td>384 个得分差，装回训练后的 LoRA 重新前向</td><td>9.01×10⁻⁶ nat</td></tr></table>
<p class="small">预设差分步长在部分 AdamW 路径上误差很大。看到这一点后追加两档更小步长，保留全部结果。中性与条件端点来自完整的优化器重训。整模回放检查了来源 0、16 和全部目标的两个种子，覆盖 A 单来源、B 两种条件。冻结前缀用 FP32，缓存边界后的计算与训练用 FP64，整模回放用 FP32。</p>
<h3>证据边界</h3>
<p>语义相似度来自独立的 all-MiniLM-L6-v2。知识梯度余弦比较两个事实的探针梯度。数据梯度余弦比较来源负损失梯度差与目标读出梯度。所有校准只用开发集的非对角项。区间均按 32 个来源成块配对重采样 5,000 次，保留两种子与全部目标，不能覆盖新的模型、词表和知识域。</p>
<div class="box">交换对照中，3,968 次跨目标探针的准确率在 A、B 仅提高 0.10、0.08 个百分点，连续得分的预测精度不能替代准确率。结论限于一个 4.94 亿参数预训练模型、一个可训练投影和受限两词回答。独立问法检验了同一任务中的迁移，尚未检验开放式事实回忆、逻辑依赖或多层联合微调。</div>
""")
(R/'report.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>跨知识耦合实验</title><style>'+style+'</style><body>'+''.join(pages)+'</body></html>')
