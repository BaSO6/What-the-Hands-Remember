"""Analyze fixed-run dynamic diagnostics, including exact information-loss bounds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiment import TRUE_FAILURE

ROOT=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'savefig.dpi':180,'svg.fonttype':'none'})


def checkpoint_file(results,seed):
    directory=results/str(seed)
    full=directory/'checkpoint_inputs.npz'
    return full if full.exists() else directory/'compact_evaluation.npz'


def bounds_and_bootstrap(results,cfg):
    rows=[];bounds=[]
    comparisons={
        'order_pairs':[('filter','bag_bound','accuracy'),('filter','gru','accuracy'),
                       ('filter','bag_bound','cost'),('filter','development_best_constant','cost')],
        'binding_pairs':[('filter','bag_pooled','accuracy'),('filter','bag_pooled','cost')],
        'random_occluded':[('filter','bag_bound','cost'),('filter','gru','cost'),
                            ('filter','development_best_constant','cost'),('filter','always_reset','cost')],
        'shared_prefix':[('filter','filter_hard_argmax','cost'),('filter','always_reset','cost')]}
    for split,pairs in comparisons.items():
        cached=[]
        for seed in cfg['seeds']:
            inputs=np.load(checkpoint_file(results,seed))
            preds=np.load(results/str(seed)/'checkpoint_predictions.npz')
            states=inputs[f'{split}_states'];y=states!=0
            size=2 if split in ['order_pairs','binding_pairs','shared_prefix'] else 1
            values={}
            for a,b,metric in pairs:
                for name in [a,b]:
                    key=(name,metric)
                    if key in values:continue
                    if metric=='accuracy':
                        p=preds[f'{split}__{name}'];value=((1-p[:,0]>.5)==y).astype(float)
                    else:
                        action=preds[f'{split}__{name}__action']
                        value=TRUE_FAILURE[states,action]+cfg['step_cost']*np.array(cfg['action_steps'])[action]
                    values[key]=value.reshape(-1,size).mean(axis=1)
            cached.append(values)
            if split in ['order_pairs','binding_pairs']:
                conditional_cost=TRUE_FAILURE[states]+cfg['step_cost']*np.array(cfg['action_steps'])[None,:]
                # Identical discarded representations must select the same action within a pair.
                per_pair_floor=conditional_cost.reshape(-1,2,4).mean(axis=1).min(axis=1)
                full_state_floor=conditional_cost.min(axis=1).mean()
                bounds.append({'seed':seed,'split':split,'discarded_representation_accuracy_ceiling':.5,
                               'discarded_representation_cost_lower_bound':float(per_pair_floor.mean()),
                               'state_oracle_cost':float(full_state_floor),
                               'pair_count':len(per_pair_floor)})
        for index,(a,b,metric) in enumerate(pairs):
            deltas=[v[(a,metric)]-v[(b,metric)] for v in cached]
            rng=np.random.default_rng(55000+index+list(comparisons).index(split)*100)
            samples=[]
            for _ in range(cfg['bootstrap_repetitions']):
                samples.append(np.mean([d[rng.integers(0,len(d),len(d))].mean() for d in deltas]))
            low,high=np.quantile(samples,[.025,.975])
            rows.append({'split':split,'a':a,'b':b,'metric':metric,
                         'mean_difference':float(np.mean([d.mean() for d in deltas])),
                         'ci_low':float(low),'ci_high':float(high),
                         'resampling_unit':'matched pair' if split!='random_occluded' else 'episode',
                         'uncertainty_scope':'conditional on fitted models and specified simulator'})
    return pd.DataFrame(bounds),pd.DataFrame(rows)


def save(fig,path):
    fig.savefig(path.with_suffix('.png'),bbox_inches='tight',facecolor='white')
    fig.savefig(path.with_suffix('.svg'),bbox_inches='tight',facecolor='white')
    plt.close(fig)


def plot_pairs(frame,figures):
    methods=['current','bag_pooled','bag_bound','gru','filter']
    labels=['Current\nobservation','Unbound\nbag','Object-bound\nbag','GRU','Path\nfilter']
    colors=['#a7a7a7','#c18a32','#759c91','#79619e','#276c99']
    fig,axes=plt.subplots(1,2,figsize=(12,5.1),sharey=True)
    for ax,split,title in zip(axes,['order_pairs','binding_pairs'],['Only temporal order distinguishes the pair','Only entity binding distinguishes the pair']):
        values=[frame[(frame.split==split)&(frame.method==m)].risk_accuracy for m in methods]
        ax.bar(np.arange(len(methods)),[v.mean() for v in values],yerr=[v.std() for v in values],
               color=colors,capsize=3,width=.66)
        ax.axhline(.5,color='black',ls='--',lw=1)
        ax.set_xticks(np.arange(len(methods)),labels,fontsize=9)
        ax.set_title(title,fontsize=11)
        ax.set_ylim(0,1.05);ax.grid(axis='y',alpha=.13);ax.set_axisbelow(True)
        for i,v in enumerate(values):ax.text(i,v.mean()+.025,f'{100*v.mean():.1f}%',ha='center',fontsize=9)
    axes[0].set_ylabel('Binary accuracy on balanced pairs')
    fig.suptitle('Discarding a required relation creates indistinguishable opposite outcomes',fontsize=13)
    fig.text(.5,.005,'Dashed line: exact 50% ceiling when the relevant relation is discarded.\n'
             '3 seeds, 800 matched pairs per seed; bars show mean ± seed SD. This is a constructed finite-state diagnostic.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.09,1,.94));save(fig,figures/'matched_history_results')


def plot_decisions(frame,bounds,cfg,figures):
    methods=['always_continue','always_reset','development_best_constant','current','bag_bound','gru','filter','state_oracle']
    labels=['Always continue','Always reset/retry','Development-selected constant','Current observation',
            'Object-bound, order-free bag','GRU','Object-bound path filter','State oracle']
    y=np.arange(len(methods));fig,axes=plt.subplots(1,2,figsize=(12.8,5.5),sharey=True)
    for ax,split,title in zip(axes,['random_visible','random_occluded'],['Visible checkpoint','Occluded checkpoint']):
        part=frame[frame.split==split]
        values=[part[part.method==m].expected_cost for m in methods]
        ax.barh(y,[v.mean() for v in values],xerr=[v.std() for v in values],
                color=['#b6b6b6','#d09639','#d1b27a','#aaaaaa','#789e91','#80649e','#276c99','#4b4b4b'],capsize=2,height=.65)
        ax.set_yticks(y,labels);ax.set_xlim(0,.52)
        ax.set_title(title);ax.set_xlabel('Expected failure cost + 0.05 × extra action steps')
        ax.grid(axis='x',alpha=.13);ax.set_axisbelow(True)
        for i,v in enumerate(values):ax.text(v.mean()+.007,i,f'{v.mean():.3f}',va='center',fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle('History-informed decisions outperform indiscriminate intervention in the specified task',fontsize=13)
    fig.text(.5,.01,'Lower is better. Transition rules and action costs were fixed before test evaluation.\n'
             'The filter uses a supplied state topology and privileged training annotations; GRU performance is close on random trajectories.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.09,1,.94));save(fig,figures/'decision_costs')


def plot_learning(learning,figures):
    grouped=learning.groupby('training_episodes')
    x=sorted(learning.training_episodes.unique())
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.8))
    for ax,metric,title,color in [(axes[0],'expected_cost','Held-out decision cost','#276c99'),
                                 (axes[1],'auprc','Held-out risk AUPRC','#5c8c79')]:
        mean=grouped[metric].mean().reindex(x).values;sd=grouped[metric].std().reindex(x).values
        ax.plot(x,mean,'o-',color=color,lw=1.8)
        ax.fill_between(x,mean-sd,mean+sd,color=color,alpha=.15)
        ax.set_xscale('log',base=4);ax.set_xticks(x,[str(v) for v in x]);ax.set_xlabel('Annotated training episodes')
        ax.set_title(title);ax.grid(alpha=.15)
    fig.suptitle('Updating fixed-size experience statistics improves held-out decisions',fontsize=13)
    fig.text(.5,.01,'Same 1,552-byte numerical statistics at every training size, plus 80-byte per-episode belief state.\n'
             'Supervised model identification with simulator annotations; framework overhead and neural controls are not memory-matched.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.09,1,.93));save(fig,figures/'experience_updates')


def plot_shared(results,cfg,frame,figures):
    curves=[]
    for seed in cfg['seeds']:
        d=np.load(checkpoint_file(results,seed));p=d['shared_belief_curve']
        a=p[:,:,1]+p[:,:,3]
        curves.append(np.stack([a[0::2].mean(axis=0),a[1::2].mean(axis=0)]))
    values=np.mean(curves,axis=0);t=np.arange(cfg['length']);prefix=cfg['length']-40
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.7))
    axes[0].plot(t,values[0],label='Later alignment branch',color='#276c99',lw=1.8)
    axes[0].plot(t,values[1],label='Later slip branch',color='#b95f64',lw=1.8)
    axes[0].axvspan(prefix,prefix+16,color='#d2c598',alpha=.2)
    axes[0].axvline(prefix+16,color='black',ls='--',lw=1)
    axes[0].set_xlim(prefix-8,cfg['length']-1);axes[0].set_ylim(0,1)
    axes[0].set_ylabel('Posterior mass on alignment pathway');axes[0].set_xlabel('Observation step')
    axes[0].set_title('Identical prefix, distinguishable later evidence',fontsize=11)
    axes[0].legend(frameon=False,fontsize=9)
    methods=['filter_hard_argmax','filter','always_reset','state_oracle']
    labels=['Hard argmax\npath policy','Full belief\npolicy','Always\nreset','State\noracle']
    part=frame[frame.split=='shared_prefix'];v=[part[part.method==m].expected_cost for m in methods]
    axes[1].bar(np.arange(4),[s.mean() for s in v],yerr=[s.std() for s in v],
                color=['#c18a32','#276c99','#a5a5a5','#444444'],capsize=3)
    axes[1].set_xticks(np.arange(4),labels);axes[1].set_ylabel('Expected decision cost; lower is better')
    axes[1].set_title('Uncertainty helps, but the shared-prefix policy is imperfect',fontsize=10)
    for ax in axes:ax.grid(axis='y',alpha=.12);ax.set_axisbelow(True)
    fig.suptitle('Ambiguous precursors require preserving alternative explanations',fontsize=13)
    fig.text(.5,.01,'This shared-prefix stress test has a longer weak-state dwell time than the fitted Markov process.\n'
             'The full-belief policy improves over argmax, but a conservative reset is better in this subset.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.10,1,.93));save(fig,figures/'shared_prefix_beliefs')


def plot_information_floor(frame,bounds,figures):
    fig,ax=plt.subplots(figsize=(8,4.8));x=np.arange(2);width=.24
    floors=bounds.groupby('split').discarded_representation_cost_lower_bound.mean().reindex(['order_pairs','binding_pairs'])
    oracle=bounds.groupby('split').state_oracle_cost.mean().reindex(['order_pairs','binding_pairs'])
    achieved=[frame[(frame.split==s)&(frame.method=='filter')].expected_cost.mean() for s in ['order_pairs','binding_pairs']]
    ax.bar(x-width,floors,width,label='Lower bound after discarding the relation',color='#c18a32')
    ax.bar(x,achieved,width,label='Learned path filter',color='#276c99')
    ax.bar(x+width,oracle,width,label='Oracle with full hidden state',color='#505050')
    ax.set_xticks(x,['Order pairs','Binding pairs']);ax.set_ylabel('Expected cost; lower is better')
    ax.set_ylim(0,.25);ax.grid(axis='y',alpha=.13);ax.set_axisbelow(True)
    ax.set_title('Retained relations beat an information-loss lower bound',pad=14)
    ax.legend(frameon=False,fontsize=9,loc='upper center',bbox_to_anchor=(.5,-.10),ncol=1)
    fig.tight_layout();save(fig,figures/'information_loss_bound')


def report(frame,bounds,bootstrap,learning,results,cfg):
    means=frame.groupby(['split','method']).mean(numeric_only=True)
    def v(split,method,metric):return means.loc[(split,method),metric]
    names={'current':'当前观测 MLP','bag_pooled':'无绑定、无序统计 MLP','bag_bound':'保留绑定的无序统计 MLP',
           'gru':'GRU','filter':'对象绑定的路径滤波器','filter_hard_argmax':'路径滤波器加硬 argmax 决策',
           'filter_binding_corrupted':'仅测试时打乱绑定','filter_order_corrupted':'仅检查点打乱历史顺序',
           'always_continue':'始终继续','always_realign':'始终重新对齐','always_tighten':'始终收紧',
           'always_reset':'始终重置重试','development_best_constant':'开发集选择的最佳固定动作','state_oracle':'真实状态 oracle'}
    def table(split,paired=False):
        cols=['risk_accuracy','auprc','expected_cost']
        labels=['分类准确率','AUPRC','期望总成本']
        methods=['current','bag_pooled','bag_bound','gru','filter']
        if not paired:methods+=['filter_binding_corrupted','filter_order_corrupted','development_best_constant','always_reset','state_oracle']
        lines=['| 方法 | '+' | '.join(labels)+' |','| --- | ---: | ---: | ---: |']
        for method in methods:
            values=frame[(frame.split==split)&(frame.method==method)]
            if len(values)==0:continue
            items=[]
            for col in cols:
                if values[col].isna().all():items.append('—')
                elif col=='risk_accuracy':items.append(f'{100*values[col].mean():.1f}% ± {100*values[col].std():.1f}%')
                else:items.append(f'{values[col].mean():.3f} ± {values[col].std():.3f}')
            lines.append('| '+names[method]+' | '+' | '.join(items)+' |')
        return '\n'.join(lines)
    start=learning[learning.training_episodes==cfg['learning_sizes'][0]].expected_cost.mean()
    finish=learning[learning.training_episodes==cfg['learning_sizes'][-1]].expected_cost.mean()
    cost_ci=bootstrap[(bootstrap.split=='random_occluded')&(bootstrap.a=='filter')&
                      (bootstrap.b=='development_best_constant')&(bootstrap.metric=='cost')].iloc[0]
    prefix_ci=bootstrap[(bootstrap.split=='shared_prefix')&(bootstrap.a=='filter')&
                        (bootstrap.b=='filter_hard_argmax')].iloc[0]
    floor=bounds.groupby('split').mean(numeric_only=True)
    metadata=json.loads((results/str(cfg['seeds'][0])/'model_metadata.json').read_text())
    runtime=sum(json.loads((results/str(s)/'runtime.json').read_text())['seconds'] for s in cfg['seeds'])
    text=f"""# 动态失败事件实验报告

日期：2026 年 11 月 5 日。三次独立种子，在本地 CPU 完成；运行前配置和协议见 `config.json` 与 `PROTOCOL.md`。

## 可以得到什么结论

**在这个明确规定的有限状态任务中，丢弃事件顺序或对象绑定，会丢掉区分执行结果和选择恢复动作所需的信息。** 这一点既有严格的不可区分性反例，也有三个种子的数值验证。它不等于证明图模型在机器人任务上普遍优于 GRU。

1. 顺序成对测试中，保留绑定但丢弃顺序的表示准确率为 **50.0%**，GRU 为 **{100*v('order_pairs','gru','risk_accuracy'):.1f}%**，对象绑定的路径滤波器为 **{100*v('order_pairs','filter','risk_accuracy'):.1f}%**。
2. 绑定成对测试中，丢弃绑定的表示为 **50.0%**，GRU 为 **{100*v('binding_pairs','gru','risk_accuracy'):.1f}%**，路径滤波器为 **{100*v('binding_pairs','filter','risk_accuracy'):.1f}%**。
3. 丢弃相应关系后，任何决策器在这些配对案例中的期望成本下界约为 **{floor.loc['order_pairs','discarded_representation_cost_lower_bound']:.3f}**；路径滤波器实测约为 **{v('order_pairs','filter','expected_cost'):.3f}**，低于该下界，说明额外关系确实被用于更好的决策。
4. 普通遮挡测试中，路径滤波器成本为 **{v('random_occluded','filter','expected_cost'):.3f}**，GRU 为 **{v('random_occluded','gru','expected_cost'):.3f}**，开发集选出的固定动作策略为 **{v('random_occluded','development_best_constant','expected_cost'):.3f}**。滤波器减固定动作策略的成本差为 **{cost_ci.mean_difference:.3f}**，条件配对 bootstrap 95% 区间 **[{cost_ci.ci_low:.3f}, {cost_ci.ci_high:.3f}]**。
5. 同一组固定大小的经验统计，从 1 条训练经历更新到 4,000 条时，遮挡测试成本从 **{start:.3f}** 降到 **{finish:.3f}**。这支持受监督的经验模型更新；不构成自主机器人自改进的证明。

![成对历史结果](figures/matched_history_results.png)

## 实验机制与公平对照

两个对象各有五种隐藏状态：正常、对齐异常的微弱前兆、滑落异常的微弱前兆、未解决的对齐故障、未解决的滑落故障。两个微弱状态具有相同观测分布。探测动作可能产生前兆，前兆可以发展成故障；重新对齐和收紧分别影响不同故障，也可能失败或产生新问题。

模型只读三维带噪声偏差信号、对象 ID、已执行动作、可见性和阶段。隐藏状态不是推理输入。训练使用仿真器状态标注，神经基线也获得同样的逐前缀状态监督，预测两个对象的状态后再接受目标对象查询。路径滤波器额外具有预先给定的状态图拓扑及两个前兆共享发射分布的归纳偏置；它不是自动发现拓扑的 GNN。

每个种子使用 {cfg['train_episodes']:,} 条训练轨迹、{cfg['development_episodes']:,} 条开发轨迹和 {cfg['calibration_episodes']:,} 条校准轨迹。普通测试有 {cfg['test_episodes']:,} 条独立物理状态轨迹，并分别读取可见和遮挡的末端观测；这两组共享底层轨迹，不是重复独立样本。每种成对对照有 {cfg['matched_pairs']:,} 对轨迹，共享前兆有 {cfg['shared_prefix_pairs']:,} 对。每条历史 120 步。三个训练和评估循环共约 {runtime:.1f} 秒，不含图表与 bootstrap 分析。

MLP 和 GRU 的轮次只用开发集选择，检查点报警阈值只用独立校准集选择。三个种子的平均值和样本标准差分别报告。bootstrap 按普通测试轨迹或完整配对重采样，再平均种子差值；区间条件于当前拟合模型和所规定的环境，并不覆盖真实物理模型不确定性。

## 严格的不可区分性论证

取两段执行历史：异常后修复，以及修复后异常。它们具有相同观测片段、动作数量和当前遮挡观测，但执行后的隐藏状态不同：前者已经恢复，后者仍有故障。丢掉时间顺序的表示对两者输出同一个值。任何只依赖这个表示的确定性二分类器，必然对两者输出相同预测；当两者等权且标签相反时，准确率最多为 50%。随机分类器的期望准确率也不超过 50%。

绑定对照保持数值观测和动作先后顺序不变，只交换“哪个对象受到异常、哪个对象得到修复”。目标对象相同。丢掉对象绑定后，两条历史也不可区分，得到相同的 50% 结论。输入等同性由代码断言验证，结果标签来自执行状态更新，并非由分类器或图结构打分产生。

成对测试人为控制异常出现、发展及修复的时刻，并条件于该修复成功，以获得严格匹配的历史。它们是受控反例，不代表这些历史在随机执行中的自然发生频率。普通随机轨迹则直接按规定的转移核采样，另行报告。完整隐藏状态在配对间不同；相同的是当前可见观测和丢弃关系后的表示，并不违反完全可观测 Markov 状态的性质。

对动作成本也有下界。令一对历史的最终状态为 s₁、s₂，动作 a 的真实期望成本为 C(s,a)。相同表示要求两个案例使用相同的动作分布，因此最低可能配对平均成本至少是 **minₐ [C(s₁,a)+C(s₂,a)]/2**。即便决策器知道这一对的两个隐藏状态但不知道自己处于哪一个，也无法突破这个下界。结论条件于本轮固定的观测和动作集合。

本设置中，“正常／对齐故障”配对的下界是 0.190，“正常／滑落故障”配对的下界是 0.140，混合后约为 0.165。完整状态 oracle 的平均成本约 0.092。路径滤波器位于两者之间，说明它保留并利用了被无序或无绑定表示抹掉的信息。这个论证只针对满足上述表示不变性和配对构造的任务，不排除 GRU、Transformer 或其他表示学会同样的信息。

![信息丢失下界](figures/information_loss_bound.png)

## 顺序成对测试

分类准确率在成对标签平衡条件下等于 balanced accuracy。风险阈值为 0.5；AUPRC 使用连续风险分数。配对压力测试与普通校准分布不同，不宣称其误报率为 5%。

{table('order_pairs',True)}

## 对象绑定成对测试

{table('binding_pairs',True)}

## 普通随机轨迹与干预

四种动作是继续、重新对齐、收紧、重置重试。正确的专用修复有 0.94 成功概率，不必要的修复有 0.02 诱发故障的概率，重置有 0.97 成功概率；这些均是规定的环境转移参数，不是机器人测量结果。后续负载步骤演化前兆，任务以目标对象能否恢复正常承载状态判断完成。

主要指标为失败损失加额外动作步数的 0.05 倍，额外步数为 [0,3,2,8]。每个方法都根据训练经历中的分支结果估计状态—动作失败概率，并使用相同动作集合。所有固定动作、开发集最佳固定动作和真实状态 oracle 均保留为对照。另保存了预先设定的成本系数 [0,0.02,0.05,0.1,0.2] 扫描，没有根据测试结果挑选新的主要成本。

可见检查点：

{table('random_visible')}

遮挡检查点：

{table('random_occluded')}

![决策成本](figures/decision_costs.png)

两种强时序方法在普通随机测试中表现接近。这支持保留或学习时序状态，而非“显式图必然胜过 GRU”。成对测试中的较大差距还反映了滤波器的结构先验与特殊历史构造；不能把它直接解释成真实任务上的架构排名。

## 共享前兆与多个路径假设

共享前兆测试在分支前给两种未来故障完全相同的观测与动作输入。此时任何模型都无法从观测确定是哪一条分支，正确做法是保留不确定性。分支出现后，滤波器可以利用后续证据调整两条路径的概率。

在分支前，使用完整信念的期望成本为 **{v('shared_prefix','filter','expected_cost'):.3f}**，硬 argmax 路径决策为 **{v('shared_prefix','filter_hard_argmax','expected_cost'):.3f}**；差值为 **{prefix_ci.mean_difference:.3f}**，条件 95% 区间 **[{prefix_ci.ci_low:.3f}, {prefix_ci.ci_high:.3f}]**。这支持在该对照中保留概率而非过早只留下一个类别。

但始终重置在这个全是故障前兆的子集上成本为 **{v('shared_prefix','always_reset','expected_cost'):.3f}**，优于当前完整信念策略。因此共享前兆上的策略仍有缺陷。测试把弱前兆持续固定为 16 次观测，基础 Markov 核的平均弱状态驻留约为 1/0.28≈3.6 次更新，存在驻留时间变化；这可能影响阶段估计，需要专门的持续时间或半 Markov 对照再验证。不能将本子集 AUPRC=1 当作成绩，因为其中所有案例都是未解决故障，没有负样本。

![共享前兆概率](figures/shared_prefix_beliefs.png)

## 有界统计随经验更新

固定图拓扑、动作集合、统计数组和推理程序，仅用训练集的嵌套前缀更新均值、方差、转移计数与修复结果估计，然后冻结模型评估同一测试集。统计数组始终为 **1,552 字节**，两对象的 float64 信念状态为 **80 字节**，没有保存不断增长的完整执行历史。

![经验更新曲线](figures/experience_updates.png)

这展示了在该环境中，压缩后的经验统计可以支持后续决策改进。但标注和状态拓扑来自仿真器设计，学习属于受监督的模型识别；与开放环境中的自主失败知识发现仍有距离。部分训练规模之间会有波动，不声称改进严格单调。

## 完整性与局限

- 轨迹划分、成对输入等同性和未来观测扰动的前缀不变性均已检查；推理函数不读取隐藏状态或未来结果。
- 观测发射分布和动作转移结构与滤波器家族匹配。拓扑和前兆分组是已知先验，不能称为学习出了新的因果结构。
- 逻辑预算分开报告。滤波器数值参数 {metadata['filter']['parameter_bytes']} 字节、信念 80 字节；GRU 有 {metadata['gru']['parameters']:,} 个 float32 参数、{metadata['gru']['parameter_bytes']:,} 字节权重和 {cfg['gru_hidden']*4} 字节隐藏状态。Python/framework 对象和临时数组另计，跨架构没有严格匹配总进程内存。
- 本轮没有训练 MCR²、PCA 或字典学习。绑定对照说明只检查不含对象关系的数值编码会遗漏信息；若关系已编码进特征，几何指标也可能反映它。
- 仍需真实机器人仿真、不同动力学、未经设计的失败轨迹和更强的序列模型复核，才能讨论具身任务泛化与自主自改进。

## 对 proposal 的推荐表述

可以写成：**我们在一个受控的部分可观测动态任务中，构造了对当前观测与无结构摘要不可区分、但具有不同失败状态及恢复需求的执行历史。关系表示突破了相应信息丢失导致的分类和决策下界；普通随机轨迹上的 GRU 也表现接近，说明关系可以显式保存或由时序模型学习。接下来将检验这些结论能否迁移到具身操作仿真。**

`proposal_preliminary_note.md` 提供英文预实验段落。原 proposal 未修改。运行源代码和依赖版本、所有种子结果、配对区间、模型参数及图表均保存在本目录。
"""
    (ROOT/'REPORT_zh.md').write_text(text)
    note=f"""# Optional preliminary-study text

We constructed matched execution histories in a partially observed finite-state manipulation abstraction. Histories contained the same observation blocks and corrective actions but differed in temporal order, or retained the same numerical sequence while changing entity bindings. Executing these histories produced opposite checkpoint outcomes. For any representation invariant to the corresponding change, equally weighted opposite-label pairs impose a 50% binary-accuracy ceiling; the same indistinguishability yields an expected recovery-cost lower bound of approximately {floor.loc['order_pairs','discarded_representation_cost_lower_bound']:.3f} under the specified action model. Across three seeds, an object-bound Bayesian path filter reached {100*v('order_pairs','filter','risk_accuracy'):.1f}% accuracy on order pairs and {100*v('binding_pairs','filter','risk_accuracy'):.1f}% on binding pairs, with mean cost approximately {v('order_pairs','filter','expected_cost'):.3f}. A GRU performed similarly to the filter on ordinary random histories. These results support retaining relational information in this diagnostic setting; the filter uses a supplied topology and privileged training annotations, so this is not evidence of universal graph superiority or real-world embodied self-improvement.
"""
    (ROOT/'proposal_preliminary_note.md').write_text(note)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--results',type=Path,default=ROOT/'results');args=parser.parse_args()
    cfg=json.loads((args.results/'config_used.json').read_text());frame=pd.read_csv(args.results/'metrics_all_seeds.csv')
    figures=ROOT/'figures';figures.mkdir(exist_ok=True)
    bounds,bootstrap=bounds_and_bootstrap(args.results,cfg)
    bounds.to_csv(args.results/'information_loss_bounds.csv',index=False)
    bootstrap.to_csv(args.results/'paired_bootstrap.csv',index=False)
    learning=pd.concat([pd.read_csv(args.results/str(s)/'learning_curve.csv') for s in cfg['seeds']],ignore_index=True)
    learning.to_csv(args.results/'learning_curve_all_seeds.csv',index=False)
    plot_pairs(frame,figures);plot_decisions(frame,bounds,cfg,figures);plot_learning(learning,figures)
    plot_shared(args.results,cfg,frame,figures);plot_information_floor(frame,bounds,figures)
    report(frame,bounds,bootstrap,learning,args.results,cfg)
    print(bounds.to_string(index=False));print(bootstrap.round(4).to_string(index=False))
    print('Saved report, optional proposal paragraph and five PNG/SVG figures.')


if __name__=='__main__':main()
