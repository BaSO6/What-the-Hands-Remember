"""Package decisions, eligibility checks and one-edit budget diagnostics for audit."""
from deployment_audit_v3 import *
from observable_candidate_runner_v3 import public_menu,eligible,schedule
import collections, inspect, zipfile, datetime, math, os
def main():
    d=ROOT/'interim';methods=list(csv.DictReader((d/'MODEL_COMPARISON_BY_TASK.csv').open()))
    audit=json.loads((d/'PROGRESS.json').read_text())
    grid=json.loads((OLD/'terminal_d1_fixed6/PROGRESS.json').read_text())
    plan=json.loads((ROOT/'COHORT_PLAN_V3.json').read_text())
    assert len(plan['pilot'])==len({(c['task'],c['init']) for c in plan['pilot']})==16
    assert len(set(c['task'] for c in plan['pilot']))==10
    tests=[]
    for t in range(25):
        assert eligible(t,'short')==(t in (8,12,20)) and eligible(t,'terminal')==(t in (12,20))
    a=np.array([.98,-.2,.7,.1,0.,0.,1.])
    for v in ('x','y','z'):
        pos=public_menu(a,'+'+v,.5)[0];neg=public_menu(a,'-'+v,.5)[0]
        assert np.allclose(pos,-neg) and abs(np.linalg.norm(pos)-.01)<1e-12
    assert not public_menu(np.array([1.,0,0,0,0,0,0]),'+z',1)[1]
    assert set(inspect.signature(public_menu).parameters)=={'nominal','key','fraction'}
    for c in plan['pilot']:
        for t in (8,12,20):
            s=schedule('short',c['seed']+t);assert len(s)==27 and sum(k=='noop' for k,_,_,_ in s)==3
        s=schedule('terminal',c['seed']+12)
        assert len(s)==32 and all(sum(k=='noop' and h==j for k,f,h,i in s)==2 for j in (0,1,3,6))
    per=list(csv.DictReader((d/'SELECTOR_PER_WORLD.csv').open()));ranks=list(csv.DictReader((d/'candidate_ranks.csv').open()))
    # Evaluate fixed thresholds for diagnostics; never select the best point on the outer data.
    budget=[];oracle=[];counts=list(csv.DictReader((d/'candidates.csv').open()))
    truth={(r['world'],r['cut'],r['arm']):r for r in counts}
    for m in ('M1','M2','M4','M6'):
        by=collections.defaultdict(lambda:collections.defaultdict(list))
        for r in ranks:
            if r['method']==m:by[r['world']][int(r['cut'])].append(r)
        for th in (0.,.025,.1,.25,2.):
            choices=[]
            for w,clocks in by.items():
                for t,rs in sorted(clocks.items()):
                    candidates=[r for r in rs if truth[w,r['cut'],r['arm']]['zero']=='0']
                    if not candidates:continue
                    best=sorted(candidates,key=lambda r:(-float(r['estimate']),r['arm']))[0]
                    if float(best['estimate'])>th:
                        choices.append(int(truth[w,best['cut'],best['arm']]['gain']));break
            budget.append(dict(method=m,threshold=th,worlds=len(by),edits=len(choices),R=choices.count(1),H=choices.count(-1),net=sum(choices)))
    table(d/'fixed_threshold_budget_curve.csv',budget)
    check={k:digest(Path(k))==v for k,v in json.loads((ROOT/'SOURCE_AND_CODE_MANIFEST.json').read_text()).items()}
    assert all(check.values())
    now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
    atomic_json(ROOT/'PROGRESS.json',dict(time_Asia_Shanghai=now,original_D1=grid,offline_analysis_snapshot=audit,pilot_short_collected=len(list((ROOT/'short').glob('*/short/cut*/branch_*.json.gz'))),pilot_terminal_collected=len(list((ROOT/'terminal').glob('*/terminal/cut*/branch_*.json.gz'))),queue=json.loads((ROOT/'GPU_QUEUE_STATUS.json').read_text()),real_online_worlds=0,online_R=None,online_H=None,hashes_verified=len(check),engineering_hold='Passed real CPU physics with recorded release command. GPU policy smoke queued.',menu_and_clock_checks=True,blind_hold_present=(V21/'audit/BLIND_HOLD.json').exists()))
    allm={r['method']:r for r in methods if r['by']=='all'}
    lines=[f'开发诊断快照 {now}',f'旧矩阵进度 {grid["paired_checkpoints"]}/128；本次离线比较用 {audit["worlds"]} 个完整世界的 {audit["candidates"]} 个候选。旧真值菜单、离线时刻、最多一次干预。','模型  干预世界  R  H  R-H  R-2H  相对同基底直接价值的配对净差']
    labels=['直接拼接','同基底直接价值','非线性直接价值','线性一步响应','奇偶累计响应','打乱累计响应监督','非线性直接价值+辅助损失','仿真响应教师']
    for m,label in zip(['M0','M1','M2','M3','M4','M5','M6','T'],labels):
        r=allm[m];lines.append('  '.join([label]+[str(r[k]) for k in ['edit','R','H','net','utility','paired_net_minus_M1']]))
    lines.extend(['H1 的跨半径与新方向预测等待 pilot 的真实响应。单一半径不能区分平方范数和非零扰动指标。','H2 的可执行交回协议已经用真实控制器检查。终局增益与交互等待保持时长 0/1/3/6 的同状态配对。','H3 在本次旧矩阵离线诊断中未获正增益支持。最强直接价值对照必须保留。方法共用一次干预上限，实际干预率不同。','独立在线 R/H 和配对差值待测。400 世界盲测封存。','训练成本和控制时间见 interim/PROGRESS.json 与 branches.csv；旧记录未含全部初次查询时间，无法由这些值还原独占 GPU 小时。','GPU 队列先等待原持续时间消融，再跑排除工程世界。在 smoke 通过后才进入 16 世界短分支和终局分支。','独立验证主比较为响应方法对原 VLA 及最强同预算直接价值。用 pilot 的逐世界不一致率、逐任务方差和预定 5pp 差值规划；在查看新验证结局前另行冻结 N、模型、阈值、方法顺序和任务聚类区间。'])
    (ROOT/'ICLR_DECISION_REPORT_ZH.txt').write_text('\n'.join(lines)+'\n')
    table(ROOT/'NOVELTY_MATRIX.csv',[
        dict(method='CereVLA',scope='frozen residual governance and consequence prediction',primary_source='https://arxiv.org/abs/2609.27468',project_comparison='supervision from re-queried policy on post-edit observations',reproduced=False),
        dict(method='ForkCast',scope='candidate-conditioned latent prediction and progress ranking',primary_source='https://arxiv.org/abs/2610.18650',project_comparison='explicit response versus direct joint terminal value',reproduced=False),
        dict(method='VLA-Corrector',scope='interrupt stale action chunk and replan',primary_source='https://zju-omniai.github.io/vla-corrector/',project_comparison='pulse crossed with measured-pose control handoff',reproduced=False),
        dict(method='RESCUE',scope='counterfactual recoverability and alarm cost',primary_source='https://arxiv.org/abs/2610.13516',project_comparison='prospective joint intervention value',reproduced=False)])
    tag='gct_response_handoff_v3_interim_20261122.zip';files=[p for p in ROOT.iterdir() if p.is_file() and p.suffix in ('.py','.sh','.csv','.json','.txt','.log')]+list(d.glob('*'))
    with zipfile.ZipFile(ROOT/tag,'w',zipfile.ZIP_DEFLATED) as z:
        manifest={}
        for p in sorted(files):
            if p.name.endswith('_pid.txt'):continue
            data=p.read_bytes();n=str(p.relative_to(ROOT));manifest[n]=hashlib.sha256(data).hexdigest();z.writestr(n,data)
        z.writestr('PACKAGE_SHA256.json',json.dumps(manifest,indent=2))
    print(tag,digest(ROOT/tag),len(manifest))
if __name__=='__main__':main()
