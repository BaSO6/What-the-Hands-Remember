from pathlib import Path
import json,math,hashlib,time
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';C=json.loads((HERE/'config.json').read_text())
def read(p):return json.loads(p.read_text())
def wilson(k,n):
 if not n:return [None,None]
 z=1.96;p=k/n;d=1+z*z/n;m=(p+z*z/(2*n))/d;r=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
 return [m-r,m+r]
def paired_p(w,l):
 n=w+l
 return min(1.,2*sum(math.comb(n,k) for k in range(min(w,l)+1))/2**n) if n else 1.

def main():
 reports={};integrity=[]
 for d in sorted((OUT/'eval').glob('*')):
  if not d.is_dir():continue
  rows=[read(p) for p in sorted(d.glob('T*/result.json'))];lookup={(r['task']['id'],r['init']):r for r in rows}
  reports[d.name]={'count':len(rows),'successes':sum(r['success'] for r in rows),'per_task':{t['id']:{'n':sum(r['task']['id']==t['id'] for r in rows),'successes':sum(r['success'] for r in rows if r['task']['id']==t['id'])} for t in C['tasks']},'lookup':lookup}
 base=reports.get('base_single',{}).get('lookup',{});comparisons={}
 for name,rep in reports.items():
  if name.startswith('base_'):continue
  reference=reports.get('base_catalog',{}).get('lookup',{}) if name.endswith('_catalog') else base
  pairs=[(k,r,reference[k]) for k,r in rep['lookup'].items() if k in reference]
  for label,subset in [('all',pairs),('transfer23',[x for x in pairs if x[0][0]!='T01'])]:
   wins=sum(r['success'] and not b['success'] for _,r,b in subset);losses=sum(b['success'] and not r['success'] for _,r,b in subset)
   comparisons.setdefault(name,{})[label]={'n_pairs':len(subset),'wins':wins,'harms':losses,'delta_success_rate':(wins-losses)/len(subset) if subset else None,'paired_exact_p_exploratory':paired_p(wins,losses)}
  for k,r,b in pairs:
   a=OUT/'eval'/name/f'{k[0]}_i{k[1]:03d}'/'observation_0000.npz';bp=OUT/'eval'/('base_catalog' if name.endswith('_catalog') else 'base_single')/f'{k[0]}_i{k[1]:03d}'/'observation_0000.npz'
   if a.exists() and bp.exists():
    aa=np.load(a);bb=np.load(bp);checks={key:bool(np.array_equal(aa[key],bb[key])) for key in ['image','qpos','qvel','object_positions']}
    integrity.append({'arm':name,'task':k[0],'init':k[1],'checks':checks})
  rep['paired_vs_base']=comparisons[name]
 # Audits raw probabilities, finite arrays, terminal labels and physical traces.
 raw=[]
 for p in sorted((OUT/'eval').glob('*/T*/trajectory.npz')):
  d=np.load(p);rr=read(p.with_name('result.json'));probs=d['valid_probabilities'];err=float(np.max(abs(probs.sum(-1)-1)))
  raw.append({'path':str(p.relative_to(HERE)),'steps':len(probs),'probability_max_sum_error':err,'finite_logits':bool(np.isfinite(d['valid_logits']).all()),'success_agrees':bool(d['success'][-1])==rr['success'],'min_margin':float(d['margin'].min()),'max_margin':float(d['margin'].max()),'min_action_vocab_mass':float(d['valid_probability_mass'].min())})
 for rep in reports.values():rep.pop('lookup',None)
 models={p.parent.name:read(p) for p in (OUT/'models').glob('*/complete.json')}
 diagnostics=[{'arm':p.parent.parent.name,'task':p.parent.name} for p in (OUT/'diagnostics').glob('*/*/complete.json')]
 branches={p.parent.name:read(p) for p in (OUT/'branches').glob('*/complete.json')}
 source=read(OUT/'source'/'complete.json') if (OUT/'source'/'complete.json').exists() else None
 result={'generated_unix':time.time(),'source':source,'models':models,'evaluations':reports,'paired_initial_state_audit':{'pairs':len(integrity),'all_equal':all(all(x['checks'].values()) for x in integrity),'details':integrity},'raw_audit':raw,'diagnostics_completed':diagnostics,'branches':branches,'workers':{str(i):read(OUT/f'worker{i}_status.json') if (OUT/f'worker{i}_status.json').exists() else None for i in [0,1]},'limitations':['single training seed','three initial states per task planned','spatial-finetuned base','SFT imitates failures too','offline RL with fixed source occupancy','mechanistic subset six tasks','not a real robot experiment']}
 (OUT/'SUMMARY.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
 lines=['# 24任务单源迁移：实际结果','',f"更新时间戳：{result['generated_unix']}",'','只将已落盘有效结果计入，未完成不计作失败。','',f'源数据：{source}','', '| 模型与评估提示 | 已完成 | 成功 | 其他23任务：救回/损害 | 配对成功率差 |','|---|---:|---:|---:|---:|']
 for name,r in reports.items():
  x=r.get('paired_vs_base',{}).get('transfer23',{});delta=x.get('delta_success_rate');lines.append(f"| {name} | {r['count']} | {r['successes']} | {x.get('wins','—')}/{x.get('harms','—')} | {delta if delta is not None else '—'} |")
 lines+=['',f"已训练模型：{len(models)}/8；重诊断：{len(diagnostics)}/54；物理分支任务：{len(branches)}/6。",f"配对初始状态检查：{len(integrity)} 对，全部一致：{result['paired_initial_state_audit']['all_equal']}。",'', '主要比较保持相同评估提示。目录条件与单提示条件要分别对照各自基线。不能把条件 KL 或中间量下降直接解释为成功率提升。','', '## 逐任务成功数','', '| 任务 | '+ ' | '.join(reports)+' |','|---|'+'---:|'*len(reports)]
 for t in C['tasks']:
  lines.append('| '+t['id']+' '+t['instruction']+' | '+' | '.join(str(r['per_task'][t['id']]['successes'])+'/'+str(r['per_task'][t['id']]['n']) for r in reports.values())+' |')
 (OUT/'RESULTS_zh.md').write_text('\n'.join(lines))
 print(json.dumps({'source':source,'trained':len(models),'eval_counts':{k:[v['successes'],v['count']] for k,v in reports.items()},'diagnostics':len(diagnostics),'branches':len(branches),'initial_states_equal':result['paired_initial_state_audit']['all_equal']},ensure_ascii=False))
if __name__=='__main__':main()
