"""Isolated manual experiments; never writes into existing campaign results."""
import argparse,json,copy,re
from pathlib import Path

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest='command',required=True)
    r=sub.add_parser('rollout',help='Execute tasks with base policy or saved student')
    r.add_argument('--run',required=True);r.add_argument('--tasks',default='T01')
    r.add_argument('--initial-states',default='30');r.add_argument('--steps',type=int,default=300)
    r.add_argument('--prompt',choices=['single','catalog'],default='single')
    r.add_argument('--instruction',help='Custom instruction; use with a single task')
    r.add_argument('--weights',type=Path);r.add_argument('--sample',action='store_true')
    t=sub.add_parser('train',help='Train one adapter using existing T01 generated data')
    t.add_argument('--run',required=True);t.add_argument('--source-dir',type=Path,required=True)
    t.add_argument('--anchor-dir',type=Path,required=True)
    t.add_argument('--objective',choices=['rl','sft'],required=True)
    t.add_argument('--locus',choices=['head','llm'],required=True)
    t.add_argument('--prompt',choices=['single','catalog'],default='single')
    t.add_argument('--steps',type=int,default=64);t.add_argument('--lr',type=float,default=1e-4)
    a=ap.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',a.run):ap.error('--run must contain letters, digits, _ or - only')
    if a.steps<1:ap.error('--steps must be positive')
    if a.command=='rollout' and a.weights and not a.weights.is_file():ap.error('Weights file does not exist')
    from core import Policy,CONF,ROOT,HERE,OUT,run_episodes,seed_all,write_json
    import core
    destination=ROOT/'manual_runs'/a.run
    if destination.exists():ap.error('Run already exists; use a fresh --run name')
    if a.command=='rollout':
        ids=a.tasks.split(',');byid={t['id']:t for t in CONF['tasks']}
        if not all(t in byid for t in ids):ap.error('Unknown task ID; see TASKS_zh.md')
        if a.instruction and len(ids)!=1:ap.error('--instruction requires one task')
        initial=[int(i) for i in a.initial_states.split(',')]
        if not all(i>=0 for i in initial):ap.error('Initial state IDs must be nonnegative')
        tasklist=[byid[i] for i in ids]
    else:
        if not a.source_dir.is_dir() or not a.anchor_dir.is_dir():ap.error('Source/anchor directory missing')
        sources=list(a.source_dir.glob('T*/result.json'))
        if not sources:ap.error('No completed source episodes')
        rows=[json.loads(f.read_text()) for f in sources]
        if any(r['task']['id']!='T01' for r in rows):ap.error('This training implementation requires T01-only source episodes')
        for task in CONF['tasks']:
            ep=a.anchor_dir/f"{task['id']}_i020"
            if not (ep/'observation_0020.npz').exists() and not (ep/'observation_0000.npz').exists():ap.error('Missing baseline anchor for '+task['id'])
        if any(not __import__('numpy').load(f.parent/'trajectory.npz').__contains__('images') for f in sources):ap.error('Source needs per-step images; use manual rollout')
    destination.mkdir(parents=True)
    manifest={'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},'reference_config':copy.deepcopy(CONF),'scope':'new manual run, existing campaign data unchanged'}
    write_json(destination/'run.json',manifest);seed_all(CONF['seed'])
    p=Policy()
    if a.command=='rollout':
        if a.weights:p.load(a.weights.resolve())
        CONF['max_steps']=a.steps
        if a.instruction:core.instruction=lambda task,mode:a.instruction
        for task in tasklist:
            for init in initial:run_episodes(p,[(task,init)],destination/'episodes',prompt=a.prompt,sample=a.sample,keep_images=True)
    else:
        import train_eval as tr
        tr.OUT=destination
        (destination/'source').symlink_to(a.source_dir.resolve(),target_is_directory=True)
        (destination/'eval').mkdir();(destination/'eval'/'base_single').symlink_to(a.anchor_dir.resolve(),target_is_directory=True)
        tr.CONF['training_steps']=a.steps;tr.CONF['lr']=a.lr
        arm={'id':f'{a.objective}_{a.locus}_{a.prompt}','objective':a.objective,'locus':a.locus,'prompt':a.prompt}
        tr.train(p,arm,tr.dataset())
    write_json(destination/'manual_complete.json',{'status':'completed','command':a.command,'interpretation':'rollout completion does not imply task success; inspect result.json'})
    print('SAVED',destination,flush=True)

if __name__=='__main__':main()
