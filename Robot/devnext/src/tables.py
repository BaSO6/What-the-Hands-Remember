import pandas as pd, numpy as np
from pathlib import Path
def aggregate(root):
    for name,kind in [('history','model'),('projection','method'),('ablation','variant'),('transfer','variant')]:
        folder=root/name
        df=pd.read_csv(folder/'metrics.csv')
        if name=='history':df['rank']=0
        if name in ['ablation','transfer']:df.loc[df.variant.str.startswith('random'),'variant']='random'
        cols=['base','success','rate','R','H','delta','U','act','regret','pair_macro','pair_acc']
        keys=['scope','menu',kind,'rank']
        seed=df.groupby(keys+['seed'],as_index=False)[cols].mean()
        seed.to_csv(folder/'by_seed.csv',index=False)
        avg=seed[seed.seed!='ensemble'].groupby(keys)[cols].mean().reset_index()
        avg.to_csv(folder/'averages.csv',index=False)
        print(name)
        q=avg.query('scope=="all" and menu=="full"')
        print(q.pivot(index=kind,columns='rank',values='U').round(2).to_string())
        if name!='history':
            print(q.query('rank==4 or '+kind+'=="Full"').round(3).to_string(index=False))
            print(avg.query('scope=="no02" and menu=="full" and (rank==4 or '+kind+'=="Full")').round(3).to_string(index=False))
            print(seed.query('scope=="all" and menu=="full" and rank==4').pivot(index=kind,columns='seed',values='U').round(2))
        else:print(avg.round(3).to_string(index=False))
    e=pd.read_csv(root/'ablation/energy.csv').groupby(['scope','method','rank'])[['train_fraction','test_fraction']].mean().reset_index()
    e.to_csv(root/'ablation/energy_mean.csv',index=False);print(e.query('scope=="all"').round(4))
if __name__=='__main__':aggregate(Path('results'))
