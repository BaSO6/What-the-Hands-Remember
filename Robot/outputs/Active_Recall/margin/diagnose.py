"""Post hoc check of the prespecified noise amplification over all channel subsets."""
from margin import *
def run(verify,nominal):
    pred=data();truth=np.load(SRC)[64:]>0
    designs=json.loads((ROOT/'design.json').read_text())
    theory=json.loads((ROOT/'gaussian.json').read_text())
    rec={}
    for k in (3,4):
        ideal=np.stack([[.5+.5*math.erf(40*d['r']/(math.sqrt(2)*SD))for d in designs[f'ols_{k}_{j}']['scores']]for j in range(3)],axis=1)
        if not nominal: ideal=np.stack([theory[f'ols_{k}_{j}']for j in range(3)],axis=1)
        by_est={}
        for panel in ['matched','drift']:
            for est in ['ols','ridge']:
                acc=np.mean(pred[panel,est,k,'random']==truth[None],axis=(1,2))
                x=ideal.reshape(-1);y=acc.reshape(-1)
                by_est[f'{panel}_{est}']={'mae_pp':round(float(np.mean(abs(x-y)))*100,4),'pearson':round(float(np.corrcoef(x,y)[1,0]),6),
                  'mean_direction_accuracy_pct':round(float(y.mean())*100,4)}
        rec[k]=dict(n=len(x),mean_prediction_pct=round(float(x.mean())*100,4),checks=by_est)
    putj(ROOT/('nominal.json'if nominal else 'diagnostic.json'),rec,verify)
    print(rec)
if __name__=='__main__':
    for n in [True,False]:run('--verify'in sys.argv,n)
