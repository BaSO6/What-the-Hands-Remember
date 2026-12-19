from bank import *
from styles import *
def cost(m):
    home=Path('results')
    out=[]
    for run in ['','confirm','roles']:
        for path in sorted((home/run/m).glob('*.jsonl')):
            rr=list(map(json.loads,path.read_text().splitlines()))
            out.append(dict(model=m,phase=run or 'initial',file=path.stem,calls=len(rr),tokens=sum(r['ntok']for r in rr),
                         seconds=round(sum(r['sec_per_item']for r in rr),2)))
    return out
if __name__=='__main__':
    import csv
    data=cost('gemma')+cost('qwen')
    with open('results/compute.csv','w')as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    for m in ('gemma','qwen'):
        print(m,{k:round(sum(row[k]for row in data if row['model']==m),2)for k in ['calls','tokens','seconds']})
