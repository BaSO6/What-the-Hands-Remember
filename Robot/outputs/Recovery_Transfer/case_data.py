"""Export physical readouts for all 465 interventions on the original 31 missed targets."""
from pathlib import Path
import csv, json, sys

def export(old):
    data=[]
    for row in csv.DictReader(open('audit/replay31.csv')):
        i,k=int(row['scene']),int(row['slot'])
        d=json.loads((Path(old)/'confirm/private'/f'{i:04}.json').read_text())
        details=sorted((v for v in d['details'] if v['k']==k),key=lambda v:v['a'])
        assert [x['a'] for x in details]==list(range(15))
        assert [x['a'] for x in details if x['success']]==list(map(int,row['successful'].split()))
        tests=list(map(int,row['tried'].split()))
        assert all(not details[j]['success'] for j in tests)
        v=dict(scene=i,slot=k,old=int(row['choice']),new=int(row['new']),tests=tests,
               ok=[int(x['success']) for x in details],
               lift=[round(x['lift'],2) for x in details],
               tilt=[round(x['tilt'],2) for x in details],
               contact=[round(x['force'],3) for x in details])
        assert v['ok'][v['new']]==int(row['rescued'])
        data.append(v)
    assert len(data)==31 and sum(x['ok'][x['new']] for x in data)==15
    Path('audit/branches31.json').write_text(json.dumps(data,separators=(',',':'))+'\n')
if __name__=='__main__':export(sys.argv[1])
