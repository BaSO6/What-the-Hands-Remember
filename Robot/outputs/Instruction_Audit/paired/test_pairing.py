"""Purely mechanical unit tests. No test here is a human submission or an experiment."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv,json,copy,unittest
from review import prepare,check
from score_cross import audit,compare,rates

def fingerprint(i):return f'{i:064x}'
def fixture(name='correct'):
    q={'whole':[fingerprint(1),fingerprint(2)],'last':[fingerprint(3),fingerprint(4)]}
    row=dict(author='TEST',group='fixture',policy=name,max_bytes=20,max_calls=2,max_tokens=500,
             actions=['p','q','r'],qids=q,histories=[])
    for j in range(2):
        mem=fingerprint(7+j)
        h=dict(target='test_item',source=fingerprint(5+j),memory=mem,bytes=15,branches={},decisions={})
        for k,t in zip(q,(['p','q'] if j==0 else ['q','p'])):
            h['branches'][k]={a:int(a==t) for a in row['actions']}
            for i in q[k]:h['decisions'][i]=dict(memory=mem,action=t,calls=1,tokens=100)
        row['histories'].append(h)
    return row
class Tests(unittest.TestCase):
    def test_correct(self):
        z,_,_=audit(fixture())
        self.assertEqual((z['hits'],z['S_pair'],z['joint8'],z['L_para']),(8,8,1,0))
        self.assertEqual(rates(z)['value_loss_if_merged'],.5)
    def test_shortcut(self):
        row=fixture('language_only')
        h0,h1=row['histories']
        h1['memory']=h0['memory'];h1['decisions']=copy.deepcopy(h0['decisions'])
        out=compare([fixture(),row])
        self.assertEqual(out['comparisons'][0]['pp'],50)
        self.assertEqual(out['scores']['language_only']['rates']['S_pair'],.5)
        self.assertEqual(out['scores']['language_only']['rates']['cross_history'],0)
    def test_stable_wrong(self):
        x=fixture()
        for h in x['histories']:
            for r in h['decisions'].values():r['action']='r'
        z,_,_=audit(x)
        self.assertEqual((z['L_para'],z['stable_wrong'],z['S_pair']),(0,4,0))
    def test_common(self):
        x=fixture()
        for h in x['histories']:
            for b in h['branches'].values():b['r']=1
            for r in h['decisions'].values():r['action']='r'
        z,_,_=audit(x)
        self.assertEqual(z['hits'],8)
        self.assertIsNone(rates(z)['S_pair'])
        self.assertEqual(rates(z)['common_success'],1)
        self.assertEqual(rates(z)['value_loss_if_merged'],0)
    def test_both_right_different_actions(self):
        x=fixture()
        h=x['histories'][0]
        h['branches']['whole']['r']=1
        h['decisions'][fingerprint(1)]['action']='r'
        z,_,_=audit(x)
        self.assertEqual((z['L_para'],z['flip'],z['hits']),(1,0,8))
    def test_one_side_unreachable(self):
        x=fixture()
        for h in x['histories']:h['branches']['last']=dict(p=0,q=0,r=0)
        z,_,_=audit(x)
        self.assertIsNone(rates(z)['S_pair'])
        self.assertEqual(z['unreachable_histories'],2)
        self.assertEqual(z['oracle'],4)
    def test_invalid(self):
        x=fixture();x['histories'][0]['decisions'][fingerprint(1)]['action']=None
        z,_,_=audit(x)
        self.assertEqual((z['hits'],z['invalid']),(7,1))
    def test_unknown(self):
        x=fixture();x['histories'][0]['branches']['whole']['p']=None
        self.assertRaises(ValueError,audit,x)
    def test_leak_and_budget(self):
        x=fixture();x['histories'][0]['decisions'][fingerprint(1)]['memory']=fingerprint(0)
        self.assertRaises(ValueError,audit,x)
        for k in ['calls','tokens']:
            x=fixture();x['histories'][0]['decisions'][fingerprint(1)][k]=10000
            self.assertRaises(ValueError,audit,x)
        x=fixture();x['histories'][0]['bytes']=21
        self.assertRaises(ValueError,audit,x)
    def test_different_policy_data(self):
        x=fixture('x');x['max_bytes']=25
        self.assertRaises(ValueError,compare,[fixture(),x])
        x=fixture('x');x['histories'][0]['branches']['whole']['q']=True
        self.assertRaises(ValueError,compare,[fixture(),x])
        x=fixture();x['group']='y'
        self.assertRaises(ValueError,compare,[fixture(),x])
    def test_review_format(self):
        with TemporaryDirectory() as path:
            root=Path(path);folder=root/'inbox';work=root/'blind'
            folder.mkdir()
            data={'schema':'hands-utterances-1','author':'DEBUG001','lang':'en',
                  'whole':['DEBUG1','DEBUG2'],'last':['DEBUG3','DEBUG4'],
                  'independent':True,'permission':'internal-only'}
            form=folder/'hands-DEBUG001.json';form.write_text(json.dumps(data))
            self.assertEqual(prepare(folder,work)['items'],4)
            paths=[work/'blank1.csv',work/'blank2.csv']
            with self.assertRaises(ValueError):check(folder,work,*paths)
            for j,p in enumerate(paths):
                with p.open(encoding='utf-8-sig') as f:table=list(csv.reader(f))
                for line in table[1:]:
                    line[0]='TEST'+str(j)
                    line[3:]=['whole' if line[2] in data['whole'] else 'last','0','1']
                with p.open('w',newline='') as f:csv.writer(f).writerows(table)
            self.assertEqual(check(folder,work,*paths)['complete_quartets_passing'],1)
            with self.assertRaises(ValueError):check(folder,work,paths[0],paths[0])
            form.write_text(json.dumps(data,indent=2))
            with self.assertRaises(ValueError):check(folder,work,*paths)
if __name__=='__main__':unittest.main()
