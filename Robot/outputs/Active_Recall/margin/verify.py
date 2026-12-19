"""Cross-machine numeric check. Verify raw logged hashes and redo the inversion by QR."""
from margin import *
from score import summary
from diagnose import run
def main():
    results=data()
    X=np.load(SRC)
    Z=np.random.Generator(np.random.PCG64(19260401)).normal(size=(256,8,9))*SD
    dev=sample(X[:64],Z[:64],0)
    C=np.cov(dev.reshape(-1,9).T)
    saved=json.loads((ROOT/'design.json').read_text())
    for est in ['ols','ridge']:
        for k in (3,4,9):
            S=indices(k)
            for j in range(3):
                table=saved[f'{est}_{k}_{j}']
                W,chosen,metrics=candidates(k,j,est,C,X[:64],dev)
                assert chosen==table['chosen']
                assert np.array_equal(table['channels'],S)
                assert np.allclose(W,table['weights'],rtol=1e-8,atol=1e-8)
                for i,s in enumerate(S):
                    A=kernel(0)[s]
                    y=np.eye(k)
                    if est=='ridge':
                        A=np.vstack((A,np.sqrt(LAM)*np.eye(3)))
                        y=np.vstack((y,np.zeros((3,k))))
                    Q,R=np.linalg.qr(A,mode='reduced')
                    v=np.linalg.solve(R,Q.T@y)[j]
                    assert np.allclose(v,W[i,s],rtol=1e-8,atol=1e-8)
                    for key,t in metrics[i].items():
                        assert np.isclose(t,table['scores'][i][key],rtol=1e-8,atol=1e-8)
                    for panel,offset in [('matched',0.),('drift',.15)]:
                        obs=X[64:]@kernel(offset)[s].T+Z[64:,:,s]
                        golden=results[panel,est,k,'random'if k!=9 else'all'][i,:,:,j]
                        assert np.array_equal((obs@v)>0,golden)
    summary(False,True)
    if '--physics'in sys.argv:
        assert digest(ROOT.parent/'phys'/'endpoints.npy')==(ROOT/'endpoint.sha256').read_text().split()[0]
        summary(True,True)
    for nominal in [True,False]:run(True,nominal)
    print('All selectors and all noisy estimates agree with independent QR decoding.')
if __name__=='__main__':main()
