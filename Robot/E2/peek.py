from core import *
a,y,ws=data()
for pth in sys.argv[1:]:
 p=dict(np.load(pth))
 print('feature | each is R/H/act for S W D J Jind x full/z')
 for sc in ['all','no02']:
  ii=np.where(a['task']!=2)[0] if sc=='no02' else np.arange(40)
  for sp in ['world','task']:
   print(sc,sp)
   for f in dict.fromkeys(k.split('|')[2] for k in p):
    ss=[]
    for mode in ['full','z']:
     for g in GOALS:
      key='|'.join([sc,sp,f,g])
      if key not in p:continue
      x=p[key][ii];assert np.isfinite(x).all()
      c=pick(x,mode);s=summary(y[ii],c)
      ss.append('%d/%d/%d%s'%(s['R'],s['H'],s['act'],'*' if s['goal'] else ''))
     ss+=['   ']
    print(f.ljust(15),' '.join(ss))
