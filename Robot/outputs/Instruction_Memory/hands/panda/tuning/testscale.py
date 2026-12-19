import panda as p
import numpy as np
for sc in [.80,.76,.72]:
    p.SCALE=sc
    m,_=p.build()
    q=p.homepose(m)
    refs={a:p.recipe(m,q,a)for a in p.XS}
    for i in range(5):
        s=p.initial(m,1841,i,q)
        for a in p.XS:
            tr,u,_=p.simulate(m,s,refs[a]);e=p.metrics(tr);n="left"if a=="L"else"right"
            print(sc,i,a,e[n+"_success"],round(e[n+"_hold_min_mm"],2),round(e[n+"_hold_max_tilt"],2),round(e[n+"_max_force_N"],2),round(abs(u).max(),2),s[9],s[16])
