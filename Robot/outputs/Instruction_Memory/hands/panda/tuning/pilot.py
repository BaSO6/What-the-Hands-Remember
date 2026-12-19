from panda import *
m,h=build()
q=homepose(m)
r=mj.Renderer(m,H,W)
s=initial(m,1841,0,q)
print(picture(m,restore(m,s),r,"probe.png"))
for a in XS:
    t0=time.time()
    ref=recipe(m,q,a)
    tr,u,kf=simulate(m,s,ref,True)
    print(a,time.time()-t0,metrics(tr))
    print("torque",abs(u).max(axis=0))
    for j in (0,530,1080,1150,1300,1450,1660,2000,2450):print(j,tr[j,:16].round(4))
    for i,s1 in enumerate(kf):
        picture(m,restore(m,s1),r,a+str(i)+".png")
