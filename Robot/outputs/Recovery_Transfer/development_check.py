"""Run comparators, development splits only."""
from probe_dev import *
import baseline as bl
def main():
    h,y=raw('dev')
    d=bl.features(h)
    old=bl.fit(d,y)
    refit=bl.fit(bl.features(canon(h)),y)
    for name in ('legacy','design'):
        t,z=raw(name)
        b=bl.features(t)
        print(name, len(z),'targets. columns: total | all prior failed | previously solved')
        def line(k,a):
            print(k,*result(t,z,a))
        line('oracle',z.argmax(1))
        line('original',bl.predict(b,old).argmax(1))
        line('sorted',bl.predict(bl.features(canon(t)),refit).argmax(1))
        line('old_rule',m.geometric_baseline(d,b))
        # Positive control: optimize a scalar bias in the limited family by training accuracy.
        def choice(H,bias):
            return 10+abs(simple(H)[-1][:,None]+bias-S).argmin(1)
        grid=range(-20,21)
        bias=max(grid,key=lambda c:result(h,y,choice(h,c))[0])
        line('calibrated_nearest_slow_%d'%bias,choice(t,bias))
        print('profiles lost by forcing slow at every position',int((z[:,:10].reshape(-1,2,5).max(1)>z[:,10:]).sum()))
if __name__=='__main__':main()
