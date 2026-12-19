import smoke,protect,intervene as k
r=smoke.fixture()
kv,z,_=k.prefill(k.fetch(r)[0],'A')
s=protect.estimate(kv,z,33)
scores=s['scores'];scores.update(shuffle=scores['mse'][::-1],other=scores['joint'][::-1])
v=protect.assess(kv,z,scores,53)
assert all(0<=x['kl']<1 for x in v['methods'].values())
print('controls and 64 single-group interventions OK')
