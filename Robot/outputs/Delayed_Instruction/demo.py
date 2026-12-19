"""Query a frozen two-bit message. Does not load toy states, observations or outcomes."""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
ACTIONS=['继续','重新对齐','夹紧','重置']
BANS=['全部开放','禁重新对齐','禁夹紧','禁重置']


def answer(code,book,obj,ban):
    a=book[code][obj][ban]
    assert not ban or a!=ban
    return ACTIONS[a]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,choices=[3101,3102,3103],default=3101)
    p.add_argument('--row',type=int,default=2)
    p.add_argument('--object',choices=['A','B'])
    p.add_argument('--ban',choices=['none','realign','tighten','reset'])
    args=p.parse_args()
    if not 0<=args.row<2000:
        p.error('row must be 0..1999')
    key=f'{args.seed}_menu_aware_merge_2'
    book=json.loads((ROOT/'restricted_books.json').read_text())[key]
    with np.load(ROOT/'restricted_messages.npz',allow_pickle=False) as z:
        code=(int(z[key][args.row//4])>>(2*(args.row%4)))&3
    print(f'第 {args.row} 条记录（从 0 编号），封存的 2 bit 为 {code:02b}')
    for obj in [0,1]:
        if args.object and args.object!='AB'[obj]:
            continue
        for ban,name in enumerate(['none','realign','tighten','reset']):
            if args.ban and args.ban!=name:
                continue
            print('对象','AB'[obj],BANS[ban],'→',answer(code,book,obj,ban))
