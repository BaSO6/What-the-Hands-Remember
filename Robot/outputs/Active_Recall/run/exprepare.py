from seal import *
from random import Random
p=Path('extension/key.json')
assert sha(p)=='8e13413f992db7b2629ca20aea64e7e12bd792d137faec74986b6894fde43e04'
q=[r['text'] for r in json.loads(p.read_text())];assert len(set(q))==72
Random(80082).shuffle(q)
Path('extension/questions.json').write_text(json.dumps(q))
