"""Follow-up experiment designed after the first test, before new endpoints."""
import runpy,json,hashlib,random
from pathlib import Path
R=Path(__file__).resolve().parent
G=runpy.run_path(str(R/'design.py')); item=G['item'];write=G['write']
labels=list(range(16))*2
random.Random(43122).shuffle(labels)
towns=['Aldwyn','Belmere','Crespin','Dalvia','Estora','Falken','Galdor','Hestia']
places=['school','bridge','palace','fountain']
rr=[item('new',i,towns[i//4],places[i%4],c) for i,c in enumerate(labels)]
anchor=[item('anchor',i,t,'post office',None) for i,t in enumerate(['Ranvil','Tolbia','Farnor','Brelis','Kestin','Orvane','Linvar','Wilven'])]
protocol=dict(timing='Exploratory follow-up after the first test. No original results or thresholds changed.',
 new='Original development panel, new third panel with 32 new facts. Same seeds, answer set, probes and optimizer. Full dose T=16 only. No test fitting.',
 ordinary='Repeat original single-source on the new panel.',
 balanced='For every k use an additional unrelated post-office context indexed by source town. Neutral trains k with pN and anchor with pC, condition trains k with pC and anchor with pN. Equal weights. Total answer-leaf laws and prompts exactly matched. The anchor condition also changes.',
 evaluation='All 992 directed off-diagonal pairs per seed. Fit semantic, gradient, overlap and FB scale using the corresponding development protocol only. Raw + unrelated-context-adjusted endpoint, derivative around neutral. Full FB sum across both trees, finite difference along swapped leaf laws. No tuning.',
 mechanism='In addition to true labels, contrast all 16 candidate readouts in each target context on both panels holding source fixed. Compare mean absolute effect by color/icon overlap and by same town/place. Report signs, general bias, self and matched context. Counterfactual scores are descriptive diagnostics, not extra true facts.')
paths=['facts_extra.json','protocol_extra.json']
hashes=[write(paths[0],dict(new=rr,anchor=anchor)),write(paths[1],protocol)]
(R/'followup_locked.sha256').write_text(''.join(f'{z}  design/{p}\n' for z,p in zip(hashes,paths)))
