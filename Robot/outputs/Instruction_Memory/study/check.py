"""Test protocol integrity with a constant responder in a scratch folder. No model scores."""
import tempfile
from protocol import *
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)/'check';writing(p)
    inputs=load(p/'writer_inputs.jsonl')
    assert len(inputs)==24 and all(set(x)=={'id','prompt','rounds'}for x in inputs)
    emit(p/'writer_outputs.jsonl',[dict(id=x['id'],output='N')for x in inputs])
    reading(p);readers=load(p/'reader_inputs.jsonl');truth=load(p/'private_reader_keys.jsonl')
    assert len(readers)==len(truth)==288 and (p/'memory.bin').stat().st_size==12*(128+16)
    for r in truth:
        assert sum(1 for v in truth if v['history']==r['history'] and r['target']==v['target'] and r['arm']==v['arm'])==6
    emit(p/'reader_outputs.jsonl',[dict(id=x['id'],output='L')for x in readers])
    score(p)
    result=json.loads((p/'branches_paired.json').read_text())
    diag=json.loads((p/'branches_diagnostic.json').read_text())['all']
    assert diag['both_success']==diag['both_fail']==72 and diag['short']['correct']==0.5
    assert result['short_minus_long']==0 and result['short']==0
print('PASS. Constant-answer control only, no foundation model.')
