"""Rebuild a self-contained, script-free interactive case viewer from the audit files."""
from pathlib import Path
from html import escape
from json import loads
root=Path(__file__).resolve().parents[1]
audit,study=[loads((root/'experiments'/name).read_text(encoding='utf-8')) for name in ('robustness.json','position_results.json')]
page="""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>What the Hands Remember · 两次白光之间</title>
<style>
*{box-sizing:border-box}body{background:#f4f4ee;color:#142e35;font:16px/1.6 system-ui,'PingFang SC',sans-serif;margin:auto;width:min(960px,94%);padding:26px 0;font-variant-numeric:tabular-nums}
header{letter-spacing:2px;font-size:12px;font-weight:700;color:#176d62}h1{font:700 clamp(23px,4.5vw,36px)/1.3 'Songti SC',serif;margin:12px 0}p{margin:6px 0 14px}h2{font-size:18px;margin:0 0 10px}small,.note,footer{color:#465e65;font-size:14px}
input{position:absolute;width:1px;height:1px;opacity:0}label{display:inline-block;padding:8px 18px;border-radius:30px;cursor:pointer;font-weight:650;background:#e1e8e5;margin:4px 5px 12px 0}
input:checked+label{background:#164c49;color:white}input:focus-visible+label{outline:3px solid #d48535}section{display:none}
#g:checked~#gpanel,#q:checked~#qpanel{display:block}
article{background:#fff;border:1px solid #d4dfda;padding:clamp(12px,3vw,25px);border-radius:16px;margin:0 0 13px}
blockquote{font:500 clamp(18px,2.35vw,24px)/1.3 Georgia,serif;margin:10px 0 12px;border-left:3px solid #23917c;padding-left:14px}
table{width:100%;text-align:center;border-collapse:collapse;font-size:15px}td,th{padding:8px 3px;border-bottom:1px solid #e7eeeb;white-space:nowrap}th{font-weight:600;color:#465e65;font-size:14px}
.scroll{overflow:auto}.strip{display:flex;align-items:center;justify-content:center;gap:3px}.strip span,code{font:600 16px/1.85 ui-monospace,monospace}.strip span{width:clamp(20px,3.4vw,32px);background:#edf1ef;border-radius:5px;color:#52656c}
span.extra{background:#fceada;color:#914611;border-bottom:2px solid #db8744}span.core{background:#166a60;color:white}span.gate{border:1px solid #abc2c1;background:white;width:12px;color:#45636c}.ok{color:#116756}.bad{color:#aa3f29}.ok,.bad{font-weight:700}
.stat{display:grid;align-items:center;gap:10px;grid-template-columns:62px 1fr 68px 100px;margin:7px 0}.stat b,.stat small{text-align:right}.track{height:15px;background:#edf1ef;border-radius:4px}.fill{height:100%;background:#526b82;border-radius:4px}.T{background:#167566}.note{margin:10px 0 0}
@media(max-width:560px){label{font-size:13px;padding:8px 10px}.stat{grid-template-columns:52px 1fr 56px 80px;font-size:14px;gap:5px}.stat small{font-size:12px}.strip{gap:1px}td,th{font-size:12px}.strip span{font-size:13px;width:16px}.strip .gate{width:8px}code{font-size:13px}}
@media print{section{display:block}input,label{display:none}section{break-after:page}article{break-inside:avoid}}
</style><body>
<header>WHAT THE HANDS REMEMBER　/　PANDA 双杯仿真</header>
<h1>顺序没变，为什么换了杯子？</h1>
<p>同一条指令，只有三次无关绿光换了位置。切换写入模型，查看各自的一个反例。两个示例来自不同场景，指令都由同一个 Gemma 读出器解读。</p>
<input type="radio" name="writer" id="g" checked><label for="g">Gemma 4 12B IT</label>
<input type="radio" name="writer" id="q"><label for="q">Qwen4-35B-A3B</label>
"""
def side(x):
    return '左右'['LR'.index(x)]
for m,model in [('g','Gemma'),('q','Qwen')]:
    x=audit[m]['example']; s=study[m]; red=x['words'][0][4]; layout=x['layout']
    target=layout['LR'.index(x['target'])]
    assert all(w[4]==red and w.split('|')[1]=='AB' for w in x['words'])
    page+=f"""<section id="{m}panel"><article>
    <small>{model} 写入　·　场景 {x['scene']}　·　第 {x['round']} 轮　·　指令原文</small>
    <blockquote lang="en">{escape(x['question'])}</blockquote>
    <p>红灯标记 {red} 杯。白光之间先扫 A，再扫 B。当前左侧是 {layout[0]}，右侧是 {layout[1]}。<b>应提起{side(x['target'])}侧的 {target} 杯。</b></p>
    <div class="scroll"><table><thead><tr><th>前移次数</th><th>扫描记录　→</th><th>记忆</th><th>选杯</th><th>提杯</th></tr></thead><tbody>"""
    for k,w in enumerate(x['words']):
        seq=w.split('scan=')[1];assert len(seq)==10
        strip=''
        for j,c in enumerate(seq):
            typ='extra' if j<k or j>=7+k else 'gate' if c=='|' else 'core' if seq.index('|')<j<seq.rindex('|') else 'outer'
            strip+=f'<span class="{typ}">{c}</span>'
        hit=x['lifts'][k];action=x['actions'][k]
        page+=f"""<tr><td>{k}</td><td><div class="strip">{strip}</div></td>
        <td><code>{x['memory_at_queried_round'][k]}</code></td><td>{side(action)} · {layout['LR'.index(action)]}</td>
        <td class="{'ok' if hit else 'bad'}">{'成功' if hit else '失败'}</td></tr>"""
    page+=f"""</tbody></table></div>
    <p class="note">条带示意传感器的离散记录，未展示原始影像。竖线是白光，深绿色是区间内的两次扫描。橙色下划线表示三次额外闪光，依次从末尾移到开头，灰色为其余区间外扫描。记忆只展示被问那一轮，首字母记红灯杯，次字母记区间内第一只杯。正确记录应为 <code>{red}A</code>。</p>
    </article><article><h2>在全部 {study['n']} 个场景里，有多少问题会换杯？</h2>"""
    for f,name in [('B','颜色题'),('T','顺序题')]:
        r=s['change'][f]; assert r['action']==audit[m]['flags'][f]['all_switch']
        page+=f"""<div class="stat"><span>{name}</span><div class="track"><div class="fill {f}" style="width:{r['mean']:.6%}"></div></div><b>{r['mean']:.2%}</b><small>{r['action']} / {r['n']}</small></div>"""
    diff=s['change_T_minus_B']
    page+=f"""<p class="note">四种排列中的选杯只要有一次不同，这道题就计一次。顺序题比颜色题高 <b>{diff['mean']*100:.2f} 个百分点</b>，按场景配对重抽的 95% 区间为 {diff['ci95'][0]*100:.2f} 至 {diff['ci95'][1]*100:.2f} 个百分点。换杯率只反映选择的稳定性，抓取成败另计。</p>
    </article></section>"""
page+="""<footer>每个场景包含两只目标杯、两类指代和每类三种措辞。各问法共用同一初态的左右抓取分支。模型未直接回答 A 或 B 时，按候选得分选取。示例所用字段在四种排列中均直接作答且得分无并列。<br>数据取自 experiments/robustness.json 和 experiments/position_results.json。</footer></body></html>"""
(root/'example.html').write_text(page,encoding='utf-8')
