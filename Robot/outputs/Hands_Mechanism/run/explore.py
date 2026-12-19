"""Build an offline Chinese experiment viewer with standard Python only."""
from pathlib import Path
import json

root = Path(__file__).resolve().parents[1]
rep = json.loads((root/'rep/metrics.json').read_text())
wit = json.loads((root/'results/witness.json').read_text())
assert rep['n']==288 and rep['primary']=='card_pair'
keys=['raw','slot','isolate_pair','card','card_pair','rule']
compare=[a for a in keys if a!='card_pair']
data={}
for model,k,arm in [('Gemma','gg','isolate_pair'),('Qwen','qg','slot_orth')]:
    panel=rep['panels'][k]
    rates={a:panel['rates'][a] for a in keys}
    pair=rates['card_pair']
    contrasts={a:panel['contrasts']['card_pair-'+a]for a in compare}
    for a,c in contrasts.items():
        assert abs(c['delta']-pair['success']+rates[a]['success'])<1e-12
        assert pair['lifted']-rates[a]['lifted']==c['rescued']-c['harmed']
        assert len(c['by_name'])==12 and abs(sum(c['by_name'].values())/12-c['delta'])<1e-12
    assert contrasts['card']['ci_names'][0]==0 and not contrasts['rule']['delta']
    z=wit[model.lower()][arm]
    w=z['exhaustive']
    assert w['collisions']==0 and w['pairs']==360 and w['T_edges']==120
    assert w['T_changed_correct']+w['T_changed_reversed']==120
    assert z['frozen_gemma_reader']['scenes']==320
    data[model]=dict(rates=rates,c=contrasts,example=arm,summary=w,
                     labels=z['per_label'],scene=z['frozen_gemma_reader'])
assert data['Gemma']['labels']['WY']['T_changed_reversed']==12
assert data['Qwen']['summary']['T_changed_reversed']==48
assert data['Gemma']['rates']['card_pair']['lifted']==data['Qwen']['rates']['card_pair']['lifted']==3236
page='''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>两个模型如何纠正选杯错误 · What the Hands Remember</title>
<style>
*{box-sizing:border-box}body{background:#f6f6f1;color:#1d3442;font:16px/1.65 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft Yahei",sans-serif;font-variant-numeric:tabular-nums;margin:0}
main{max-width:1060px;margin:auto;padding:34px 30px 48px}header,aside,.top{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}header{padding:8px 0 14px;border-bottom:1px solid #b5c4c1}
.kicker{font-size:12px;letter-spacing:1.6px;color:#11675f;font-weight:700}.note,footer{font-size:14px;color:#516673}h1,h2,h3,p{margin:0}h1{font:bold clamp(28px,4vw,44px)/1.35 "Songti SC",serif;margin:25px 0 10px;letter-spacing:-.6px}h2{font-size:22px;line-height:1.42}h3{font-size:17px}.intro{font-size:17px;max-width:900px}.panel{border:1px solid #d6deda;background:#fff;border-radius:14px;padding:22px;margin:18px 0}
section{margin-top:32px}button{cursor:pointer;color:inherit;font:inherit;outline-offset:4px;border:none}button:focus-visible{outline:3px solid #ce701b}
.controls{background:#e0e8e4;padding:4px;border-radius:8px;display:inline-flex;gap:4px}.controls button{font-weight:650;font-size:15px;padding:5px 20px;border-radius:5px;background:transparent}.controls [aria-pressed=true]{background:#0d5f57;color:#fff}
.tiny{font-size:13px;color:#58707c}.row{display:grid;width:100%;grid-template-columns:156px minmax(100px,1fr) 80px 90px;align-items:center;text-align:left;gap:12px;background:transparent;border-radius:6px;padding:9px 8px;font-size:15px}.row.head{font-size:13px;color:#586970;padding:3px 8px 7px}.row b,.row .number{text-align:right;white-space:nowrap}
button.row:hover{background:#f1f4f6}button.row[aria-pressed=true]{background:#ebf0fa;box-shadow:inset 3px 0 #36578b}.row.primary{background:#e6f4f0;color:#075d54;font-weight:700}.row .bar{background:#f0f1ee;border-radius:2px;height:13px}.fill{height:100%;border-radius:2px;background:#8b9bac}.primary .fill{background:#0a7468}button[aria-pressed=true] .fill{background:#36578b}.scale{display:flex;justify-content:space-between}.sep{border-top:1px solid #d6dfda;margin:20px 0 16px}
strong{color:#0c645a}.delta{color:#0a665c;font-weight:bold;font-size:30px;letter-spacing:-.8px}.detail{display:grid;grid-template-columns:1.1fr 1fr 1fr;gap:16px;margin:12px 0 20px}.cell{border-left:2px solid #dce5e2;padding-left:13px}.cell b{font-size:18px;display:block;white-space:nowrap}.names{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:5px;margin:7px 0 11px}.name{font-size:13px;text-align:center;border:1px solid #dde4df;border-radius:5px;padding:5px 0;background:#f6f7f5}.name b{display:block;letter-spacing:.3px;font-size:14px}.name.pos{background:#dfefea;color:#08554f;border-color:#c9e1d8}.name.neg{color:#953819;background:#f9e9e2;border-color:#f2d0c3}
.explain{padding:12px 14px;background:#f4f6f3;border-radius:6px;font-size:15px}.two{display:grid;grid-template-columns:1fr 1fr;gap:18px}.two .panel{margin:14px 0}.two .names{grid-template-columns:repeat(5,minmax(0,1fr))}.stack{display:flex;border-radius:4px;overflow:hidden;height:16px;margin:12px 0 6px}.stack i{background:#167c71}.stack em{background:#b24927}.rust{color:#a93f21;font-weight:700}.mini{font-size:15px}.gap{margin-top:12px}.dark{color:#294653;font-weight:650}.stats{display:flex;gap:8px;justify-content:space-between;flex-wrap:wrap}.stats b{font-weight:650}
footer{border-top:1px solid #c7d2cc;padding-top:16px;margin-top:30px}code{font:13px ui-monospace,monospace}details{margin-top:12px;font-size:14px;color:#435961}summary{cursor:pointer;font-weight:650}details p{margin-top:7px}
@media(max-width:760px){main{padding:20px 15px 35px}.panel{padding:16px 12px}.two{grid-template-columns:1fr;gap:0}.names{grid-template-columns:repeat(6,minmax(0,1fr))}.row{grid-template-columns:118px 1fr 59px;gap:6px;font-size:14px;padding:9px 6px}.row .number{display:none}.row.head{padding:4px 6px}.detail{grid-template-columns:1fr 1fr;gap:10px}.delta{font-size:27px}.cell:first-child{grid-column:1/-1}.cell{padding-left:7px}.cell b{font-size:15px}.top{align-items:flex-start}.intro{font-size:16px}.name{font-size:12px}.note{font-size:13px}h2{font-size:20px}.two .panel{margin:12px 0 0}}
@media print{.panel{break-inside:avoid}.controls{display:none}main{padding:0}body{background:white}*{print-color-adjust:exact}}
</style></head><body><main>
<header><span class="kicker">WHAT THE HANDS REMEMBER</span><span class="note">双杯仿真　/　延迟指令与记忆写入</span></header>
<h1>能区分两段历史，仍可能拿反杯子</h1>
<p class="intro">机器人先记录八轮颜色标记和扫描顺序，随后才收到拿杯指令。把提示写得更简洁，再对同一字段做一次反事实比较，两种写入模型都达到 <strong>93.63%</strong> 提杯成功率。大部分改善来自提示改写，额外比较的收益集中在单个名称组。</p>
<section><div class="top"><div><div class="kicker">01　独立复验　/　288 个物理初态</div><h2>额外比较带来多少改善？</h2></div>
<div class="controls" role="group" aria-label="切换写入模型"><button data-m="Gemma" aria-pressed="true">Gemma</button><button data-m="Qwen" aria-pressed="false">Qwen</button></div></div>
<p class="note gap">Gemma 4 12B IT 与 Qwen4-35B-A3B 共用冻结的 Gemma 指令读出器。每个初态实测左右两条物理分支，共 576 条。每种方法的 3,456 个问题共用这些分支。</p>
<div class="panel">
<div class="top"><h3 id="title">提杯成功率</h3><span class="tiny">切换写入模型，点选蓝色或灰色行更换对照</span></div>
<div class="row head"><span>写入方法</span><span class="scale"><span>0</span><span>50%</span><span>100%</span></span><b>成功率</b><span class="number">成功题数</span></div>
<div id="chart"></div><div class="sep"></div>
<div id="detail" aria-live="polite"></div>
<details><summary>怎样做反事实比较？</summary>
<p>每轮用简洁提示询问红色标记杯和区间内第一杯，记作 card。配对版本 card_pair 再分别交换红蓝、反转区间内次序，其他字段不动。取原输入的两个候选分数差，减去反转后的候选分数差，按正负号决定身份。候选使用首词元分数，计入带空格形式。每轮调用数从 2 增至 4，记忆仍为 16 字节。</p>
<p>结构规则直接从事件串提取两项。两种模型的配对简述法在这批场景都与规则持平。统计区间采用 20,000 次配对重抽，按初态重抽或整组重抽 12 组名称。每组 24 个场景，均为新字母组合，其中部分字母此前已出现。</p>
</details></div></section>
<section><div class="kicker">02　首轮确认　/　320 个物理初态</div><h2>零碰撞和方向正确是两个检验</h2>
<p class="note gap">单独枚举首轮词表。固定名称与外部扫描，红色杯和第一杯各有两种取值，共四段历史、六对比较。10 组名称 × 6 种外部上下文，合计 360 对。若两段不同历史写成完全相同的两位记录，就计一次碰撞。</p>
<div class="two" id="examples"></div>
<p class="note">顺序检验只看 120 对仅改变先后次序的历史。正向表示两次都写对，反向表示两次都写错但仍跟着翻转。色块显示各名称的反向对数，分母均为 12。平局时同一字段在一对历史中共用同一枚硬币，对四种判定取平均。</p>
<p class="note gap">这两种方法来自首轮，均未使用本轮的配对简述提示。词表枚举和物理场景单独计分。首轮每种方法有 3,840 次查询，只对应 320 个初态和 640 条左右分支。</p>
</section>
<footer>本页展示程序从合成灯光与标识提取事件、模型写入两项身份、程序根据当前布局执行固定技能的结果。场景包含模拟接触与提杯，未测真机或开放场景。<br>数据来自 <code>rep/metrics.json</code> 和 <code>results/witness.json</code>。页面可离线使用。</footer>
<noscript>此页面需要浏览器启用 JavaScript 才能切换模型与对照。</noscript>
</main>
<script>
const D=__DATA__;
const labels={raw:"完整事件",slot:"原裁剪（留空槽）",isolate_pair:"分字段配对",card:"简洁提示",card_pair:"简洁提示＋配对",rule:"结构规则"};
const info={raw:"完整事件保留全部区间外扫描。",slot:"原裁剪删去区间外扫描，保留分隔符和空槽。",isolate_pair:"分字段配对只给出相关字段，沿用早期问法。",card:"简洁提示与主方法使用相同措辞，只有主方法加做反事实比较。",rule:"规则直接读取红色标记和区间内第一杯，无需神经写入。"};
let model="Gemma",baseline="card";
const $=id=>document.getElementById(id);
const val=v=>(v*100).toFixed(2), pct=v=>val(v)+"%", pp=v=>(v>0?"+":"")+val(v), interval=x=>"["+val(x[0])+", "+val(x[1])+"]";
function cell(k,v,cls){return '<div class="name '+cls+'"><b>'+k+'</b>'+v+'</div>'}
function draw(){
 const {rates,c}=D[model],d=c[baseline],row=rates.card_pair;
 $("title").textContent=model+" 写入 · 提杯成功率";
 for(const b of document.querySelectorAll("[data-m]"))b.setAttribute("aria-pressed",String(b.dataset.m===model));
 if(!$("chart").children.length){
   for(const [key,name] of Object.entries(labels)){
     const primary=key==="card_pair", el=document.createElement(primary?"div":"button");
     el.className="row"+(primary?" primary":"");el.dataset.key=key;
     if(!primary)el.onclick=()=>{baseline=key;draw()};
     $("chart").append(el);
   }
 }
 for(const item of $("chart").children){
  const key=item.dataset.key,r=rates[key],name=labels[key];
  if(key!=="card_pair")item.setAttribute("aria-pressed",String(key===baseline));
  item.setAttribute("aria-label",name+"成功率"+pct(r.success)+"，成功"+r.lifted+"题");
  item.innerHTML='<span>'+name+'</span><span class="bar"><div class="fill" style="width:'+pct(r.success)+'"></div></span><b>'+pct(r.success)+'</b><span class="number">'+r.lifted.toLocaleString("en-US")+'</span>';
 }
 const by=Object.entries(d.by_name),good=by.filter(([k,x])=>x>0),zero=by.filter(([k,x])=>x===0);
 let msg=info[baseline]+" ";
 if (baseline==="card")msg+="额外收益全部来自 "+good[0][0]+" 组，其余 11 组净差为零。按名称重抽的区间包含零，尚不能断言每种名称都需要配对。";
 else if(baseline==="rule")msg+="主方法未超过规则对照。";
 else msg+=good.length+" 组名称净改善，"+zero.length+" 组持平。";
 $("detail").innerHTML='<h3>简洁提示＋配对　减　'+labels[baseline]+'</h3><div class="detail"><div class="cell"><span class="tiny">成功率差 · 百分点</span><div class="delta">'+pp(d.delta)+'</div></div><div class="cell"><span class="tiny">按初态重抽 · 95% 区间</span><b>'+interval(d.ci)+'</b></div><div class="cell"><span class="tiny">按名称重抽 · 95% 区间</span><b>'+interval(d.ci_names)+'</b></div></div><div class="stats"><span class="dark">每组名称的净差 · 百分点</span><span class="note">救回 '+d.rescued+' 题　误伤 '+d.harmed+' 题</span></div><div class="names">'+by.map(([k,x])=>cell(k,pp(x),x>0?"pos":x<0?"neg":"")).join("")+'</div><div class="explain">'+msg+'</div><p class="note gap">颜色题成功率 '+pct(rates[baseline].color)+' → '+pct(row.color)+'　 ·　 顺序题成功率 '+pct(rates[baseline].order)+' → '+pct(row.order)+'</p>';
}
for(const b of document.querySelectorAll("[data-m]"))b.onclick=()=>{model=b.dataset.m;draw()};
function explanation(m){
 const z=D[m],w=z.summary,c=z.scene,g=m==="Gemma",v=w.T_changed_correct,t=w.T_changed_reversed;
 const method=g?"分字段配对":"原裁剪＋四项正交对比";
 const sentence=g?"WY 组每次都区分出了先后次序，但 24 条记录的顺序全部写反。":"CD、KM、QS、ZR 四组的顺序均系统性写反。即便如此，改变外部扫描的 600 对中，写入内容没有一次变化。";
 return '<article class="panel"><span class="tiny">'+m+'　/　'+z.example+'</span><h3>'+method+'</h3><p class="mini gap">整条记录碰撞 <b>'+w.collisions+' / '+w.pairs+'</b>　两项均正确 <b>'+w.exact_record+' / '+w.n_records+'</b></p><div class="stack"><i style="width:'+pct(v/120)+'"></i><em style="width:'+pct(t/120)+'"></em></div><div class="stats"><strong>正向 '+v+' 对</strong><span class="rust">反向 '+t+' 对</span></div><div class="names">'+Object.entries(z.labels).map(([k,x])=>cell(k,x.T_changed_reversed+"/12",x.T_changed_reversed?"neg":"")).join("")+'</div><p class="mini">'+sentence+'</p><div class="sep"></div><p class="note">首轮物理提杯成功率 <b>'+pct(c.lift_success)+'</b>（'+c.successful_lifts+' / '+c.questions+' 题）</p></article>';
}
$("examples").innerHTML=explanation("Gemma")+explanation("Qwen");
draw();
</script></body></html>'''
page=page.replace('__DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':')))
(root/'explore.html').write_text(page,encoding='utf-8')
