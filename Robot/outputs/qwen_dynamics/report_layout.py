style="""
@page{size:A4;margin:0}
*{box-sizing:border-box}html{background:#edf2f3}body{margin:0;color:#142f40;font:14px/1.62 "PingFang SC","Noto Sans CJK SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums;-webkit-print-color-adjust:exact;print-color-adjust:exact}
section{margin:18px auto;background:#fff;width:210mm;height:297mm;position:relative;padding:13mm 15mm 16mm;break-after:page}section:last-child{break-after:auto}
@media print{section{margin:0}html{background:white}}
header,footer{display:flex;align-items:center;justify-content:space-between;font:600 11px/1.5 Arial,sans-serif;letter-spacing:1.1px;color:#486477}
header{border-bottom:1px solid #aec2c9;padding-bottom:11px;margin-bottom:21px}header span{color:#00776e}
footer{position:absolute;bottom:10mm;left:15mm;right:15mm;border-top:1px solid #c5d4d9;padding-top:10px;letter-spacing:.35px;font-weight:400}
h1,h2{color:#102e42;margin:0;font-size:28px;line-height:1.32;font-weight:700;letter-spacing:-.35px}
h1{font-size:30px}h3{font-size:17px;margin:20px 0 7px;line-height:1.45}p{margin:6px 0 10px}b,strong{font-weight:650}em{font-style:normal;color:#00746b;font-weight:650}
.lead{font-size:15.5px;line-height:1.65;margin:11px 0 16px;color:#324d5d}
table{font-size:13px;line-height:1.5;border-collapse:collapse;width:100%;margin:10px 0 8px}th,td{text-align:right;padding:8px 9px;border-bottom:1px solid #d7e2e6}th{font-weight:600;background:#eaf1f3;color:#284c5e}th:first-child,td:first-child{text-align:left}tr:last-child td{border-color:#afc4cd}
.left th,.left td{text-align:left;vertical-align:top}.left td:first-child{font-weight:600;width:19%}.left td:last-child{width:34%;color:#405d6d}
.small,.source{font-size:12.3px;line-height:1.57;color:#4d6877}.source{margin-top:14px;padding-top:8px;border-top:1px solid #d9e4e8}
.box{border-left:3px solid #087e74;background:#eef7f5;padding:11px 14px;margin:12px 0;color:#113e42;line-height:1.65}
.formula{padding:10px 15px;background:#f1f5f7;font:16px/1.6 "Times New Roman","PingFang SC",serif;margin:9px 0;color:#183f57}
svg{width:100%;display:block;margin-top:9px;font-family:Arial,"PingFang SC","Noto Sans CJK SC",sans-serif}
.num{color:#00776e;font-weight:700}.red{color:#a34420}.blue{color:#2867a0}
.compact td,.compact th{padding:6px 8px}.compact{font-size:12.7px}
.notes{font-size:13.4px}.notes p{margin:6px 0}.caps{letter-spacing:1px;font-size:11.5px;color:#00786f;font-weight:650;margin:0 0 6px}
"""
pages=[]
def page(tag,title,body):
    i=len(pages)+1
    h='h1' if i==1 else 'h2'
    pages.append(f'<section><header><span>QWEN 2.5 &nbsp; / &nbsp; LEARNING DYNAMICS</span><div>2026.12.14 &nbsp; · &nbsp; {i:02d}</div></header><main><div class="caps">{tag}</div><{h}>{title}</{h}>{body}</main><footer><span>Qwen2.5-0.5B-Instruct &nbsp; / &nbsp; 跨事实响应的受控干预</span><span>{i:02d} &nbsp; / &nbsp; 08</span></footer></section>')
