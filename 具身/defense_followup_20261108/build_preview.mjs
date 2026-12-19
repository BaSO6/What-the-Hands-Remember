import fs from 'node:fs/promises';
import {SLIDES} from './build_followup.mjs';
const root='/Users/liubeibeizzicloud.com/Documents/ChatGPT/具身/defense_followup_20261108';
const esc=s=>s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const parts=[];
for (let i=0;i<SLIDES.length;i++) {
 const d=SLIDES[i],n=String(i+1).padStart(2,'0');
 const png=await fs.readFile(root+'/qa/slide-'+n+'.png');
 parts.push(`<section id="s${i+1}"><h2>第${i+1}页${i>=14?' · 问答备用':''}　${esc(d.title)}</h2><img alt="第${i+1}页" src="data:image/png;base64,${png.toString('base64')}"/><p class="time">建议 ${d.seconds} 秒</p><p>${esc(d.notes)}</p><p class="takeaway">${esc(d.takeaway)}</p></section>`);
}
const html=`<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>后半场：幻灯片与逐页讲稿</title><style>body{margin:0;background:#eef3f6;color:#17354b;font:19px/1.85 -apple-system,BlinkMacSystemFont,'PingFang SC',sans-serif}main{max-width:1080px;margin:auto;padding:32px 20px}section{background:white;margin:32px 0;padding:26px;border-radius:4px;break-inside:avoid}h1{font-size:32px}h2{font-size:24px}img{width:100%;height:auto;border:1px solid #ccd8df}p{max-width:940px;margin:22px auto}.time{color:#556773;font-size:16px}.takeaway{color:#087f8c;font-weight:600}a{color:#087f8c}@media print{body{background:white}section{padding:0;page-break-after:always}nav{display:none}}</style><main><h1>后半场：幻灯片与逐页讲稿</h1><p>直接衔接已讲完的状态计算链和动作对数概率比导数。正文第1—14页，约12分钟；第15—18页用于问答。</p><p>转场：前面的式子说明，物理变化会怎样改变两个动作的相对偏好。接下来我想问，这种变化是否有利于任务，以及压缩经验时应该保留什么，才能让下一次选择更好。</p><nav>${SLIDES.map((d,i)=>`<a href="#s${i+1}">${i+1}</a>`).join('　')}</nav>${parts.join('')}</main></html>`;
await fs.writeFile(root+'/output/幻灯片与讲稿对照.html',html);
console.log('Created 18-slide offline preview with matched scripts.');
