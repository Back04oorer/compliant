'use strict';
const names = {cnn:'CNN', dino:'DINOv3'};
const descriptions = {cnn:'从头学习视觉特征', dino:'冻结 ViT-B/16 · 特权 critic'};
const phases = {starting:'启动中', initial_eval:'初始评估', training:'训练中', final_eval:'最终评估', complete:'已完成', failed:'训练异常', stale:'进度未更新'};
const cards = {}, fmt = new Intl.NumberFormat('zh-CN');
const metric = document.querySelector('#metric'), clip = document.querySelector('#clip'), player = document.querySelector('#player');
let snapshot, clipMap = new Map(), clipKey = null;
for (const variant of Object.keys(names)) {
  const card = document.querySelector('#card').content.firstElementChild.cloneNode(true);
  card.classList.add(variant);
  card.querySelector('[data-name]').textContent = names[variant];
  card.querySelector('[data-desc]').textContent = descriptions[variant];
  document.querySelector('#runs').append(card);
  cards[variant] = card;
}
function updateCard(key, run) {
  const card = cards[key], set = (sel, text) => { card.querySelector(sel).textContent = text; };
  set('.phase', phases[run.phase] || '等待中');
  set('[data-step]', fmt.format(run.steps));
  set('[data-rate]', run.phase === 'training' && run.rate > 0 ? fmt.format(Math.round(run.rate))+' 步/秒' : '—');
  const progress = card.querySelector('progress');
  progress.value = Math.max(0, Math.min(1,(run.steps-snapshot.start)/(snapshot.target-snapshot.start)));
  set('.progress-note', '本轮 '+(progress.value*100).toFixed(1)+'% · 目标 '+fmt.format(snapshot.target)+' 步');
  for (const k of ['contact','success','lift']) {
    const v = run.recent[k];
    set('[data-'+k+']', v == null ? '—' : v.toFixed(1)+(k==='lift'?' mm':'%'));
  }
  set('.window','最近 '+run.recent.n+' 个完整回合 · 本轮累计 '+fmt.format(run.episodes)+' 回合');
  const e=run.evaluation;
  set('.heldout', e.n ? '留出摆位抓稳 '+e.held+' / '+e.n+'（'+fmt.format(e.steps)+' 步评估）' : '等待留出摆位评估');
  const img=card.querySelector('img');
  if (run.frame && img.dataset.frame!==String(run.frame)) {
    img.dataset.frame=String(run.frame);
    img.src='/media/fast-grasp/'+key+'/frame.jpg?t='+run.frame;
  }
}
function plot() {
  if (!snapshot?.available) return;
  const c=document.querySelector('#curve'), w=c.clientWidth, h=c.clientHeight, dpr=window.devicePixelRatio||1;
  c.width=Math.round(w*dpr); c.height=Math.round(h*dpr);
  const ctx=c.getContext('2d'); ctx.scale(dpr,dpr);
  const k=metric.value, series=Object.values(snapshot.runs).flatMap(r=>r.trend);
  const end=Math.max(32,...series.map(p=>p.episode)), top=k==='lift'?Math.max(5,...series.map(p=>p.lift||0)):100;
  const left=44, bottom=h-29, width=w-left-14, height=bottom-12;
  ctx.font='13px system-ui';ctx.fillStyle='#a8b7bd';ctx.lineWidth=1;
  for (let i=0;i<5;i++) {
    const y=bottom-height*i/4;ctx.strokeStyle='#344147';ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(w-14,y);ctx.stroke();
    ctx.fillText(String(Math.round(top*i/4))+(k==='lift'?'':'%'),1,y+4);
  }
  for (let i=0;i<5;i++) {ctx.textAlign='center';ctx.fillText(String(Math.round(end*i/4)),left+i*width/4,bottom+20);}
  for (const [variant,run] of Object.entries(snapshot.runs)) {
    ctx.strokeStyle=variant==='cnn'?'#63d8d0':'#f0ba77';ctx.fillStyle=ctx.strokeStyle;ctx.lineWidth=2.4;ctx.beginPath();
    run.trend.forEach((p,i)=>{const x=left+width*p.episode/end,y=bottom-height*p[k]/top;i?ctx.lineTo(x,y):ctx.moveTo(x,y);});
    ctx.stroke();const p=run.trend.at(-1);if(p){ctx.beginPath();ctx.arc(left+width*p.episode/end,bottom-height*p[k]/top,3,0,Math.PI*2);ctx.fill();}
  }
}
function playSelected() {
  const r=clipMap.get(clip.value);
  if(!r){player.removeAttribute('src');player.load();document.querySelector('#clip-info').textContent='等待首批完整回合回放';return;}
  if (player.getAttribute('src')!==r.url) player.src=r.url;
  document.querySelector('#clip-info').textContent=(r.url.includes('/prior/')?'续训前':'本轮')+' · '+fmt.format(r.end)+' 步 · '+(r.success?'稳定抓起':'未抓稳')+' · 有效抬升 '+r.lift.toFixed(1)+' mm';
}
function updateClips() {
  const all=Object.entries(snapshot.runs).flatMap(([k,r])=>r.clips.map(item=>({...item,k})));
  const key=all.map(r=>r.url).join('|');if(key===clipKey)return;
  const selected=clip.value;clipKey=key;clipMap=new Map(all.map(r=>[r.url,r]));
  clip.replaceChildren(...all.map(r=>new Option(names[r.k]+' · 第 '+r.rank+' 名',r.url)));
  if(clipMap.has(selected))clip.value=selected;
  playSelected();
}
async function refresh() {
  try{
    const response=await fetch('/api/fast-grasp',{cache:'no-store'});
    if(!response.ok)throw new Error(String(response.status));
    snapshot=await response.json();
    document.querySelector('#sync').textContent=snapshot.available?'已连接':'等待训练';
    document.querySelector('#clock').textContent=new Date().toLocaleTimeString('zh-CN',{hour12:false});
    if(snapshot.available){for(const [key,r] of Object.entries(snapshot.runs))updateCard(key,r);plot();updateClips();}
  }catch{document.querySelector('#sync').textContent='连接中断 · 正在重试';}
  setTimeout(refresh,2000);
}
clip.addEventListener('change',playSelected);metric.addEventListener('change',plot);
new ResizeObserver(plot).observe(document.querySelector('#curve'));
setInterval(()=>{
  if(document.hidden || !snapshot?.available)return;
  for(const [key,r] of Object.entries(snapshot.runs)){
    const img=cards[key].querySelector('img');
    if(r.phase==='training' && r.frame && img.complete)img.src='/media/fast-grasp/'+key+'/frame.jpg?t='+Date.now();
  }
},450);
refresh();
