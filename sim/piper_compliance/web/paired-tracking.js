'use strict';
const $ = selector => document.querySelector(selector);
const video = $('#pair'), canvas = $('#pair-curve');
let cases = [], active, hz, maxY, clipReady = false;
const fmt = x => x.toFixed(2);
const pad = n => String(n).padStart(2, '0');
const average = list => list.reduce((a, b) => a + b, 0) / list.length;
function cells(row, values) {
  for (const value of values) {
    const td = row.insertCell();
    if (value instanceof Node) td.append(value); else td.textContent = value;
  }
}
function plot() {
  if (!active) return;
  const w = canvas.clientWidth, h = canvas.clientHeight, scale = window.devicePixelRatio || 1;
  if (w < 1 || h < 1) return;
  if (canvas.width !== Math.round(w*scale) || canvas.height !== Math.round(h*scale)) {
    canvas.width = Math.round(w*scale); canvas.height = Math.round(h*scale);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(scale,0,0,scale,0,0); ctx.clearRect(0,0,w,h);
  const left = 36, right = w-24, top = 9, bottom = h-23;
  ctx.font = '12px system-ui'; ctx.fillStyle = '#465e54'; ctx.lineWidth = 1;
  for (let j = 0; j <= 4; j++) {
    const y = bottom-(bottom-top)*j/4;
    ctx.fillText(String(maxY*j/4), 2, y+4);
    ctx.strokeStyle = '#d9e1dd'; ctx.beginPath(); ctx.moveTo(left,y); ctx.lineTo(right,y); ctx.stroke();
  }
  for (let t=0;t<=6;t++) ctx.fillText(t+' s', left+t*(right-left)/6-6,bottom+17);
  for (const [key,color] of [['ik','#145e8f'],['rl','#b45112']]) {
    ctx.strokeStyle=color; ctx.lineWidth=1.7; ctx.beginPath();
    active[key].series_mm.forEach((e,i) => {
      const x=left+(i+1)/active[key].series_mm.length*(right-left), y=bottom-e/maxY*(bottom-top);
      if (i===0) ctx.moveTo(x,y); else ctx.lineTo(x,y);
    });
    ctx.stroke();
  }
  const time = clipReady ? Math.min(6, video.currentTime || 0) : 0;
  const x=left+time*(right-left)/6;
  ctx.strokeStyle='#263e34';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(x,top);ctx.lineTo(x,bottom);ctx.stroke();
  $('#at-time').textContent=time.toFixed(2)+' s';
}
function show(n) {
  active=cases.find(c => c.number===n) || cases[0];
  const url = new URL(location.href);url.searchParams.set('case',active.number);history.replaceState(null,'',url);
  $('#case').value=String(active.number);
  $('#case-title').textContent='轨迹 '+pad(active.number)+' · 原路径 '+pad(active.source_id);
  const wasPlaying=!video.paused;
  clipReady=false;video.src='case_'+pad(active.number)+'.webm';
  video.defaultPlaybackRate=Number($('#speed').value);video.playbackRate=video.defaultPlaybackRate;
  if(wasPlaying) video.play().catch(() => {});
  $('#numbers').replaceChildren();
  for(const [key,label] of [['ik','原 IK'],['rl','RL · 03']]){
    const m=active[key]; cells($('#numbers').insertRow(),[label,fmt(m.mean_mm)+' mm',fmt(m.p95_mm)+' mm',fmt(m.return_mm)+' mm',fmt(m.yaw_deg)+'°']);
  }
  for(const row of $('#all-cases').rows) row.setAttribute('aria-current',String(Number(row.dataset.case)===active.number));
  maxY=Math.max(4,4*Math.ceil(Math.max(...active.ik.series_mm,...active.rl.series_mm)/4));plot();
}
video.addEventListener('loadeddata',()=>{clipReady=true;$('#status').hidden=true;plot()});
video.addEventListener('error',()=>{$('#status').hidden=false;$('#status').textContent='无法读取当前回放';});
video.addEventListener('timeupdate',plot);video.addEventListener('seeked',plot);
canvas.addEventListener('click',e=>{if(clipReady)video.currentTime=6*Math.min(1,Math.max(0,(e.offsetX-36)/(canvas.clientWidth-60)));});
new ResizeObserver(plot).observe(canvas);
$('#speed').onchange=()=>{video.defaultPlaybackRate=Number($('#speed').value);video.playbackRate=video.defaultPlaybackRate};
$('#case').onchange=()=>show(Number($('#case').value));
async function init(){
  const response=await fetch('metrics.json');
  if(!response.ok) throw new Error('metrics');
  const data=await response.json();cases=data.cases;hz=data.hz;
  for(const c of cases){
    $('#case').add(new Option(pad(c.number),c.number));
    const row=$('#all-cases').insertRow();row.dataset.case=c.number;
    const btn=document.createElement('button');btn.textContent=pad(c.number);
    btn.onclick=()=>{show(c.number);$('#case-title').scrollIntoView({block:'start'})};
    const diff=c.rl.mean_mm-c.ik.mean_mm;
    cells(row,[btn,pad(c.source_id),fmt(c.ik.mean_mm)+' mm',fmt(c.rl.mean_mm)+' mm',(diff>0?'+':'')+fmt(diff)+' mm']);
  }
  const largest=cases.reduce((a,b)=>Math.abs(b.rl.mean_mm-b.ik.mean_mm)>Math.abs(a.rl.mean_mm-a.ik.mean_mm)?b:a);
  $('#largest').onclick=()=>{show(largest.number);$('#case-title').scrollIntoView({block:'start'})};
  $('#summary').textContent='跨 30 条等长轨迹的平均位置误差：IK '+fmt(average(cases.map(c=>c.ik.mean_mm)))+' mm，RL '+fmt(average(cases.map(c=>c.rl.mean_mm)))+' mm。';
  show(Number(new URLSearchParams(location.search).get('case')));
}
init().catch(()=>{$('#status').hidden=false;$('#status').textContent='无法读取对照数据';});
