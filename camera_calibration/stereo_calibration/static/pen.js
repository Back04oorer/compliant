import {paintPreview, streamPreview, targetPixel} from './pen_preview.js';

const el = id => document.getElementById(id);
const mm = x => Number.isFinite(x) ? x.toFixed(2) + ' mm' : '—';
let current, busy = false, photo;
const phases = {
  idle: [0, '选择内参，检查右从臂', '请先结束其他顶视预览。开始时检查右臂反馈，不会移动机械臂。'],
  pivot: [0, '固定笔尖，变换笔杆朝向', '用同一个固定点，分别向前后、左右倾斜笔杆。至少记录 6 个不同姿态。每次先离开接触面，换姿态后再轻触原点。'],
  board: [1, '拍摄固定的标定板', '将笔和手臂移出画面。板子固定好以后，直到本轮结束都不能移动它或相机。'],
  train: [2, '轻触橙圈中心', '开启实时画面观察笔尖。对准后记录触点，无需重拍。请勿移动板或相机。'],
  review: [2, '确认拟合点', '如有误触可撤销。确认后将锁定手眼变换，后续验证点不再参与拟合。'],
  verify_photo: [3, '移开手臂，拍摄验证图', '保持板和相机原位。这次拍照会检查板面位移，并选取另一组角点。'],
  check: [3, '独立验证 · 轻触橙圈中心', '依次轻触未用于拟合的角点。所有验证点都会计入最终误差。'],
  final: [3, '移开手臂，复查板面', '请保持板子原位。确认没有移位后，计算各验证点的三维距离误差。'],
  invalid: [3, '板子或相机可能发生移动', '本轮原始记录已保留，不会导出可用变换。请检查固定情况和反光，再开始新一轮。'],
  done: [3, '验证完成', '已保存独立结果。误差为相机预测位置减去笔尖实测位置。请在实际工作区另作复核。'],
};

let preview;
const viewToggle = el('view-toggle');
const canPreview = () => current && !['idle', 'invalid', 'done'].includes(current.phase);

function previewLayout() {
  const on = !!preview;
  const paired = on && !!current?.photo;
  viewToggle.hidden = !canPreview();
  viewToggle.textContent = on ? '关闭实时画面' : '开启实时画面';
  viewToggle.setAttribute('aria-pressed', String(on));
  el('feed').hidden = !on;
  el('still').hidden = !current?.photo;
  el('zoom-box').hidden = !on || !targetPixel(current);
  el('drawing').hidden = on || !['idle','pivot'].includes(current?.phase);
  el('views').classList.toggle('paired', paired);
  document.querySelector('.grid').classList.toggle('wide', paired);
  if (preview?.image) paintPreview(el('live'), el('zoom'), preview.image, current);
}

function clearFrame(status) {
  el('view-status').textContent = status;
  el('live-tip').textContent = '';
  for (const c of [el('live'), el('zoom')]) c.getContext('2d').clearRect(0,0,c.width,c.height);
}

function openView() {
  if (preview || !canPreview() || document.hidden) return;
  const view = {controller:new AbortController()};
  preview = view;
  el('live-error').textContent = '';
  clearFrame('正在连接 TopCam…');
  previewLayout();
  view.done = streamPreview(view.controller.signal, (image, legacy) => {
    view.image = image;
    paintPreview(el('live'), el('zoom'), image, current);
    el('view-status').textContent = '● 实时画面';
    el('live-tip').textContent = legacy ? '蓝圈、绿点是内参辅助线，仅对准橙色准星' :
      targetPixel(current) ? '橙色准星固定在定格位置' : 'TopCam · 640 × 480';
    clearTimeout(view.timeout);
    view.timeout = setTimeout(() => {
      view.image = null;
      clearFrame('画面更新延迟，等待新帧…');
    }, 1200);
  }).catch(err => {
    el('live-error').textContent = '实时画面已关闭。' + err.message;
  }).finally(() => {
    clearTimeout(view.timeout);
    preview = null;
    previewLayout();
  });
}

async function closeView() {
  if (!preview) return;
  preview.controller.abort();
  clearFrame('正在释放相机…');
  await preview.done;
}

viewToggle.onclick = async () => {
  viewToggle.blur();
  if (preview) await closeView();
  else openView();
};
document.addEventListener('visibilitychange', () => { if (document.hidden) closeView(); });

function addButton(text, action, primary = false) {
  const b = document.createElement('button');
  b.type = 'button';
  b.textContent = text;
  b.dataset.action = action;
  if (primary) b.className = 'primary';
  b.onclick = () => {
    if (action === 'accept_tcp_error' &&
        !confirm(current.issue + '\n\n请确认笔没有滑动或重新夹持。偏差可能影响后续触点定位，报告将保留警告。\n仅本轮接受当前误差并继续？')) return;
    if (action === 'resume' &&
        !confirm('确认笔与夹爪的相对位置没有变化？\n将复制原有姿态继续标定，原始记录保持不变。')) return;
    send(action);
  };
  el('actions').append(b);
}

async function draw(s) {
  const canvas = el('image');
  canvas.hidden = true;
  if (!s.photo) return;
  if (photo?.name !== s.photo.file) {
    const img = new Image();
    img.src = '/api/pen/image/' + encodeURIComponent(s.photo.file);
    await img.decode();
    photo = {name: s.photo.file, img};
  }
  const ctx = canvas.getContext('2d');
  ctx.drawImage(photo.img, 0, 0);
  const ids = s[s.role + '_ids'];
  for (const [index, id] of s.photo.ids.entries()) {
    const order = ids.indexOf(id);
    if (order === -1) continue;
    const [x,y] = s.photo.pixels[index];
    const target = id === s.target;
    ctx.beginPath();
    ctx.arc(x, y, target ? 11 : 3, 0, 2 * Math.PI);
    ctx.strokeStyle = '#10241d';
    ctx.lineWidth = target ? 6 : 4;
    ctx.stroke();
    ctx.strokeStyle = target ? '#ff8a16' : order < s[s.role] ? '#43f296' : '#80ceff';
    ctx.lineWidth = target ? 4 : 2;
    ctx.stroke();
    if (target) {
      ctx.fillStyle = '#ff8a16';
      ctx.fillRect(x-1.5, y-1.5, 3, 3);
    }
  }
  canvas.hidden = false;
}

function metrics(s) {
  const list = el('metrics');
  list.replaceChildren();
  const row = (key, value) => {
    const k = document.createElement('dt'), v = document.createElement('dd');
    k.textContent=key; v.textContent=value;
    list.append(k,v);
  };
  const src = s.intrinsics || s.choices?.find(v => v.run === el('run').value);
  el('source').textContent = src ? src.run + ' · 验证 ' + src.checked_rms_px.toFixed(3) + ' px' : '';
  row('笔尖姿态', String(s.pivot || 0));
  if (s.tcp) {
    row('笔尖 RMS',mm(s.tcp.rms_mm));
    row('笔尖最大偏差',mm(s.tcp.max_mm));
    row('法兰内偏移',s.tcp.tip_flange_mm.map(x => x.toFixed(1)).join(' / ') + ' mm');
  }
  row('拟合触点',(s.train || 0) + ' / ' + (s.train_ids?.length || '—'));
  row('验证触点',(s.check || 0) + ' / ' + (s.check_ids?.length || '—'));
  if (s.fit) row('拟合 RMS',mm(s.fit.rms_mm));
  if (s.drift) row('板面位移中位数',s.drift.median_px.toFixed(2)+' px');
  if (s.validation) {
    row('验证 RMS',mm(s.validation.rms_mm));
    row('最大误差',mm(s.validation.max_mm));
  }
  el('path').textContent = (s.directory || '') + (s.phase === 'done' ? '/result.json' : '');
  el('details').hidden = !s.validation;
  el('rows').replaceChildren();
  s.validation?.ids.forEach((id,i) => {
    const row = el('rows').insertRow();
    row.insertCell().textContent = id;
    for (const n of [...s.validation.delta_xyz_mm[i],s.validation.errors_mm[i]]) {
      row.insertCell().textContent = n.toFixed(2);
    }
  });
}

async function display(s) {
  const p = s.phase;
  const [stage,title,info] = phases[p];
  document.querySelectorAll('nav span').forEach((e,i) => {
    e.className = i === stage ? 'active' : i < stage ? 'past' : '';
  });
  el('serial').textContent = s.serial;
  el('title').textContent = title;
  el('info').textContent = info;
  el('chooser').hidden = p !== 'idle';
  el('reset').hidden = p === 'idle';
  if (!canPreview()) await closeView();
  previewLayout();
  el('badge').textContent = p === 'pivot' ? s.pivot + ' 个姿态' :
    s.target != null ? '角点 ID ' + s.target + '　' + (s[s.role]+1) + ' / ' + s[s.role+'_ids'].length :
    p === 'done' ? '验证 ' + mm(s.validation.rms_mm) : '右从臂 · 只读';
  el('legend').textContent = s.photo ? '定格图　橙圈为当前点，绿色为已记录，蓝色为待采集。' : '';
  const accepted = s.tcp?.accepted_warning;
  el('warning').textContent = accepted ? '本轮已接受超标误差。' + accepted.message : s.issue || '';
  el('actions').replaceChildren();
  if (p === 'idle') {
    el('run').replaceChildren(...s.choices.map(v => new Option(v.run, v.run)));
    el('run').onchange = () => metrics(s);
    if (s.resume) {
      el('run').value = s.resume.run;
      addButton('恢复上次 ' + s.resume.count + ' 个姿态','resume',true);
      const resume = el('actions').lastElementChild;
      const updateResume = () => {
        resume.hidden = el('run').value !== s.resume.run;
        el('warning').textContent = resume.hidden ? '' : '上次未完成的笔尖标定 · ' + s.resume.name + '。仅在没有重新夹笔或滑动时恢复。';
        metrics(s);
      };
      el('run').onchange = updateResume;
      updateResume();
    }
    if (s.choices.length) addButton(s.resume ? '重新采集' : '开始笔尖标定','start',!s.resume);
    else el('warning').textContent = '没有匹配的已验证内参，请先在 RGB 内参页完成标定和验证。';
    addButton('刷新','state');
  }
  metrics(s);
  await draw(s);
  if (p === 'pivot') {
    addButton('记录姿态','record',true);
    if (s.tcp && !s.issue) addButton('确认 TCP','confirm');
    if (s.can_accept_tcp_error) addButton('接受当前误差，继续标定','accept_tcp_error');
    if (s.tcp && s.issue && s.can_accept_tcp_error === undefined) {
      el('warning').textContent += ' 当前服务仍是旧版，请在标定终端按 Ctrl+C 后重新选 7，回到笔尖页恢复姿态。';
    }
  }
  if (p === 'train' || p === 'check') addButton('记录当前触点','record',true);
  if (p === 'review') addButton('锁定拟合结果','confirm',true);
  if (['board','verify_photo','final'].includes(p)) addButton(p==='final'?'拍照并出报告':'拍照','photo',true);
  if (p === 'train' && !s.train) addButton('重拍板面','photo');
  if (['pivot','train','check'].includes(p) && s[p] || ['review','final'].includes(p)) addButton('撤销上一次','undo');
  if (s.photo && s.photo.ids.length < 24 && p !== 'invalid') {
    el('warning').textContent += ' 只检测到 ' + s.photo.ids.length + ' / 24 个角点。本轮仅使用实际可见的点。';
  }
  el('notice').hidden = ['done','invalid'].includes(p);
}

async function send(action) {
  if (busy) return;
  busy = true;
  el('error').textContent = '';
  document.querySelectorAll('button,select').forEach(e => e.disabled=true);
  el('info').textContent = action==='photo' ? '正在拍摄，请保持板面无遮挡…' :
      action==='record' ? '正在读取反馈，请保持不动…' : '正在处理…';
  const reconnect = action === 'photo' && !!preview && !preview.controller.signal.aborted;
  try {
    if (action === 'photo' || action === 'reset') await closeView();
    const r = await fetch('/api/pen/'+action, {method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({revision:current?.revision || '', run:el('run').value,
        resume:action==='resume' ? current.resume.sha256 : undefined})});
    const s = await r.json();
    if (!r.ok) throw new Error(s.detail || '请求失败');
    current = s;
    await display(s);
  } catch (err) {
    el('error').textContent=err.message;
    el('info').textContent=current ? phases[current.phase][2] : '请检查标定服务。';
    if (!el('actions').childElementCount) addButton('刷新','state');
  } finally {
    document.querySelectorAll('button,select').forEach(e => e.disabled=false);
    busy=false;
    if (reconnect) openView();
  }
}
el('reset').onclick=()=>{
  if (confirm('已保存的记录会保留。结束后需从笔尖重新采集，确认结束？')) send('reset');
};
document.addEventListener('keydown', e=>{
  if (e.code !== 'Space' || e.target.closest('select, button')) return;
  e.preventDefault();
  if (!e.repeat && !busy && document.querySelector('[data-action="record"]')) send('record');
});
send('state');
