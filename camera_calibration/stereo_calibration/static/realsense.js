const el = id => document.getElementById(id);
const fmt = n => Number.isFinite(n) ? n.toFixed(3) : '—';
let action = 'open', timer, pending = null, busy = false;

function display(s) {
  el('serial').textContent = s.serial;
  el('pen-link').hidden = s.connected;
  el('stop').hidden = !s.connected;
  if (!s.connected) el('video').removeAttribute('src');
  if (s.image) el('video').src = 'data:image/jpeg;base64,' + s.image;
  el('video').hidden = !s.connected || !el('video').hasAttribute('src');
  el('phase').textContent = s.complete ? '验证结束' : !s.connected ? '相机已释放'
    : s.fit ? '独立验证' : s.running ? '自动采集' : s.training ? '已暂停' : '预览';
  el('placeholder').textContent = s.complete ? '验证结束，结果已保存' : '点击「打开相机」预览彩色画面';
  el('guide').textContent = s.connected || s.complete ? s.message : '请固定相机，准备 A4 标定板。';
  el('hold').value = s.progress || 0;
  el('corners').textContent = '内角点 ' + (s.connected ? s.corners : '—') + ' / 24';
  el('train').textContent = s.camera ? s.training + ' / ' + s.training_total : '—';
  el('check').textContent = s.camera ? s.checks + ' / ' + s.checks_total : '—';
  el('fit').textContent = s.fit ? '训练 RMS　' + fmt(s.fit.rms_px) + ' px' : '';
  el('path').textContent = s.directory || '';
  action = !s.connected ? 'open' : s.running ? 'pause' : 'start';
  el('action').textContent = !s.connected ? '打开相机' : s.running ? '暂停' :
    s.desk ? '开始桌面检查' : s.fit ? '开始验证' : s.training ? '继续采集' : '开始采集';
  if (!s.image || s.fit || !el('numbers').children.length) {
    const factory = s.camera?.K, fit = s.fit?.K;
    const rows = [['fx', 0, 0], ['fy', 1, 1], ['cx', 0, 2], ['cy', 1, 2]]
      .map(([k,i,j]) => [k, fmt(factory?.[i][j]), fmt(fit?.[i][j])]);
    const score = v => s.checks && v === null ? '失败' : fmt(v);
    rows.push(['验证 RMS', score(s.comparison?.factory), score(s.comparison?.fitted)]);
    el('numbers').replaceChildren(...rows.map(values => {
      const row = document.createElement('tr');
      for (const v of values) row.insertCell().textContent = v;
      return row;
    }));
  }
}

// Serialize button actions with frame requests, including a long fit on the last pose.
async function send(command) {
  clearTimeout(timer);
  if (busy) { pending = command; return; }
  busy = true;
  const control = command !== 'frame';
  if (control) el('action').disabled = el('stop').disabled = true;
  let connected = false;
  try {
    const response = await fetch('/api/rgb/' + command, {method: 'POST'});
    const state = await response.json();
    if (!response.ok) throw new Error(state.detail || '操作失败');
    el('alert').textContent = '';
    connected = state.connected;
    display(state);
  } catch (error) {
    pending = null;
    el('alert').textContent = error.message;
    el('video').removeAttribute('src');
    el('video').hidden = el('stop').hidden = true;
    el('action').textContent = '重新连接';
    el('phase').textContent = '连接中断';
    action = 'open';
  } finally {
    busy = false;
    el('action').disabled = el('stop').disabled = false;
    if (pending) {
      const next = pending;
      pending = null;
      if (connected) send(next);
    } else if (connected) timer = setTimeout(() => send('frame'), 45);
  }
}
el('action').onclick = () => send(action);
el('stop').onclick = () => send('close');
send('state');
