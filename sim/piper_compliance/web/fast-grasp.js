'use strict';

const $ = selector => document.querySelector(selector);
const number = new Intl.NumberFormat('zh-CN');
const dateTime = new Intl.DateTimeFormat('zh-CN', {dateStyle: 'short', timeStyle: 'short'});
const phases = {
  starting: '准备中', initial_eval: '初始评估', warmup: '预热中', training: '训练中',
  final_eval: '最终评估', complete: '已完成', interrupted: '已中断', failed: '训练异常',
  stale: '进度未更新', unknown: '状态未记录'
};
const activePhases = new Set(['starting', 'initial_eval', 'warmup', 'training', 'final_eval']);
const cameras = {frame: ['frame.jpg', '斜侧相机'], top_frame: ['top.jpg', '桌面俯视']};
const sceneLabels = {'d435-right': '新场景 · D435i 顶视右臂',
  'd435-right-cube': '新场景 · D435i 顶视右臂 · 40 mm R3 方块'};
const changeLabels = {
  arm_controller: '机械臂底层',
  task: '抓取任务', scene: '仿真场景', layout_scale: '摆位范围', lift_target_m: '抬升目标', contact_region: '接触区域', start: '初始姿态',
  reward: '奖励函数', liftoff_clearance_m: '离桌奖励门槛', contact_bonus: '抓稳奖励', liftoff_bonus: '离桌奖励',
  time_cost_per_s: '每秒时间惩罚', drift_deadband_m: '漂移惩罚阈值', drift_cost_per_m_s: '漂移惩罚权重'
};
const card = $('#run');
let selection = new URL(window.location.href).searchParams.get('run');
let generation = 0;
let refreshTimer;
let catalogSignature = null;
let state = {available: false};
let sessionKey = null;
let detailsSignature = null;
let connected = false;
let clips = new Map();
const collapsedBranches = new Set();

function runUrl(path, id) {
  return id == null ? path : path + '?' + new URLSearchParams({run: id});
}

function updateSelection() {
  $('#follow-run').setAttribute('aria-pressed', String(selection == null));
  for (const button of $('#run-list').querySelectorAll('[data-run]')) {
    button.setAttribute('aria-current', String(button.dataset.run === (selection ?? state.id)));
  }
}

function chooseRun(id) {
  if (id === selection) return;
  selection = id;
  const url = new URL(window.location.href);
  if (id == null) url.searchParams.delete('run');
  else url.searchParams.set('run', id);
  window.history.replaceState(null, '', url);
  state = {available: false};
  sessionKey = null;
  resetSession(state);
  $('#instructions').hidden = true;
  $('#empty-title').textContent = '正在读取训练';
  updateSelection();
  clearTimeout(refreshTimer);
  refresh(++generation);
}

function trainingTree(entries) {
  const nodes = new Map(entries.map((run, index) => [run.id, {run, index, children: [], parent: null}]));
  for (const node of nodes.values()) {
    const parent = nodes.get(node.run.parent);
    if (!parent) continue;
    let ancestor = parent;
    while (ancestor && ancestor !== node) ancestor = ancestor.parent;
    if (ancestor === node) continue; // Keep inconsistent legacy lineage visible as a root.
    node.parent = parent;
    parent.children.push(node);
  }
  return [...nodes.values()].filter(node => !node.parent).map(renderTrainingNode);
}

function setBranchExpanded(toggle, children, expanded) {
  toggle.setAttribute('aria-expanded', String(expanded));
  const name = toggle.closest('.tree-entry').querySelector('[data-run]').textContent;
  toggle.setAttribute('aria-label', (expanded ? '收起 ' : '展开 ') + name + ' 的分支');
  children.hidden = !expanded;
}

function changeValue(field, value) {
  switch (field) {
    case 'scene': return {original: '原场景', ...sceneLabels}[value] ?? value;
    case 'task': return {grasp5: '抬高 5 cm', lift20: '抬高 20 cm', tcp_tracking: '末端跟踪'}[value] ?? value;
    case 'layout_scale': return number.format(value) + '×';
    case 'lift_target_m':
    case 'liftoff_clearance_m': return number.format(value * 100) + ' cm';
    case 'drift_deadband_m': return number.format(value * 1000) + ' mm';
    case 'contact_region': return {whole_finger: '整根夹指', inner_pad: '内侧夹面'}[value] ?? value;
    default: return value;
  }
}

function renderChanges(changes) {
  const groups = [];
  for (const [category, label] of [['task', '任务变体'], ['reward', '奖励调整']]) {
    if (!changes?.[category]?.length) continue;
    const group = document.createElement('div');
    group.className = 'run-change';
    group.dataset.category = category;
    const badge = document.createElement('span');
    badge.className = 'run-change-label';
    badge.textContent = label;
    const summary = document.createElement('span');
    summary.textContent = changes[category].map(({field, before, after}) =>
      changeLabels[field] + ' ' + changeValue(field, before) + ' → ' + changeValue(field, after)).join(' · ');
    group.append(badge, summary);
    groups.push(group);
  }
  return groups;
}

function renderTrainingNode(node) {
  const {run} = node;
  const item = document.createElement('li');
  const row = document.createElement('div');
  row.className = 'tree-row';
  row.dataset.runRow = run.id;
  const entry = document.createElement('div');
  entry.className = 'tree-entry';
  const name = document.createElement('div');
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'run-link';
  button.dataset.run = run.id;
  button.textContent = run.name;
  const label = document.createElement('small');
  const labels = [changeValue('task', run.task),
    run.group === 'custom' ? '指定目录' : run.group];
  label.textContent = labels.join(' · ');
  name.append(button);
  if (sceneLabels[run.scene]) {
    const tag = document.createElement('span');
    tag.className = 'scene-tag';
    tag.textContent = sceneLabels[run.scene];
    name.append(tag);
  }
  name.append(label);
  if (run.checkpoint) {
    const source = document.createElement(run.parent ? 'a' : 'span');
    source.className = 'checkpoint-tag';
    const checkpoint = document.createElement('code');
    checkpoint.textContent = [run.source_name, run.checkpoint].filter(Boolean).join('/');
    source.append('续训自 ', checkpoint);
    if (run.parent) {
      source.href = runUrl(window.location.pathname, run.parent);
      source.dataset.sourceRun = run.parent;
      source.dataset.sourceFor = run.id;
    } else {
      source.title = '缺少来源训练记录';
    }
    name.append(source);
  }
  name.append(...renderChanges(run.changes));

  const badge = document.createElement('span');
  badge.className = 'phase';
  badge.dataset.active = String(activePhases.has(run.phase));
  badge.textContent = phases[run.phase] || phases.unknown;
  const steps = document.createElement('span');
  steps.className = 'tree-steps';
  steps.textContent = run.steps == null ? '—' : number.format(run.steps) + ' 步';
  const recorded = document.createElement('time');
  recorded.className = 'tree-date';
  const date = new Date(run.started_at * 1000);
  recorded.dateTime = date.toISOString();
  recorded.textContent = dateTime.format(date);
  row.append(entry, badge, steps, recorded);
  item.append(row);

  if (node.children.length) {
    const children = document.createElement('ul');
    children.id = 'run-children-' + node.index;
    children.className = 'tree-children';
    children.setAttribute('role', 'list');
    const toggle = document.createElement('button');
    toggle.type = 'button';
    toggle.className = 'tree-toggle';
    toggle.dataset.branch = run.id;
    toggle.setAttribute('aria-controls', children.id);
    entry.append(toggle, name);
    children.append(...node.children.map(renderTrainingNode));
    item.append(children);
    setBranchExpanded(toggle, children, !collapsedBranches.has(run.id));
  } else {
    const leaf = document.createElement('span');
    leaf.className = 'tree-leaf';
    leaf.setAttribute('aria-hidden', 'true');
    entry.append(leaf, name);
  }
  return item;
}

async function refreshCatalog() {
  try {
    const response = await fetch('/api/fast-grasp/runs', {cache: 'no-store'});
    if (!response.ok) throw new Error(String(response.status));
    const entries = await response.json();
    const signature = JSON.stringify(entries);
    if (signature !== catalogSignature) {
      const focused = document.activeElement?.dataset;
      const list = $('#run-list');
      list.replaceChildren(...trainingTree(entries));
      const control = [...list.querySelectorAll('button, a[data-source-run]')].find(control =>
        (focused?.run && control.dataset.run === focused.run) ||
        (focused?.branch && control.dataset.branch === focused.branch) ||
        (focused?.sourceFor && control.dataset.sourceFor === focused.sourceFor));
      control?.focus({preventScroll: true});
      catalogSignature = signature;
    }
    $('#run-tree').hidden = !entries.length;
    $('#runs-message').hidden = !!entries.length;
    $('#runs-message').textContent = '暂无训练记录';
    updateSelection();
  } catch {
    if (catalogSignature == null) $('#runs-message').textContent = '暂时无法读取训练记录，正在重试';
  }
  setTimeout(refreshCatalog, 3000);
}

function cameraFrame(force = false) {
  if (state.details?.config.task === 'tcp_tracking') return;
  const run = state.runs.pose;
  const view = card.dataset.view;
  const img = card.querySelector('img');
  if ($('#camera-source').value === 'policy' && run.preview_steps != null) {
    const stream = runUrl('/media/policy/' + (view === 'frame' ? 'side' : 'top') + '.mjpg', state.id);
    if (img.dataset.url !== stream) {
      img.dataset.url = stream;
      img.src = stream;
    }
    return;
  }
  const stamp = run[view];
  if (!stamp) {
    img.removeAttribute('src');
    delete img.dataset.url;
    return;
  }
  if (!force && !img.complete && !img.dataset.url?.includes('.mjpg?')) return;
  const url = runUrl('/media/fast-grasp/pose/' + cameras[view][0], state.id) + '&t=' + stamp;
  if (force || img.dataset.url !== url) {
    img.dataset.url = url;
    img.src = url;
  } else if (run.phase === 'training' || run.phase === 'warmup') {
    img.src = url + '&tick=' + Date.now();
  }
}

function selectView(view) {
  card.dataset.view = view;
  for (const button of card.querySelectorAll('[data-view]')) {
    button.setAttribute('aria-pressed', String(button.dataset.view === view));
  }
  card.querySelector('[data-camera]').textContent = cameras[view][1];
  cameraFrame(true);
}

function resetSession(next) {
  $('#clip').replaceChildren();
  clips.clear();
  $('#player').removeAttribute('src');
  $('#player').load();
  $('#replays').hidden = true;
  $('#empty').hidden = next.available;
  $('#trend').hidden = !next.available;
  card.hidden = !next.available;
  const img = card.querySelector('img');
  img.removeAttribute('src');
  delete img.dataset.url;
  const tracking = next.details?.config.task === 'tcp_tracking';
  const video = $('#tracking-video');
  video.removeAttribute('src');
  video.load();
  card.querySelector('.camera').hidden = tracking;
  $('#tracking-camera').hidden = !tracking;
  $('#grasp-results').hidden = tracking;
  $('#tracking-results').hidden = !tracking;
  $('#tracking-pair-link').hidden = next.id !== 'tcp_tracking/lift20_domain_03';
  $('.page-title h1').textContent = tracking ? '机械臂末端跟踪训练' : '桌面抓取训练';
  const newScene = sceneLabels[next.details?.config.scene];
  $('.page-title p').textContent = newScene || (tracking ? 'MuJoCo Warp / TCP PPO' : 'MuJoCo / Pose PPO');
  $('#trend h2').textContent = newScene ? '新场景训练趋势' : '训练趋势';
  $('#replays h2').textContent = newScene ? '新场景训练回放' : '训练回放';
  $('#metric').replaceChildren(...(tracking
    ? [['pos_mm', '平均位置误差'], ['p95_mm', '位置误差 P95'], ['yaw_deg', '平均偏航误差'], ['tilt_deg', '平均倾斜误差']]
    : [['contact', '双指接触率'], ['success', '抓稳率'], ['lift', '最高有效抬升']]
  ).map(([value, label]) => new Option(label, value)));
  if (next.available) selectView('frame');
}

function updateDetails(run) {
  card.querySelector('[data-desc]').textContent = [state.session,
    run.envs && run.envs + ' 个并行环境', run.device?.toUpperCase(),
    run.seed != null && 'Seed ' + run.seed].filter(Boolean).join(' · ');
  const target = Math.round((run.lift_target_m || .05) * 100);
  const title = state.details.config.task === 'tcp_tracking'
    ? 'TCP PPO · 七轴末端跟踪' : 'Pose PPO · 抬高 ' + target + ' cm';
  card.querySelector('[data-name]').textContent = sceneLabels[state.details.config.scene] ? '新场景 · ' + title : title;
  const details = state.details;
  const signature = JSON.stringify(details);
  if (signature === detailsSignature) return;
  detailsSignature = signature;
  const source = details.source_checkpoint;
  $('#source-checkpoint').textContent = source?.path || (details.source_known ? '从头训练' : '未记录');
  const parent = $('#parent-run');
  parent.hidden = !source?.parent;
  parent.dataset.run = source?.parent || '';
  parent.textContent = source?.parent_name ? '查看来源训练 · ' + source.parent_name : '';
  const changeGroups = renderChanges(details.changes);
  const missingSourceConfig = source && !details.changes;
  $('#run-changes').hidden = !changeGroups.length && !missingSourceConfig;
  $('#run-changes dd').replaceChildren(...(missingSourceConfig ? ['缺少来源训练配置'] : changeGroups));
  const command = details.command?.map(arg => /^[\w./:=+-]+$/.test(arg) ? arg :
    "'" + arg.replaceAll("'", "'\"'\"'") + "'").join(' ');
  $('#run-command').hidden = !command;
  $('#run-command code').textContent = command || '';
  $('#run-cwd').hidden = !details.cwd;
  $('#run-cwd code').textContent = details.cwd || '';
  $('#run-config').textContent = JSON.stringify(details.config, null, 2);
}

function updateCard(run) {
  const set = (selector, value) => { card.querySelector(selector).textContent = value; };
  const fraction = run.training_seconds ? (run.elapsed_s || 0) / run.training_seconds :
    (run.steps - state.start) / Math.max(1, state.target - state.start);
  const progress = Math.min(1, Math.max(0, fraction));
  const percent = (100 * progress).toFixed(1) + '%';
  set('.phase', phases[run.phase] || '等待中');
  card.querySelector('.phase').dataset.active = String(activePhases.has(run.phase));
  set('[data-step]', number.format(run.steps));
  set('[data-percent]', percent);
  card.querySelector('progress').value = progress;
  set('.progress-note', run.training_seconds ?
    '已训练 ' + ((run.elapsed_s || 0) / 60).toFixed(1) + ' / ' + (run.training_seconds / 60) + ' 分钟' :
    '目标 ' + number.format(state.target) + ' 步');
  set('[data-rate]', run.rate > 0 ? number.format(Math.round(run.rate)) + ' 步/秒' : '—');
  set('[data-episodes]', number.format(run.episodes || 0));
  if (state.details.config.task === 'tcp_tracking') {
    const last = run.trend.at(-1);
    set('[data-pos]', last ? last.pos_mm.toFixed(2) + ' mm' : '—');
    set('[data-yaw]', last ? last.yaw_deg.toFixed(2) + '°' : '—');
    set('[data-tilt]', last ? last.tilt_deg.toFixed(2) + '°' : '—');
    const result = run.tracking_eval;
    set('#tracking-heldout', result ? '独立测试 ' + result.policy.episodes + ' 回合 · 平均位置误差：保持初始关节目标 '
      + result.hold.pos_mm.toFixed(2) + ' mm，最终策略 ' + result.policy.pos_mm.toFixed(2)
      + ' mm；最终 P95 ' + result.policy.p95_mm.toFixed(2) + ' mm。' : '等待独立测试');
    const config = state.details.config;
    $('#tracking-domain').hidden = config.domain !== 'lift20_workspace';
    if (config.domain === 'lift20_workspace') {
      set('#tracking-domain', 'Lift20 双倍摆位范围 · ' + number.format(config.occupied_reset_cells)
        + ' 个空间与偏航分区。每拍各轴位移上限 8 mm，偏航上限 0.035 rad。');
    }
    const transfer = result?.lift20_transfer;
    $('#tracking-transfer').hidden = !transfer;
    if (transfer) {
      const bounds = transfer.successful_tcp_bounds;
      if (bounds) {
        const axes = ['X', 'Y', 'Z'].map((axis, i) => axis + ' ' + (bounds[0][i]*100).toFixed(1)
          + ' 至 ' + (bounds[1][i]*100).toFixed(1) + ' cm');
        $('#tracking-domain').textContent += ' 原控制器成功回合的夹爪范围：' + axes.join('，') + '。';
      }
      const grid = transfer.calibration_grid;
      set('#tracking-transfer', '原抓取任务 · 相同的 ' + transfer.paths + ' 个摆位，冻结上层 PPO。原 IK '
        + transfer.ik_success + ' 次成功，局部跟踪器 ' + transfer.local_success + ' 次，扩大范围后 '
        + transfer.expanded_success + ' 次。单独回放末端路径时，平均位置误差从 '
        + transfer.local.pos_mm.toFixed(2) + ' mm 变为 ' + transfer.expanded.pos_mm.toFixed(2) + ' mm。'
        + (grid ? ' 标定与边界摆位：原 IK ' + grid.ik + '/' + grid.layouts + '，新控制器 ' + grid.expanded + '/' + grid.layouts + '。' : ''));
    }
    const continuation = result?.continuation_test;
    $('#tracking-continuation').hidden = !continuation;
    if (continuation) {
      set('#tracking-continuation', '与父权重对比 · 连续 ' + continuation.seconds
        + ' 秒，第十轮平均位置误差 ' + continuation.parent_mm.toFixed(2) + ' → '
        + continuation.current_mm.toFixed(2) + ' mm。同一组 ' + continuation.layouts
        + ' 个摆位，抬升成功 ' + continuation.parent_success + ' → ' + continuation.current_success + ' 次。');
    }
    const video = $('#tracking-video');
    video.hidden = !run.replay;
    $('#tracking-wait').hidden = !!run.replay;
    if (run.replay && !video.hasAttribute('src')) video.src = runUrl('/media/fast-grasp/tracking.webm', state.id);
    return;
  }
  card.querySelector('[data-liftoff-row]').hidden = run.liftoff_episodes == null;
  set('[data-liftoff]', run.recent.n ? run.liftoff_episodes + ' / ' + run.recent.n : '—');
  set('[data-grasp-time]', run.first_grasp_s == null ? '—' : run.first_grasp_s.toFixed(3) + ' 秒');
  const contactLabel = run.contact_region === 'inner_pad' ? '双指内侧接触率' : '双指接触率（整指）';
  set('[data-contact-label]', contactLabel);
  $('#metric option[value="contact"]').textContent = contactLabel;
  const innerEval = card.querySelector('[data-inner-eval]');
  innerEval.hidden = !run.inner_contact_eval;
  if (run.inner_contact_eval) {
    const e = run.inner_contact_eval;
    innerEval.textContent = '最终策略内侧复评 · 双指内侧接触 ' + e.contacts + ' / ' + e.episodes +
      '，持续 60 ms ' + e.stable + ' / ' + e.episodes + '，抬升成功 ' + e.successes + ' / ' + e.episodes;
  }
  set('#grasp-results .window', '最近 ' + run.recent.n + ' 回合');
  for (const metric of ['contact', 'success', 'lift']) {
    const value = run.recent[metric];
    set('[data-' + metric + ']', value == null ? '—' : value.toFixed(1) + (metric === 'lift' ? ' mm' : '%'));
  }
  const paired = run.paired_lifts;
  const pairedBox = card.querySelector('[data-paired]');
  pairedBox.hidden = !paired;
  if (paired) {
    const drift = paired.both ? '。双方均离桌的 ' + paired.both + ' 个摆位，最大 XY 漂移中位数从 ' +
      paired.old_cm.toFixed(1) + ' cm 变为 ' + paired.new_cm.toFixed(1) + ' cm' : '';
    pairedBox.textContent = '同一组 ' + paired.count + ' 个摆位，成功从 ' + paired.old_held + ' 次变为 ' +
      paired.new_held + ' 次，夹持越界从 ' + paired.old_exits + ' 次变为 ' + paired.new_exits + ' 次' + drift + '。';
  }
  const evaluation = run.evaluation;
  set('#grasp-results .heldout', evaluation.n ? '独立摆位评估 · ' + evaluation.held + ' / ' + evaluation.n + ' 次完成抬升（评估权重 ' +
    number.format(evaluation.steps) + ' 步）' : '等待独立摆位评估');
  card.querySelector('button[data-view="top_frame"]').disabled =
    !run.top_frame && !($('#camera-source').value === 'policy' && run.preview_steps != null);
  card.querySelector('.camera-foot > span').textContent =
    ['complete', 'stale', 'interrupted', 'failed', 'final_eval'].includes(run.phase) && run.frame
      ? '环境 0 · 最后采样帧' : '并行环境 0';
  const source = $('#camera-source');
  source.options[0].disabled = run.preview_steps == null;
  source.options[1].disabled = !run.frame;
  $('#camera-message').textContent = activePhases.has(run.phase) && state.details.config.live !== false ?
    '等待训练采样画面' : '这次训练没有保存相机画面';
  if (!run.frame && run.preview_steps != null) source.value = 'policy';
  if (source.value === 'policy' && run.preview_steps != null) {
    card.querySelector('.camera-foot > span').textContent =
      '独立评估环境 · 权重 ' + number.format(run.preview_steps) + ' 步';
  } else if (source.value === 'policy') {
    card.querySelector('.camera-foot > span').textContent = '训练采样 · 等待策略演示';
  }
  cameraFrame();
}

function plot() {
  if (!state.available) return;
  const canvas = $('#curve'), metric = $('#metric').value;
  const run = state.runs.pose, points = run.trend;
  const tracking = state.details.config.task === 'tcp_tracking';
  const xField = tracking ? 'steps' : 'episode';
  const unit = tracking ? (metric.endsWith('_mm') ? ' mm' : '°') : (metric === 'lift' ? ' mm' : '%');
  $('#trend .legend small').textContent = tracking ? '横轴 · 训练环境步' : '横轴 · 完整回合数';
  $('#trend-note').textContent = tracking ? '相同的 64 个验证回合，使用确定性策略' : run.trend_sampled ? '按 32 个回合分组，抽样显示并保留最新一组' :
    '按 32 个回合分组，包含当前分组';
  $('#chart-wait').hidden = points.length > 0;
  canvas.hidden = points.length === 0;
  if (canvas.hidden || !canvas.clientWidth) return;
  const width = canvas.clientWidth, height = canvas.clientHeight, scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const ctx = canvas.getContext('2d');
  ctx.scale(scale, scale);
  const end = points.reduce((max, p) => Math.max(max, p[xField]), 1);
  const top = tracking || metric === 'lift' ? points.reduce((max, p) => Math.max(max, p[metric]), 1) : 100;
  const left = 57, bottom = height - 30, chartWidth = width - left - 24, chartHeight = bottom - 12;
  ctx.font = '12px Inter, system-ui, sans-serif';
  ctx.fillStyle = '#536660';
  for (let i = 0; i <= 4; i++) {
    const y = bottom - chartHeight * i / 4;
    ctx.strokeStyle = '#e0e6e2';
    ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(width - 24, y); ctx.stroke();
    ctx.fillText(Math.round(top * i / 4) + unit, 12, y + 4);
  }
  ctx.textAlign = 'center';
  const ticks = Math.min(4, end);
  for (let i = 0; i <= ticks; i++) {
    const episode = Math.round(end * i / ticks);
    ctx.fillText(number.format(episode), left + episode / end * chartWidth, bottom + 19);
  }
  ctx.strokeStyle = '#116c61';
  ctx.fillStyle = ctx.strokeStyle;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  let x, y;
  points.forEach((point, index) => {
    x = left + chartWidth * point[xField] / end;
    y = bottom - chartHeight * point[metric] / top;
    if (index) ctx.lineTo(x, y); else ctx.moveTo(x, y);
  });
  ctx.stroke();
  if (x != null) { ctx.beginPath(); ctx.arc(x, y, 3.5, 0, Math.PI * 2); ctx.fill(); }
}

function playSelected() {
  const item = clips.get($('#clip').value);
  if (!item) return;
  const player = $('#player');
  if (player.getAttribute('src') !== item.url) player.src = item.url;
  $('#clip-info').textContent = number.format(item.end) + ' 步 · ' + (item.success ? '已抓稳' : '未抓稳') +
    ' · 有效抬升 ' + item.lift.toFixed(1) + ' mm';
}

function updateClips() {
  const items = state.runs.pose.clips.map(item => ({...item, url: runUrl(item.url, state.id)}));
  $('#replays').hidden = !items.length;
  if (items.length === clips.size && items.every(item => clips.has(item.url))) return;
  const select = $('#clip'), old = select.value;
  clips = new Map(items.map(item => [item.url, item]));
  select.replaceChildren(...items.map(item => new Option('第 ' + item.rank + ' 名', item.url)));
  if (clips.has(old)) select.value = old;
  playSelected();
}

async function refresh(requestGeneration = generation) {
  try {
    const response = await fetch(runUrl('/api/fast-grasp', selection), {cache: 'no-store'});
    if (!response.ok) throw new Error(String(response.status));
    const next = await response.json();
    if (requestGeneration !== generation) return;
    state = next;
    const nextKey = state.available ? state.id : '';
    if (nextKey !== sessionKey) { resetSession(state); sessionKey = nextKey; }
    updateSelection();
    if (state.available) {
      updateDetails(state.runs.pose);
      updateCard(state.runs.pose);
      plot();
      updateClips();
    } else {
      $('#empty-title').textContent = selection == null ? '等待训练' : '这条训练记录已不可用';
      $('#instructions').hidden = selection != null;
    }
    connected = true;
    $('#sync').textContent = '服务已连接';
    $('#clock').textContent = new Date().toLocaleTimeString('zh-CN', {hour12: false});
  } catch {
    if (requestGeneration !== generation) return;
    connected = false;
    $('#sync').textContent = '连接中断，正在重试';
    if (!state.available) $('#empty-title').textContent = '等待连接训练服务';
  }
  $('#sync').dataset.connected = String(connected);
  refreshTimer = setTimeout(refresh, 1000);
}

for (const button of card.querySelectorAll('button[data-view]')) {
  button.addEventListener('click', () => selectView(button.dataset.view));
}
card.querySelector('img').addEventListener('error', event => {
  event.target.removeAttribute('src');
  delete event.target.dataset.url;
});
$('#camera-source').addEventListener('change', () => updateCard(state.runs.pose));
$('#follow-run').addEventListener('click', () => chooseRun(null));
$('#run-list').addEventListener('click', event => {
  const source = event.target.closest('a[data-source-run]');
  if (source) {
    if (event.button === 0 && !event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey) {
      event.preventDefault();
      chooseRun(source.dataset.sourceRun);
    }
    return;
  }
  const toggle = event.target.closest('button[data-branch]');
  if (toggle) {
    const expanded = toggle.getAttribute('aria-expanded') === 'false';
    if (expanded) collapsedBranches.delete(toggle.dataset.branch);
    else collapsedBranches.add(toggle.dataset.branch);
    setBranchExpanded(toggle, document.getElementById(toggle.getAttribute('aria-controls')), expanded);
    return;
  }
  const row = event.target.closest('[data-run-row]');
  if (row) chooseRun(row.dataset.runRow);
});
$('#parent-run').addEventListener('click', event => chooseRun(event.currentTarget.dataset.run));
$('#clip').addEventListener('change', playSelected);
$('#metric').addEventListener('change', plot);
new ResizeObserver(plot).observe($('#trend'));
for (const replayLink of document.querySelectorAll('#grasp-replay-link, #d435-replay-link, #cube-replay-link, #upper-comparison-link')) {
  fetch(replayLink.href, {method: 'HEAD'})
    .then(response => { replayLink.hidden = !response.ok; })
    .catch(() => {});
}
setInterval(() => {
  if (document.hidden || !connected || !state.available) return;
  const run = state.runs.pose;
  if ((run.phase === 'training' || run.phase === 'warmup') && run.frame) cameraFrame();
}, 250);
refresh();
refreshCatalog();
