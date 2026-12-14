// The target belongs to the reference exposure, even when a pen hides it.
export function targetPixel(state) {
  if (state?.target == null || !state.photo) return null;
  return state.photo.pixels[state.photo.ids.indexOf(state.target)] ?? null;
}

// Use the original pixel grid for both views. Leave the centre clear for the tip.
export function paintPreview(canvas, zoom, image, state) {
  const ctx = canvas.getContext('2d');
  ctx.drawImage(image, 0, 0);
  const xy = targetPixel(state);
  if (!xy) return;
  const [x, y] = xy;
  const crop = zoom.getContext('2d');
  const cx = zoom.width / 2, cy = zoom.height / 2;
  crop.fillStyle = '#10241d';
  crop.fillRect(0, 0, zoom.width, zoom.height);
  crop.drawImage(image, cx - 3*x, cy - 3*y, 3*canvas.width, 3*canvas.height);
  for (const [c, u, v, r] of [[ctx, x, y, 12], [crop, cx, cy, 22]]) {
    c.beginPath();
    c.arc(u, v, r, 0, Math.PI*2);
    for (const [dx,dy] of [[1,0],[-1,0],[0,1],[0,-1]]) {
      c.moveTo(u + dx*5, v + dy*5);
      c.lineTo(u + dx*(r+5), v + dy*(r+5));
    }
    c.strokeStyle = '#10241d';
    c.lineWidth = 4;
    c.stroke();
    c.strokeStyle = '#ffac30';
    c.lineWidth = 2;
    c.stroke();
  }
}

// Older servers can still show their annotated RGB preview during a pen run.
// Check before opening and never send a collection command or take over a fit.
export async function streamPreview(signal, show) {
  const token = crypto.randomUUID();
  const rgb = async action => {
    const r = await fetch('/api/rgb/' + action, {
      method: 'POST',
      headers: action === 'state' ? {} : {'X-Pen-Preview': token},
      keepalive: action === 'close',
      signal: AbortSignal.timeout(8000),
    });
    const state = await r.json();
    if (!r.ok) throw new Error(state.detail || '相机连接失败');
    return state;
  };
  const initial = await rgb('state');
  if (initial.connected) throw new Error('相机已打开，请先在其他页面释放相机。');
  if (signal.aborted) return;
  let owned = false;
  const release = () => {
    if (!owned) return;
    owned = false;
    return rgb('close');
  };
  // During navigation the document may disappear before a pending frame returns.
  const leave = () => release()?.catch(() => {});
  window.addEventListener('pagehide', leave);
  try {
    let frame = await rgb('open');
    owned = frame.connected && !frame.running && !frame.directory;
    if (!owned) throw new Error('相机正在采集，请先结束 RGB 内参采集。');
    while (!signal.aborted && owned) {
      frame = await rgb('frame');
      if (!frame.connected || frame.running || frame.directory) {
        owned = false;
        throw new Error('预览已中断，请检查相机占用。');
      }
      if (!frame.image) throw new Error('未收到实时画面。');
      if (signal.aborted || !owned) break;
      const image = new Image();
      image.src = 'data:image/jpeg;base64,' + frame.image;
      await image.decode();
      if (image.naturalWidth !== 640 || image.naturalHeight !== 480) {
        throw new Error('画面尺寸与标定不一致，已关闭预览。');
      }
      if (signal.aborted || !owned) break;
      show(image, !frame.pen_preview);
      await new Promise(resolve => setTimeout(resolve, 20));
    }
  } finally {
    window.removeEventListener('pagehide', leave);
    await release();
  }
}
