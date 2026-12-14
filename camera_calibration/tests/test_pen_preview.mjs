import test from 'node:test';
import assert from 'node:assert/strict';
import {paintPreview, streamPreview, targetPixel} from '../stereo_calibration/static/pen_preview.js';

test('reticle follows the frozen ID including zero, independent of live detection', () => {
  const state = {target: 0, photo: {ids: [2, 0], pixels: [[389, 277], [469.2, 274]]}};
  const rings = [], draws = [];
  const ctx = {
    drawImage(...args) { draws.push(args); },
    arc(x,y) { rings.push([x,y]); },
    fillRect() {}, moveTo() {}, lineTo() {}, beginPath() {}, stroke() {},
  };
  const canvas = {width:640, height:480, getContext:() => ctx};
  const zoom = {...canvas, width:360, height:216};
  const image = {};
  paintPreview(canvas, zoom, image, state);
  assert.deepEqual(rings, [[469.2,274],[180,108]]);
  assert.deepEqual(draws[1], [image, 180-3*469.2, 108-3*274, 1920, 1440]);
  state.target = 2;
  assert.deepEqual(targetPixel(state), [389,277]);
  state.target = null;
  assert.equal(targetPixel(state), null);
});

test('a busy camera is left alone, preview owns and releases only its own stream', async t => {
  const calls = [];
  let busy = true;
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    const action = url.split('/').pop();
    calls.push([action, options.headers['X-Pen-Preview']]);
    const connected = action === 'state' ? busy : action !== 'close';
    return {ok:true, json:async () => ({connected, pen_preview:true, image:'jpeg'})};
  });
  globalThis.window = new EventTarget();
  globalThis.Image = class { naturalWidth = 640; naturalHeight = 480; async decode() {} };
  t.after(() => { delete globalThis.window; delete globalThis.Image; });
  const stop = new AbortController();
  await assert.rejects(streamPreview(stop.signal, assert.fail), /相机已打开/);
  busy = false;
  await streamPreview(stop.signal, (_image, legacy) => {
    assert.equal(legacy, false);
    stop.abort();
  });
  assert.deepEqual(calls.map(c => c[0]), ['state','state','open','frame','close']);
  assert.ok(calls[2][1] && calls.slice(2).every(c => c[1] === calls[2][1]));
});
