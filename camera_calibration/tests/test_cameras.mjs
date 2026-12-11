import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {CameraPicker} from '../stereo_calibration/static/cameras.js';

function setup(t, request = async () => ({devices:[]})) {
    const previous = globalThis.document;
    const element = () => {
        const node = {value:'', hidden:false, disabled:false, textContent:'', children:[], events:{},
        classes:new Map(),
        addEventListener(name, callback) {this.events[name] = callback;},
        replaceChildren(...children) {this.children = children;}};
        node.classList = {toggle:(key, on) => node.classes.set(key, on)};
        return node;
    };
    const html = readFileSync(new URL('../stereo_calibration/static/index.html', import.meta.url), 'utf8');
    assert.match(html, /<select id="device"/);  // A complete list, not filtered autocomplete.
    assert.doesNotMatch(html, /<datalist/);
    const nodes = new Map([...html.matchAll(/\bid="([^"]+)"/g)].map(([, id]) => [id, element()]));
    globalThis.document = {createElement:element, getElementById:id => {
        assert.ok(nodes.has(id), `Missing control ${id}`);
        return nodes.get(id);
    }};
    t.after(() => {globalThis.document = previous;});
    nodes.get('device').value = '0';
    const picker = new CameraPicker({request});
    return {picker, nodes, choices:() => nodes.get('device').children.map(option => option.value)};
}
const camera = index => ({index, name:'Same camera name', path:`/dev/video${index}`, error:null});

test('complete camera list has deterministic order and preserves the selected input', t => {
    const {picker, nodes, choices} = setup(t);
    picker.load([camera(10), camera(2), camera(0)]);
    assert.deepEqual(choices(), ['0', '2', '10', 'custom']);
    assert.match(nodes.get('device').children[1].textContent, /Same camera name · \/dev\/video2/);
    nodes.get('device').value = '2';
    picker.load([camera(10), camera(0), camera(2)]);
    assert.equal(picker.value, '2');
    assert.deepEqual(choices(), ['0', '2', '10', 'custom']);
    picker.load([camera(0)]);  // Unplugging must not switch silently to camera 0.
    assert.equal(picker.value, '2');
    assert.match(nodes.get('device').children[0].textContent, /not detected/);
    picker.load([camera(2), camera(0)]);
    assert.equal(picker.value, '2');
    assert.deepEqual(choices(), ['0', '2', 'custom']);
});

test('manual paths survive refresh and session changes restore their own selection', t => {
    const {picker, nodes} = setup(t);
    picker.load([camera(0)]);
    picker.initialize('/dev/v4l/by-id/my-camera');
    assert.equal(nodes.get('device').value, 'custom');
    assert.equal(nodes.get('customDeviceField').hidden, false);
    picker.load([camera(0), camera(2)]);
    assert.equal(picker.value, '/dev/v4l/by-id/my-camera');
    nodes.get('customDevice').value = '';
    picker.load([camera(0)]);
    assert.equal(picker.value, '');
    picker.initialize(0);
    assert.equal(nodes.get('device').value, '0');
    assert.equal(nodes.get('customDevice').disabled, true);
    assert.equal(nodes.get('customDevice').required, false);
});

test('refresh keeps edits made during the request and retains choices after failure', async t => {
    let resolve, reject, requests = 0;
    const {picker, nodes, choices} = setup(t, path => {
        assert.equal(path, '/api/cameras');
        requests++;
        return new Promise((a, b) => {resolve = a; reject = b;});
    });
    picker.load([camera(0), camera(2)]);
    const pending = picker.refresh();
    assert.equal(nodes.get('refreshCameras').disabled, true);
    await picker.refresh();
    assert.equal(requests, 1);
    nodes.get('device').value = '2';
    resolve({devices:[camera(0), camera(2), camera(10)]});
    await pending;
    assert.equal(picker.value, '2');
    assert.equal(nodes.get('refreshCameras').disabled, false);
    const before = choices();
    const failed = picker.refresh();
    reject(new Error('Offline'));
    await failed;
    assert.deepEqual(choices(), before);
    assert.equal(picker.value, '2');
    assert.match(nodes.get('cameraStatus').textContent, /Previous choices kept/);
});

test('detected full stereo dimensions fill on selection without halving width', t => {
    const {picker, nodes} = setup(t);
    picker.load([{...camera(0),format:{width:2560,height:720}},
                 {...camera(2),format:{width:3840,height:1200}}]);
    picker.initialize(0);
    assert.equal(nodes.get('width').value,'2560');
    assert.equal(nodes.get('height').value,'720');
    nodes.get('device').value='2';
    nodes.get('device').events.change();
    assert.equal(nodes.get('width').value,'3840');
    assert.equal(nodes.get('height').value,'1200');
    assert.match(nodes.get('cameraSizeStatus').textContent,/full stereo frame: 3840 × 1200/);
});

test('refresh and active-camera reports preserve overrides and saved session sizes', t => {
    const {picker,nodes}=setup(t);
    const list=[{...camera(0),format:{width:640,height:480}}];
    picker.load(list);
    picker.initialize(0);
    picker.observeActual(0,{width:2560,height:720});
    assert.equal(nodes.get('width').value,'2560');
    nodes.get('width').value='3840';
    nodes.get('height').value='1200';
    nodes.get('width').events.input();
    picker.load(list);
    picker.observeActual(0,{width:1280,height:480});
    assert.equal(nodes.get('width').value,'3840');
    assert.equal(nodes.get('height').value,'1200');
    assert.match(nodes.get('cameraSizeStatus').textContent,/edited dimensions are kept/);
    picker.initialize(0,{locked:true,actual:{width:640,height:480}});
    picker.load(list);
    picker.observeActual(0,{width:2560,height:720});
    assert.equal(nodes.get('width').value,'3840');
    assert.equal(nodes.get('height').value,'1200');
    assert.match(nodes.get('cameraSizeStatus').textContent,/fixed/);
});

test('another camera and missing format cannot silently replace the selected size', t => {
    const {picker,nodes}=setup(t);
    picker.load([{...camera(0),format:{width:2560,height:720}},camera(2)]);
    picker.initialize(0);
    nodes.get('device').value='2';
    nodes.get('device').events.change();
    picker.observeActual(0,{width:640,height:480});
    assert.equal(nodes.get('width').value,'2560');
    assert.match(nodes.get('cameraSizeStatus').textContent,/Dimensions unavailable/);
    nodes.get('device').value='custom';
    nodes.get('customDevice').value='/dev/video0';
    nodes.get('customDevice').events.input();
    assert.equal(nodes.get('width').value,'2560');
    assert.match(nodes.get('cameraSizeStatus').textContent,/Filled automatically/);
});

test('the camera largest stereo size is filled, not a leftover or the app startup stream', t => {
    const {picker, nodes} = setup(t);
    const sizes = [{width:640, height:480}, {width:2560, height:720}, {width:3840, height:1200}];
    const modes = [{width:3840, height:1200}, {width:2560, height:720}];
    const stereoCamera = {...camera(2), format:{width:640, height:480}, sizes,
                          stereo:{width:3840, height:1200}, stereo_modes:modes};
    const single = {...camera(0), format:{width:1920, height:1080}, sizes:[{width:1920, height:1080}],
                    stereo:null, stereo_modes:[]};
    picker.load([single, stereoCamera]);
    picker.initialize(2, {actual:{width:640, height:480}});  // Streaming in the leftover mode.
    assert.equal(nodes.get('width').value, '3840');
    assert.equal(nodes.get('height').value, '1200');
    const status = nodes.get('cameraSizeStatus');
    assert.match(status.textContent, /largest stereo size: 3840 × 1200/);
    assert.match(status.textContent, /offers 3840 × 1200, 2560 × 720/);
    assert.notEqual(status.classes.get('warning'), true);
    // This app's own stream at a smaller mode does not replace the camera's largest size.
    picker.observeActual(2, {width:2560, height:720});
    assert.equal(nodes.get('width').value, '3840');
    // Choosing a smaller offered mode is allowed but explained.
    nodes.get('width').value = '2560';
    nodes.get('height').value = '720';
    nodes.get('width').events.input();
    assert.match(status.textContent, /2560 × 720 is smaller than this camera's largest stereo size, 3840 × 1200/);
    assert.match(status.textContent, /applies only to the mode/);
    assert.equal(status.classes.get('warning'), true);
    // A manual non-stereo size is kept but flagged.
    nodes.get('width').value = '640';
    nodes.get('height').value = '480';
    nodes.get('width').events.input();
    assert.match(status.textContent, /640 × 480 is not a side-by-side stereo size/);
    nodes.get('device').value = '0';
    nodes.get('device').events.change();
    assert.match(status.textContent, /offers no side-by-side stereo size/);
});

test('camera holders are named and stopped only after confirmation', async t => {
    const {nodes} = setup(t);
    const {CameraTakeover} = await import('../stereo_calibration/static/cameras.js');
    const requests = [], applied = [], notes = [];
    let answer = false, holders = [{pid: 41, user: 'me', own: true, command: 'python3 teleop.py'}];
    const takeover = new CameraTakeover({
        request: async (path, body) => {
            requests.push([path, body]);
            if (path.startsWith('/api/camera/holders')) return {device: 2, holders};
            return {phase: 'ready'};
        },
        apply: state => applied.push(state), notify: note => notes.push(note), confirm: () => answer,
    });
    await takeover.update({error: 'Cannot open camera.', replay: false, workspace_id: 'w1'});
    assert.equal(requests[0][0], '/api/camera/holders?workspace_id=w1');
    assert.equal(nodes.get('cameraHolders').hidden, false);
    assert.match(nodes.get('cameraHoldersList').textContent, /PID 41 \(me\): python3 teleop.py/);
    await takeover.update({error: 'Cannot open camera.', replay: false, workspace_id: 'w1'});
    assert.equal(requests.length, 1);  // Same error: no repeated scans.
    await nodes.get('takeOver').events.click();
    assert.equal(requests.length, 1);  // Declined: nothing stopped.
    answer = true;
    await nodes.get('takeOver').events.click();
    assert.deepEqual(requests[1], ['/api/camera/take-over', {pids: [41]}]);
    assert.deepEqual(applied, [{phase: 'ready'}]);
    await takeover.update({error: null, workspace_id: 'w1'});
    assert.equal(nodes.get('cameraHolders').hidden, true);
    holders = [{pid: 7, user: 'other', own: false, command: 'ros2'}];
    await takeover.update({error: 'Cannot open camera.', replay: false, workspace_id: 'w1'});
    assert.equal(nodes.get('takeOver').disabled, true);
    assert.match(nodes.get('cameraHoldersHint').textContent, /belongs to user other/);
});
