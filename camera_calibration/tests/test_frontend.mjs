import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {updateMovementGuide, updateBoardGraphic} from '../stereo_calibration/static/movement_guide.js';
import {boardIdentity, scaledBoard} from '../stereo_calibration/static/setup.js';
import {detectionStatus} from '../stereo_calibration/static/inspection.js';

test('board selection distinguishes dictionaries, layout, IDs and marker proportions', () => {
    const board = {columns:7, rows:5, square_mm:38, marker_mm:30,
        dictionary:'DICT_APRILTAG_25h9', legacy:false};
    for (const difference of [{dictionary:'DICT_5X5_100'}, {legacy:true}, {marker_mm:25},
            {marker_ids:Array.from({length:17}, (_, i) => i + 1)}]) {
        assert.notEqual(boardIdentity(board), boardIdentity({...board, ...difference}));
    }
    const measured = scaledBoard(board, 37.8);
    assert.equal(boardIdentity(board), boardIdentity(measured));
    assert.equal(measured.nominal_square_mm, 38);
    assert.equal(measured.marker_mm, 37.8 * 30 / 38);
});

test('obstruction feedback distinguishes usable partial boards from insufficient observations', () => {
    assert.match(detectionStatus(17, 18, 15, 24), /Partial board · usable/);
    assert.match(detectionStatus(14, 15, 11, 24), /11\/12.*obstruction/);
    assert.match(detectionStatus(0, 0, 0, 24), /selection and visibility/);
    assert.match(detectionStatus(24, 24, 24, 24), /Full board/);
});

function nodesFor(page){
    const html=readFileSync(new URL(`../stereo_calibration/static/${page}`,import.meta.url),'utf8');
    const nodes=new Map([...html.matchAll(/\bid="([^"]+)"/g)].map(([,id])=>{
        const n={textContent:'',hidden:false,disabled:false,attributes:{},dataset:{},classes:new Map(),style:{}};
        n.style.setProperty=(key,value)=>n.style[key]=value;
        n.classList={toggle:(key,on)=>n.classes.set(key,on)};
        n.setAttribute=(key,value)=>n.attributes[key]=String(value);
        n.getAttribute=key=>n.attributes[key];
        Object.defineProperty(n,'innerHTML',{set(){throw Error('Animation DOM must not be rebuilt');}});
        return [id,n];
    }));
    globalThis.document={getElementById(id){assert.ok(nodes.has(id),`Missing UI element: ${id}`);return nodes.get(id);}};
    return nodes;
}

test('same movement renderer handles stereo position, four printed edges, distance and hold',()=>{
    const nodes=nodesFor('index.html');
    const board={columns:10,rows:7,square_mm:20};updateBoardGraphic(board);
    updateMovementGuide({kind:'move',target:[.8,.2],current:[.2,.8]},board);
    assert.equal(nodes.get('illustration').dataset.motion,'position');
    assert.equal(nodes.get('boardDrawing').style.display,'none');
    assert.equal(Number(nodes.get('positionTarget').attributes.cx),38+.8*184);
    assert.equal(nodes.get('positionArrow').style.display,'');
    for(const edge of ['left','right','top','bottom']){
        updateMovementGuide({kind:'tilt',edge},board,{comparison:true});
        assert.equal(nodes.get('illustration').dataset.motion,edge);
        assert.match(nodes.get('edgeHighlight').attributes.d,/^M/);
        assert.equal(nodes.get('positionDrawing').style.display,'none');
    }
    updateMovementGuide({kind:'distance',direction:'closer'},board,{holding:true});
    assert.equal(nodes.get('illustration').dataset.motion,'near');
    assert.equal(nodes.get('illustration').classes.get('holding'),true);
});

test('tilt compares one red edge with a green target; distance highlights every edge', () => {
    const nodes = nodesFor('index.html');
    const board = {columns:7, rows:5, square_mm:38};
    updateBoardGraphic(board);
    for (const edge of ['top','bottom','left','right']) {
        updateMovementGuide({kind:'tilt',edge},board,{comparison:true});
        const path = nodes.get('edgeHighlight').attributes.d;
        assert.doesNotMatch(path,/Z$/);  // One edge, never the whole board.
        assert.equal(nodes.get('edgeHighlight').attributes.stroke,'#d74338');
        assert.equal(nodes.get('targetEdgeHighlight').attributes.d,path);
        assert.equal(nodes.get('targetPose').style.display,'');
        assert.match(nodes.get('targetBoardDrawing').style.transform,/rotate[XY]/);
        updateMovementGuide({kind:'ready'},board,{holding:true,goal:{kind:edge}});
        assert.equal(nodes.get('edgeHighlight').attributes.d,path);
        assert.equal(nodes.get('edgeHighlight').attributes.stroke,'#169b5c');
        assert.equal(nodes.get('targetPose').style.display,'none');
    }
    for (const direction of ['closer','farther']) {
        updateMovementGuide({kind:'distance',direction},board,{comparison:true});
        assert.match(nodes.get('edgeHighlight').attributes.d,/Z$/);
        assert.equal(nodes.get('edgeHighlight').attributes.stroke,'#d74338');
        assert.match(nodes.get('targetBoardDrawing').style.transform,/scale/);
    }
});

test('main capture animates the board without rebuilding or restarting on every poll', () => {
    const nodes = nodesFor('index.html');
    const board = {columns:10, rows:7, square_mm:20};
    updateBoardGraphic(board);
    for (const edge of ['left','right','top','bottom']) {
        for (let poll = 0; poll < 3; poll++) updateMovementGuide({kind:'tilt',edge},board);
        assert.equal(nodes.get('illustration').classes.get('animated-pose'),true);
        assert.equal(nodes.get('targetPose').style.display,'none');
        assert.equal(nodes.get('currentPose').attributes.transform,'');
        assert.match(nodes.get('boardDrawing').style['--pose-target'],/rotate[XY]/);
        assert.equal(nodes.get('motionCaption').hidden,false);
    }
    updateMovementGuide({kind:'distance',direction:'closer'},board,{paused:true});
    assert.match(nodes.get('boardDrawing').style['--pose-target'],/scale\(1.25\)/);
    assert.equal(nodes.get('illustration').classes.get('holding'),true);
    updateMovementGuide({kind:'ready'},board,{holding:true});
    assert.equal(nodes.get('illustration').classes.get('animated-pose'),false);
    assert.equal(nodes.get('edgeHighlight').attributes.stroke,'#169b5c');
    updateMovementGuide({kind:'move',target:[.8,.2],current:[.2,.8]},board);
    assert.equal(nodes.get('illustration').classes.get('animated-position'),true);
    assert.ok(parseFloat(nodes.get('positionBoard').style['--move-x']) > 0);
    assert.ok(parseFloat(nodes.get('positionBoard').style['--move-y']) < 0);
    updateMovementGuide({kind:'move',target:[.8,.2],current:null},board);
    assert.equal(nodes.get('illustration').classes.get('animated-position'),false);
});

test('dashboard boots and submits explicit board and lens model without a browser', async t => {
    function node(tag = 'div') {
        const events = new Map();
        return {tagName:tag.toUpperCase(), value:'', textContent:'', hidden:false, open:false,
            disabled:false, checked:false, dataset:{}, children:[], attributes:{}, events,
            style:{setProperty() {}}, classList:{toggle() {}, add() {}, remove() {}},
            addEventListener(event, callback) {events.set(event, callback);},
            setAttribute(key, value) {this.attributes[key] = value;},
            removeAttribute(key) {delete this.attributes[key];},
            getAttribute(key) {return this.attributes[key];},
            append(...children) {this.children.push(...children);},
            replaceChildren(...children) {this.children = children;},
            get options() {return this.children;},
            get lastChild() {return this.children.at(-1);},
            querySelectorAll() {return [];},
            showModal() {this.open = true;}, close() {this.open = false;}};
    }
    const html = readFileSync(new URL('../stereo_calibration/static/index.html', import.meta.url), 'utf8');
    const nodes = new Map([...html.matchAll(/\bid="([^"]+)"/g)].map(([, id]) => [id, node()]));
    nodes.get('projection').append(node('option'), node('option'));
    const document = {hidden:true, getElementById:id => {
        assert.ok(nodes.has(id), `Missing HTML node ${id}`);
        return nodes.get(id);
    }, querySelectorAll:() => [], createElement:node, createElementNS:(_, tag) => node(tag),
    addEventListener() {}};
    const board = {columns:7, rows:5, square_mm:38, marker_mm:30,
        dictionary:'DICT_APRILTAG_25h9', legacy:false};
    const state = {workspace_id:'test-boot', phase:'ready', paused:true, configured:false,
        camera:{device:0, width:2560, height:720, fps:30, swap:false, lens_model:'fisheye'}, board,
        frame_id:-1, inspection:null, quality:[], common_corners:0, goals:[], message:'Waiting',
        saved_views:[], training_count:0, validation_count:0, hold_progress:0,
        coverage:{left:[[0,0,0],[0,0,0],[0,0,0]], right:[[0,0,0],[0,0,0],[0,0,0]]}};
    const posts = [];
    const timers = [];
    const fetch = async (path, options) => {
        if (options?.body) posts.push([path, JSON.parse(options.body)]);
        const result = path === '/api/setup' ? {presets:{'a4-38mm':board}, devices:[]}
            : path === '/api/boards/inspect' ? {board, preview:'data:image/png;base64,test'}
            : path === '/api/folders' ? {} : state;
        return {ok:true, json:async () => result};
    };
    const previous = Object.fromEntries(['document', 'fetch', 'setTimeout', 'clearTimeout'].map(key => [key, globalThis[key]]));
    Object.assign(globalThis, {document, fetch, setTimeout:callback => {timers.push(callback); return timers.length;}, clearTimeout() {}});
    t.after(() => Object.assign(globalThis, previous));
    await import('../stereo_calibration/static/app.js');
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(nodes.get('connection').textContent, 'Connected');
    assert.equal(nodes.get('error').hidden, true);
    assert.equal(nodes.get('preset').value, 'a4-38mm');
    assert.match(nodes.get('boardMeta').textContent, /modern layout/);
    assert.equal(nodes.get('pixelFormat').value, 'MJPG');  // Older state omits the field.
    nodes.get('lensModel').value = 'pinhole';
    nodes.get('pixelFormat').value = 'YUYV';
    nodes.get('device').value = '0';
    await nodes.get('setupForm').events.get('submit')({preventDefault() {}});
    const configure = posts.find(([path]) => path === '/api/configure')[1];
    assert.equal(configure.camera.lens_model, 'pinhole');
    assert.equal(configure.camera.pixel_format, 'YUYV');
    assert.equal(configure.board.square_mm, 38);
    assert.equal(configure.board.legacy, false);
    assert.equal(configure.workspace_id, 'test-boot');
    assert.equal('workspace_id' in posts.find(([path]) => path === '/api/boards/inspect')[1], false);
    assert.equal(nodes.get('settingsStatus').textContent, 'Settings applied');
    nodes.get('device').value = 'custom';
    nodes.get('customDevice').value = '/dev/v4l/by-id/test-camera';
    await nodes.get('setupForm').events.get('submit')({preventDefault() {}});
    assert.equal(posts.filter(([path]) => path === '/api/configure').at(-1)[1].camera.device,
        '/dev/v4l/by-id/test-camera');

    await t.test('state polling preserves live video without a detected frame', async () => {
        const poll = timers.find(callback => callback.name === 'poll');
        assert.ok(poll, 'Dashboard state poll is scheduled');
        state.stream_only = true;
        state.frame_id = -1;
        for (const mode of ['raw', 'rectified']) {
            nodes.get('projection').value = mode;
            nodes.get('previewSource').value = 'live';
            const frame = nodes.get('frame');
            frame.src = 'blob:visible-live-frame';
            frame.hidden = false;
            for (let tick = 0; tick < 5; tick++) {
                await poll();
                assert.equal(frame.hidden, false, `${mode}: polling must not blank live video`);
                assert.equal(frame.src, 'blob:visible-live-frame');
            }
        }
        // Detection startup also has no measured frame yet, but live video is valid.
        state.stream_only = false;
        await poll();
        assert.equal(nodes.get('frame').hidden, false);
        // A real camera failure must still clear stale video.
        state.error = 'Camera disconnected';
        await poll();
        assert.equal(nodes.get('frame').hidden, true);
    });

    await t.test('adaptive guidance keeps failure visible and shows honest progress', async () => {
        const poll = timers.find(callback => callback.name === 'poll');
        Object.assign(state, {error:null, phase:'validating', configured:true, paused:false,
            retry:true, attempt:2, common_corners:20, just_captured:true,
            goal:{key:'check-upper-left', title:'Check upper left', kind:'position', target:[.2,.2]},
            adjustment:{kind:'move', target:[.2,.2], current:[.5,.5]},
            failure:{name:'failed-frame', region:'check-upper-left', attempt:1,
                failed_checks:['Full-field rectified P95: 3.016 px; target < 2 px']},
            progress:{percent:73, minimum_captures_remaining:8, training_remaining:0,
                checks_remaining:8, stability:{reason:'Stability target met.'}}});
        await poll();
        assert.equal(nodes.get('retryNotice').hidden, false);
        assert.match(nodes.get('retryTitle').textContent, /upper left.*attempt 1/);
        assert.match(nodes.get('retryDetails').textContent, /3.016 px/);
        assert.equal(nodes.get('retryImage').getAttribute('src'), '/api/captures/failed-frame');
        assert.match(nodes.get('captureMessage').textContent, /recapture attempt 2/);
        assert.doesNotMatch(nodes.get('captureMessage').textContent, /move to the next/);
        assert.match(nodes.get('readinessTitle').textContent, /73%/);
        assert.match(nodes.get('readinessRemaining').textContent, /At least 8/);

        Object.assign(state, {phase:'collecting', retry:false,
            refinement_reason:'Right camera intrinsics need bottom edge tilt support.',
            goal:{key:'tilt-bottom',title:'Tilt bottom edge',kind:'bottom',target:null},
            goals:[{key:'tilt-bottom',title:'Tilt bottom edge',done:false}],
            report:{regions:[{key:'check-upper-left',title:'Upper left',status:'failed'}]},
            adjustment:{kind:'tilt',edge:'bottom'}});
        await poll();
        assert.match(nodes.get('goalTitle').textContent, /Tilt bottom edge/);
        assert.match(nodes.get('retryNext').textContent, /automatically/);
        assert.match(nodes.get('readinessReason').textContent, /Right camera intrinsics/);
        assert.equal(nodes.get('retryNotice').hidden, false);
        assert.equal(nodes.get('goalsLabel').textContent, 'Movements');
        assert.match(nodes.get('goals').children[0].textContent, /Tilt bottom edge/);
        assert.match(nodes.get('instruction').textContent,/Any position is fine/);

        Object.assign(state, {refinement_reason:null, report:null, retry:false, failure:null,
            goal:{key:'surface',title:'Board on the table (2 of 5)',kind:'surface',target:null,
                  instruction:'Lay it on another part of your work surface, outside the grey rings, then let go.'},
            surface_full_allowed:false, adjustment:{kind:'spread',current:[.5,.5]}});
        await poll();
        assert.equal(nodes.get('goalTitle').textContent, 'Move to another part of the surface');
        assert.match(nodes.get('instruction').textContent, /outside the grey rings/);
        assert.equal(nodes.get('surfaceFull').hidden, true);
        state.surface_full_allowed = true;
        await poll();
        assert.equal(nodes.get('surfaceFull').hidden, false);
        state.surface_full_allowed = false;
        state.adjustment = {kind:'surface'};
        await poll();
        assert.equal(nodes.get('goalTitle').textContent, 'Board on the table (2 of 5)');
        assert.match(nodes.get('instruction').textContent, /another part of your work surface.*rested still/);
        Object.assign(state, {adjustment:{kind:'ready'}, hold_progress:0});
        await poll();
        assert.equal(nodes.get('goalTitle').textContent, 'Leave it resting');
        assert.match(nodes.get('instruction').textContent, /hand-held board is not saved/);
        Object.assign(state, {phase:'done', adjustment:{kind:'unavailable'}, goal:null,
            report:{regions:[], work_surface:{warning:true,
                message:'The work surface is 66.0 cm from the left camera. Above the ±0.5% guide.'}}});
        await poll();
        assert.equal(nodes.get('workSurface').hidden, false);
        assert.match(nodes.get('workSurface').textContent, /66\.0 cm/);
        // A saved session's camera mode, checked against the camera when it opens.
        assert.equal(nodes.get('cameraMode').hidden, true);
        state.camera_mode = {level:'warning', message:"This session uses 2560 × 720 MJPG; the camera's largest side-by-side mode is 3840 × 1200."};
        await poll();
        assert.equal(nodes.get('cameraMode').hidden, false);
        assert.match(nodes.get('cameraMode').textContent, /largest side-by-side mode is 3840 × 1200/);
        state.camera_mode = {level:'error', message:'This session was captured at 2560 × 720 MJPG, which this camera does not offer.'};
        await poll();
        assert.match(nodes.get('cameraMode').textContent, /does not offer/);
        state.replay = true;
        await poll();
        assert.equal(nodes.get('cameraMode').hidden, true);  // A replay has no camera to check.
        state.replay = false;
        state.camera_mode = null;
        await poll();
        assert.equal(nodes.get('cameraMode').hidden, true);
        Object.assign(state, {phase:'collecting', report:null,
            goal:{key:'tilt-bottom',title:'Tilt bottom edge',kind:'bottom',target:null}});

        for (const direction of ['closer','farther']) {
            state.adjustment={kind:'distance',direction};
            await poll();
            assert.equal(nodes.get('goalTitle').textContent,`Move ${direction}`);
            assert.doesNotMatch(nodes.get('instruction').textContent,/Change its distance/);
        }
        Object.assign(state,{phase:'fitting',calculation:{stage:'stability',percent:40,
            completed_checks:3,total_checks:9,elapsed_seconds:8}});
        await poll();
        assert.equal(nodes.get('calculationProgress').hidden,false);
        assert.equal(nodes.get('calculationBar').value,40);
        assert.match(nodes.get('calculationStage').textContent,/3 \/ 9 complete/);
        assert.match(nodes.get('calculationElapsed').textContent,/8 seconds/);
    });

    await t.test('hold reflects actual progress and a stopped calibration offers no retry loop', async () => {
        const poll = timers.find(callback => callback.name === 'poll');
        Object.assign(state, {phase:'validating', paused:false, replay:false, configured:true,
            refinement_reason:null, calculation:null, just_captured:false, retry:true, attempt:3,
            adjustment:{kind:'ready'}, hold_progress:0, common_corners:21,
            goal:{key:'check-upper-left',title:'Check upper left',kind:'position',target:[.2,.2]},
            failure:{name:'recorded-failure',region:'check-upper-left',attempt:2,
                left_reprojection_rms_px:.278,right_reprojection_rms_px:.282,
                left_to_right_rms_px:.495,right_to_left_rms_px:.494,
                failed_checks:['Full-field rectified P95: 3.045 px; target < 2 px'],
                rectified:{all:{count:21,median_px:.44,p95_px:3.045},
                    in_view:{count:7,median_px:.327,p95_px:.611}}},
            report:{fit_passed:true,passed:false,geometry_status:'pending',rectification_status:'failed',
                regions:[{key:'check-centre',title:'Centre',status:'passed'},
                    {key:'check-upper-left',title:'Upper left',status:'failed'}]}});
        await poll();
        assert.equal(nodes.get('holdPercent').textContent, '0%');
        assert.equal(nodes.get('holdTrack').attributes['aria-valuenow'], 0);
        assert.match(nodes.get('captureMessage').textContent, /waiting for steady board/);
        assert.doesNotMatch(nodes.get('instruction').textContent, /capturing/i);
        assert.match(nodes.get('retryMetrics').textContent, /21 shared corners/);
        assert.match(nodes.get('retryMetrics').textContent, /Visible output \(7 corners\)/);
        assert.match(nodes.get('retryMetrics').textContent, /0.495/);
        state.hold_progress = .55;
        await poll();
        assert.equal(nodes.get('holdFill').style.width, '55%');
        assert.equal(nodes.get('holdPercent').textContent, '55%');
        assert.match(nodes.get('captureMessage').textContent, /holding steady/);
        state.hold_progress = 0;
        await poll();
        assert.equal(nodes.get('holdFill').style.width, '0%');
        Object.assign(state, {phase:'needs_attention',paused:true,retry:false,
            stop_reason:'The upper left check still fails after 2 targeted training rounds.'});
        await poll();
        assert.equal(nodes.get('phase').textContent, 'Stopped');
        // Round limit reached: no manual retry or extra-training buttons that could loop.
        assert.equal(nodes.get('pause').hidden, true);
        assert.equal(nodes.has('more'), false);
        assert.match(nodes.get('instruction').textContent, /2 targeted training rounds/);
        assert.match(nodes.get('guideContext').textContent, /instead of looping/);
        assert.match(nodes.get('retryNext').textContent, /No further automatic retries/);
        assert.equal(nodes.get('geometryStatus').textContent, 'Pending');
        assert.equal(nodes.get('rectificationStatus').textContent, 'Failed');
        assert.equal(nodes.get('resultTitle').textContent, 'Calibration stopped');
        state.report.geometry_status = 'passed';
        await poll();
        assert.equal(nodes.get('geometryStatus').textContent, 'Passed');
        assert.equal(nodes.get('sizeConsistency').hidden, true);  // Not enough checks yet.
        state.report.size_consistency = {warning:true, difference_percent:-1.0,
            message:'The board measures 1.0% smaller in the checks than in training at the same distance.'};
        await poll();
        assert.equal(nodes.get('sizeConsistency').hidden, false);
        assert.match(nodes.get('sizeConsistency').textContent, /1.0% smaller/);
        assert.equal(nodes.get('artifacts').hidden, true); // One passing component cannot qualify the fit.
        Object.assign(state, {phase:'fitting',paused:false,calculation:{stage:'stability',percent:40,
            completed_checks:3,total_checks:9,elapsed_seconds:8}});
        await poll();
        assert.equal(nodes.get('captureStatus').hidden, true);
        assert.equal(nodes.get('calculationProgress').hidden, false);
    });

    await t.test('diagnostic recording cannot be mistaken for fresh verification', async () => {
        const poll = timers.find(callback => callback.name === 'poll');
        Object.assign(state, {phase:'validating', paused:true, diagnostic_only:true,
            calculation:null, configured:true, goal:null, adjustment:{kind:'unavailable'},
            inspection_recording:{active:true,frames:5,save_images:true,path:'/diagnostics'}});
        await poll();
        assert.equal(nodes.get('phase').textContent, 'Diagnostics');
        assert.match(nodes.get('instruction').textContent, /do not train or qualify/);
        assert.match(nodes.get('guideContext').textContent, /disabled/);
        assert.match(nodes.get('inspectionRecordingStatus').textContent, /5 images/);
        assert.equal(nodes.get('stopInspection').hidden, false);
        for (const id of ['start', 'pause', 'undo', 'fit', 'captureStatus']) {
            assert.equal(nodes.get(id).hidden, true, id);
        }
        Object.assign(state, {diagnostic_only:false, inspection_recording:null});
        await poll();
        assert.equal(nodes.get('pause').hidden, false);
        assert.equal(nodes.get('fit').hidden, false);
    });

    await t.test('guided diagnostics reuse movement hints and hold bar without granting verification', async () => {
        const poll = timers.find(callback => callback.name === 'poll');
        const key = 'diagnostic-upper-left-initial';
        const guide = {started:false, active:false, done:false, stage:'waiting', step:1, total:4,
            title:'Upper left · first orientation', instruction:'Move the white cross into the blue circle.',
            message:'Press Begin diagnostics.', counts:{left:18,right:17,shared:15}, progress:0,
            steps:[{key,title:'Upper left · initial',done:false}]};
        Object.assign(state, {diagnostic_only:true, diagnostic_guide:guide, phase:'needs_attention',
            inspection_recording:{active:true,frames:0,save_images:true,path:'/diagnostics'},
            frame_id:100, goal:{key,title:guide.title,kind:'position',target:[.2,.2]},
            adjustment:{kind:'move',target:[.2,.2],current:[.5,.5]}});
        nodes.get('previewSource').value = 'live';
        nodes.get('projection').value = 'rectified';
        await poll();
        assert.equal(nodes.get('beginDiagnostics').hidden, false);
        assert.match(nodes.get('inspectionRecordingStatus').textContent, /Ready.*Begin diagnostics/);
        assert.match(nodes.get('goalTitle').textContent, /1\/4.*Upper left/);
        assert.equal(nodes.get('illustration').dataset.motion, 'position');
        assert.equal(nodes.get('previewSource').value, 'measured');
        assert.equal(nodes.get('projection').value, 'raw');
        assert.equal(nodes.get('projection').disabled, true);
        assert.equal(nodes.get('readiness').hidden, true);
        assert.equal(nodes.get('results').hidden, true);
        Object.assign(guide, {started:true,active:true,stage:'sampling',progress:.6,
            message:'Recording hold: 2/5 s'});
        state.adjustment = {kind:'ready'};
        await poll();
        assert.equal(nodes.get('beginDiagnostics').hidden, true);
        assert.equal(nodes.get('stopDiagnostics').hidden, false);
        assert.equal(nodes.get('captureStatus').hidden, false);
        assert.equal(nodes.get('holdFill').style.width, '60%');
        assert.match(nodes.get('captureMessage').textContent, /shared 15\/12 minimum/);
        state.adjustment = {kind:'roll',direction:'clockwise'};
        guide.stage = 'positioning';
        await poll();
        assert.match(nodes.get('targetBoardDrawing').style.transform, /rotateZ\(90deg\)/);
        Object.assign(guide, {active:false,done:true,stage:'complete',step:4});
        await poll();
        assert.equal(nodes.get('goalTitle').textContent, 'All diagnostic holds saved');
        assert.equal(nodes.get('stopDiagnostics').hidden, true);
        assert.equal(nodes.get('holdPercent').textContent, 'Saved');
        Object.assign(state, {diagnostic_only:false,diagnostic_guide:null});
        await poll();
        assert.equal(nodes.get('projection').disabled, false);
        assert.equal(nodes.get('beginDiagnostics').hidden, true);
    });
});

