import {BoardSetup} from './setup.js';
import {CameraPicker, CameraTakeover} from './cameras.js';
import {SessionPicker} from './sessions.js';
import {PointInspector} from './inspection.js';
import {VideoPreview} from './video.js';
import {updateBoardGraphic, updateMovementGuide} from './movement_guide.js';
const inspector = new PointInspector();
const $ = (id) => document.getElementById(id);
const show = (id, visible) => {
    $(id).hidden = !visible;
};
const set = (id, text) => {
    if ($(id).textContent !== String(text)) $(id).textContent = text;
};
const number = (value, digits = 2) => Number.isFinite(value) ? value.toFixed(digits) : '—';
let state, presets, initialized = false,
    dirty = false,
    busy = false;
let toastTimer;
let savedViewsKey, goalsKey, resultsKey;
let guidedPreview = false;
let foldersKey;
const sessions = new SessionPicker({request, getState: () => state, onSwitch: update});
const video = new VideoPreview({getState: () => state,
    onFrame: (s, mode, matched) => inspector.update(s, mode, matched),
    onError: error => set('frameRate', error.message)});
const movementTitle = (title) => title.replace(/^Check /, '').replace(/^./, char => char.toUpperCase());


// Board reconstructed in millimetres: robust median, RMS and overall size error, plus any
// corners far off the board's shape (usually poorly localized ones, kept in the report).
function physicalText(physical) {
    if (!physical) return '—';
    if (physical.length_median_abs_mm == null) return `${number(physical.length_rms_mm, 3)} / ${number(physical.plane_rms_mm, 3)}`;
    const size = physical.scale_error_percent;
    const outliers = physical.outlier_corners?.length || 0;
    return `median ${number(physical.length_median_abs_mm, 2)} · RMS ${number(physical.length_rms_mm, 2)} · size ${size >= 0 ? '+' : ''}${number(size, 2)}%`
        + (outliers ? ` · ${outliers} uncertain corner${outliers > 1 ? 's' : ''} (IDs ${physical.outlier_corners.map(c => c.id).join(', ')})` : '');
}

function toast(message) {
    set('toast', message);
    show('toast', true);
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => show('toast', false), 7000);
}

async function request(path, body, workspace = true) {
    const response = await fetch(path, body ? {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify(workspace ? {...body, workspace_id: state?.workspace_id} : body),
    } : {});
    if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        throw new Error(typeof error.detail === 'string' ? error.detail : `Request failed (${response.status})`);
    }
    return response.json();
}

async function updateFolders(s) {
    const key = JSON.stringify([s.workspace_id, s.session, s.inspection_recording?.path]);
    if (key === foldersKey) return;
    foldersKey = key;
    const buttons = [...document.querySelectorAll('[data-folder]')];
    buttons.forEach(button => button.hidden = true);
    try {
        const folders = await request('/api/folders');
        if (foldersKey !== key) return;
        buttons.forEach(button => {
            const path = folders[button.dataset.folder];
            button.hidden = !path;
            button.title = path || '';
        });
    } catch (error) {
        if (foldersKey === key) foldersKey = null;
    }
}

document.querySelectorAll('[data-folder]').forEach(button => {
    button.addEventListener('click', async () => {
        button.disabled = true;
        try {
            await request('/api/folders/open', {kind: button.dataset.folder});
        } catch (error) {
            toast(error.message);
        } finally {
            button.disabled = false;
        }
    });
});

const boardSetup = new BoardSetup({request, notify: toast, changed: () => {
    dirty = true;
    set('settingsStatus', 'Apply your changes before starting');
}});

const cameraPicker = new CameraPicker({request, changed: () => {
    dirty = true;
    set('settingsStatus', 'Apply your changes before starting');
}});

const takeover = new CameraTakeover({request, apply: s => update(s), notify: toast});

function initializeForm(s) {
    boardSetup.initialize(s);
    cameraPicker.initialize(s.camera.device, {locked: s.configured || s.replay, actual: s.camera_actual});
    initialized = true;
}

function heatmap(id, values) {
    const grid = $(id);
    const key = JSON.stringify(values);
    if (grid.dataset.values === key) return;
    grid.dataset.values = key;
    grid.replaceChildren();
    const maximum = Math.max(1, ...values.flat());
    for (const count of values.flat()) {
        const cell = document.createElement('span');
        cell.textContent = count || '·';
        if (count) cell.style.background = `rgba(103,153,100,${.13 + .50 * Math.sqrt(count / maximum)})`;
        cell.title = `${count} detected training corners`;
        grid.append(cell);
    }
}

function updateGoals(s) {
    const goals = s.diagnostic_guide?.steps || (['collecting', 'fitting'].includes(s.phase) ? s.goals : s.report?.regions || s.goals);
    const key = JSON.stringify([goals, s.goal?.key, s.training_count, s.validation_count]);
    if (key === goalsKey) return;
    goalsKey = key;
    const isDone = goal => goal.status ? goal.status === 'passed' : goal.done;
    set('goalsLabel', s.diagnostic_guide ? 'Diagnostic holds · saved, not qualified' : goals.some(goal => goal.key.startsWith('check-')) ? 'Geometric checks' : 'Movements');
    $('goals').replaceChildren();
    for (const goal of goals) {
        const chip = document.createElement('span');
        chip.textContent = `${isDone(goal) ? '✓ ' : goal.status === 'failed' ? '! ' : ''}${movementTitle(goal.title)}`;
        chip.classList.toggle('done', isDone(goal));
        chip.classList.toggle('failed', goal.status === 'failed');
        chip.classList.toggle('current', goal.key.replace(/^check-/, '') === s.goal?.key.replace(/^check-/, ''));
        chip.title = ({passed:'Passed under this fit', failed:'Saved measurement still fails', confirm:'Confirm the corrected area with a new image', missing:'No check captured here yet'})[goal.status] || '';
        $('goals').append(chip);
    }
    set('goalCount', `${goals.filter(g => !isDone(g)).length} remaining`);
    set('trainingCount', s.training_count);
    set('validationCount', s.validation_count);
}

function updateSavedViews(s) {
    const views = s.saved_views || [];
    show('savedPanel', views.length > 0);
    const key = JSON.stringify([s.session, views]);
    if (key === savedViewsKey) return;
    savedViewsKey = key;
    set('savedCount', `${views.length} saved pairs`);
    const used = views.filter(v => v.status === 'used').length;
    const checks = views.filter(v => v.role === 'validation').length;
    set('savedUsage', `${used ? `${used} used in fit` : `${s.training_count} for fitting`} · ${checks} check${checks === 1 ? '' : 's'}`);
    const labels = {used: 'In fit', training: 'For fitting', passed: 'Check passed', failed: 'Check failed', pending: 'Check saved', excluded: 'Excluded', replaced: 'Replaced'};
    $('savedViews').replaceChildren();
    views.forEach((view, index) => {
        const link = document.createElement('a');
        link.href = `/api/captures/${encodeURIComponent(view.id)}?thumbnail=false`;
        link.title = `Download original stereo pair · ${view.id}`;
        const image = document.createElement('img');
        image.src = `/api/captures/${encodeURIComponent(view.id)}`;
        image.alt = `Saved stereo pair ${index + 1}`;
        image.loading = 'lazy';
        const label = document.createElement('span');
        label.textContent = `${index + 1} · ${labels[view.status]}${view.attempt ? ` · attempt ${view.attempt}` : ''}${view.replaced_by_attempt ? ` by attempt ${view.replaced_by_attempt}` : ''}${view.historical ? ' · history' : ''}`;
        link.title += `\n${view.exclusion_reason || view.failed_checks?.join('; ') || ''}`;
        link.append(image, label);
        $('savedViews').append(link);
    });
}

function updateGuide(s) {
    const labels = {
        ready: 'Board check',
        collecting: 'Training',
        fitting: 'Fitting',
        validating: 'Verification',
        done: 'Complete',
        needs_attention: 'Stopped',
        replay: 'Replay'
    };
    const refining = s.phase === 'collecting' && !!s.refinement_reason;
    const reviewing = s.phase === 'needs_attention' && !s.replay;
    show('calculationProgress', !!s.calculation);
    if (s.calculation) {
        const c = s.calculation;
        set('calculationTitle', `Calculation · ${c.percent}%`);
        $('calculationBar').value = c.percent;
        const stage = {preparing:'Preparing calculation', left_intrinsics:'Fitting left camera',
            right_intrinsics:'Fitting right camera', stereo_extrinsics:'Fitting stereo alignment',
            complete:'Calculation finished'}[c.stage];
        set('calculationStage', c.stage === 'stability'
            ? `Stability checks: ${c.completed_checks} / ${c.total_checks} complete` : stage || c.stage);
        set('calculationElapsed', `${Math.round(c.elapsed_seconds || 0)} seconds elapsed · preview stays live`);
    }
    show('readiness', !!s.progress && !s.replay);
    if (s.progress) {
        const p = s.progress;
        set('readinessTitle', s.phase === 'done' ? 'Checks complete · 100%' : `Evidence readiness · ${p.percent}%`);
        $('readinessBar').value = p.percent;
        set('readinessRemaining', s.phase === 'done' ? 'Training stability and every fresh check pass.'
            : `At least ${p.minimum_captures_remaining} more captures. Remaining: ${p.training_remaining} training goals and ${p.checks_remaining} fresh checks; some goals can share a capture. Reassessing after each fit.`);
        set('readinessReason', s.refinement_reason || (p.stability ? p.stability.reason : 'Collecting pose coverage before assessing stability.'));
    }
    set('phase', reviewing ? 'Stopped' : s.paused && s.phase !== 'done' ? 'Paused' : s.retry ? 'Retry' : refining ? 'Corrective training' : labels[s.phase] || s.phase);
    const step = s.diagnostic_guide ? 'collect' : ({
        ready: 'setup',
        collecting: 'collect',
        fitting: 'collect',
        validating: 'collect',
        done: 'result',
        needs_attention: 'result',
        replay: 'result'
    })[s.phase];
    document.querySelectorAll('[data-step]').forEach(el => el.classList.toggle('active', el.dataset.step === step));
    const adjustment = s.adjustment || {kind: 'unavailable'};
    const collecting = !s.replay && (!!s.diagnostic_guide || ['collecting', 'validating'].includes(s.phase));
    $('previewSource').disabled = !!(s.replay || s.diagnostic_guide);
    $('projection').disabled = !!s.diagnostic_guide;
    // The detected-frame view shows the cross on the exact image measured.
    // Never overlay an old detected centre on a newer live frame.
    if (collecting && (!guidedPreview || (s.diagnostic_guide &&
        ($('previewSource').value !== 'measured' || $('projection').value !== 'raw'))) && s.frame_id >= 0) {
        $('previewSource').value = 'measured';
        $('projection').value = 'raw';
        video.reset();
        guidedPreview = true;
    } else if (!collecting) guidedPreview = false;
    const checking = !s.replay && s.phase === 'validating';
    const holding = collecting && !s.paused && adjustment.kind === 'ready';
    const holdPercent = holding ? Math.round(Math.max(0, Math.min(1, s.hold_progress || 0)) * 100) : 0;
    const holdMessage = holdPercent > 0 ? 'Holding steady' : 'Waiting for steady board';
    const edgeOverlay = $('previewSource').value === 'measured' && $('projection').value === 'raw';
    let title = s.goal ? movementTitle(s.goal.title) : 'Vary the board pose';
    if (checking && adjustment.kind === 'move' && s.goal) title = `Verify ${movementTitle(s.goal.title).toLowerCase()}`;
    if (refining && adjustment.kind === 'move' && s.goal) title = `Improve ${movementTitle(s.goal.title).toLowerCase()}`;
    let instruction = 'Keep the board visible in both cameras.';
    if (adjustment.kind === 'spread') {
        title = 'Move to another part of the surface';
        instruction = 'Too close to where the board has already rested. Move its centre outside the grey rings, then let go.';
    } else if (adjustment.kind === 'move') {
        instruction = $('previewSource').value === 'measured'
            ? 'Move the white cross inside the blue circle. Tilting is allowed.'
            : 'Move the printed pattern’s centre inside the blue circle. Tilting is allowed.';
    } else if (adjustment.kind === 'tilt') {
        title = `Tilt ${adjustment.edge} edge`;
        instruction = `Bring the ${edgeOverlay ? 'highlighted' : 'printed'} ${adjustment.edge} edge toward the cameras. `
            + (s.goal?.target ? 'Stay in the target area.' : 'Any position is fine; keep the pattern visible in both views.');
    } else if (adjustment.kind === 'distance') {
        title = adjustment.direction === 'closer' ? 'Move closer' : 'Move farther';
        instruction = adjustment.direction === 'closer' ? 'Move the board toward the cameras.' : 'Move the board away from the cameras.';
    } else if (adjustment.kind === 'surface') {
        instruction = `${s.goal?.instruction || 'Lay the board flat on your work surface, then let go.'} It is saved once it has rested still for a second.`;
    } else if (holding && (s.goal?.kind === 'surface' || s.goal?.key?.startsWith('check-surface'))) {
        title = 'Leave it resting';
        instruction = holdPercent > 0 ? 'Hands off: saving when it has been still for a second.'
            : 'Let go of the board. It must rest still on the table; a hand-held board is not saved.';
    } else if (holding) {
        title = 'Hold still';
        instruction = holdPercent > 0 ? 'Keep holding steady until the capture is saved.' : 'Hold the board steady to start the capture hold.';
    }
    if (collecting && s.common_corners < 12) {
        instruction = 'Move or tilt the board beside the support rod. Keep at least 12 shared corners visible and keep the rig fixed.';
    }
    if (s.phase === 'ready') {
        title = 'Show your board';
        instruction = 'Show your board to both cameras.';
    }
    if (s.phase === 'fitting') {
        title = 'Calculating';
        instruction = 'Keep the cameras fixed. Fitting geometry and checking how strongly it depends on individual views.';
    }
    if (s.phase === 'done') {
        title = 'Geometric checks passed';
        instruction = 'Calibration ready to download. Occluded areas and physical depth accuracy remain unverified.';
    }
    if (s.phase === 'needs_attention') {
        title = 'Calibration stopped';
        instruction = s.stop_reason || s.message;
    }
    if (s.replay) {
        title = 'Review a saved session';
        instruction = 'Read-only replay.';
    }
    set('goalTitle', title);
    show('guideContext', checking || refining || reviewing);
    const region = s.goal?.title?.replace(/^Check /, '') || '';
    set('guideContext', reviewing ? 'The automatic round limit was reached, so capture stopped instead of looping. The fit, checks and history are kept; see the measurements below.'
        : refining ? 'Corrective training: add the requested views, then every area is verified again after refitting.'
        : checking ? `${s.retry ? 'Retry' : 'Verification'} · ${region} · attempt ${s.attempt || 1}. ${s.retry ? 'The new capture automatically replaces this region’s previous attempt.' : 'Fresh image to check the frozen calibration.'}` : '');
    show('retryNotice', !!s.failure);
    if (s.failure) {
        const failed = s.failure;
        const area = failed.region?.replace(/^check-/, '').replaceAll('-', ' ') || 'this region';
        set('retryTitle', `Check failed · ${area} · attempt ${failed.attempt}`);
        set('retryDetails', failed.failed_checks?.join('; ') || failed.error || 'Measurement failed.');
        show('retryMetrics', !!failed.rectified);
        if (failed.rectified) {
            const r = failed.rectified;
            set('retryMetrics', `Native camera RMS L / R: ${number(failed.left_reprojection_rms_px, 3)} / ${number(failed.right_reprojection_rms_px, 3)} px.\n`
                + `Native stereo RMS L→R / R→L: ${number(failed.left_to_right_rms_px, 3)} / ${number(failed.right_to_left_rms_px, 3)} px.\n`
                + (failed.acceptance_metric === 'equal_angle'
                    ? `Equal-angle epipolar, used for pass/fail (${r.all.count} shared corners): median ${number(failed.median_px, 3)}, P95 ${number(failed.p95_px, 3)} px.\n`
                      + `Perspective rectification (magnified at wide angles): median ${number(r.all.median_px, 3)}, P95 ${number(r.all.p95_px, 3)} px.\n`
                    : `Full field (${r.all.count} shared corners): median ${number(r.all.median_px, 3)}, P95 ${number(r.all.p95_px, 3)} px.\n`)
                + `Visible output (${r.in_view.count} corners): median ${number(r.in_view.median_px, 3)}, P95 ${number(r.in_view.p95_px, 3)} px.\n`
                + (r.angular && failed.acceptance_metric !== 'equal_angle' ? `Equal-angle diagnostic (not this candidate's pass criterion): median ${number(r.angular.median_px, 3)}, P95 ${number(r.angular.p95_px, 3)}.\n` : '')
                + 'Rectification can magnify edge errors. Visible-output statistics do not replace the full-field check.');
        }
        const url = `/api/captures/${encodeURIComponent(failed.name)}`;
        if ($('retryImage').getAttribute('src') !== url) $('retryImage').setAttribute('src', url);
        $('retryImageLink').href = `${url}?thumbnail=false`;
        set('retryNext', reviewing ? 'No further automatic retries or training rounds: earlier ones did not fix this area.'
            : refining ? 'This weakness needs more training. Follow the highlighted region or tilt; refitting and fresh verification follow automatically.'
            : 'Hold the pattern in this circle for a new capture. Keep the board surface flat and hold still; previous attempts remain in history.');
    }
    set('instruction', instruction);
    show('edgeLegend', collecting && !!s.goal && edgeOverlay);
    show('edgeViewHint', collecting && ['tilt', 'distance'].includes(adjustment.kind) && !edgeOverlay);
    show('illustration', collecting && !!s.goal);
    set('guideLabel', s.phase === 'done' ? 'RESULT' : holding ? 'AUTO CAPTURE' : 'NEXT MOVEMENT');
    updateMovementGuide(adjustment, s.board, {
        holding, paused:s.paused, goal:s.goal, comparison:!!s.diagnostic_guide,
    });
    let captureMessage = s.message;
    if (reviewing) captureMessage = 'Stopped';
    else if (s.paused) captureMessage = 'Paused';
    else if (s.phase === 'fitting') captureMessage = 'Calculating — you can move the board';
    else if (s.retry) captureMessage = holding ? `Retry: ${holdMessage.toLowerCase()}` : `Check failed—recapture attempt ${s.attempt}`;
    else if (holding) captureMessage = holdMessage;
    else if (refining) captureMessage = 'Collect corrective training';
    else if (s.just_captured && !holding) captureMessage = 'Captured — move to the next pose';
    else if (s.common_corners < 12) captureMessage = s.common_corners ? `${s.common_corners}/12 shared corners — move the board around the obstruction` : 'Board not found — check the board selection and visibility';
    else if (s.message.startsWith('This pose is already covered')) captureMessage = 'Follow the next movement.';
    else if (s.message === 'Board detected in both cameras.') captureMessage = 'Board detected';
    set('captureMessage', captureMessage);
    show('captureStatus', !s.replay && !['done', 'fitting'].includes(s.phase));
    $('captureMessage').title = s.message;
    set('holdPercent', `${holdPercent}%`);
    $('holdFill').style.width = `${holdPercent}%`;
    $('holdTrack').setAttribute('aria-valuenow', holdPercent);
    show('start', !s.configured && !s.replay);
    $('start').disabled = dirty || busy || s.common_corners < 12 || !!s.error;
    show('pause', s.configured && s.phase !== 'done' && !reviewing);
    $('pause').dataset.action = s.paused ? 'resume' : 'pause';
    set('pause', s.paused ? 'Resume' : 'Pause');
    show('undo', s.phase === 'collecting' && s.training_count > 0 && !s.replay);
    show('surfaceFull', !!s.surface_full_allowed);
    show('reconnect', !!s.error && !s.replay);
    show('fit', !s.diagnostic_only);
    show('beginDiagnostics', !!s.diagnostic_guide && !s.diagnostic_guide.started && s.diagnostic_guide.stage !== 'stopped');
    $('beginDiagnostics').disabled = busy || !!s.error;
    show('stopDiagnostics', !!s.diagnostic_guide?.active);
    $('fit').disabled = s.phase !== 'collecting' || !s.can_fit || busy || s.replay || s.diagnostic_only;
    if (s.diagnostic_only) {
        set('phase', 'Diagnostics');
        set('guideLabel', 'DIAGNOSTICS');
        set('goalTitle', 'Observe the frozen calibration');
        set('instruction', 'Hold the board stationary at the diagnostic positions. These recordings do not train or qualify the calibration.');
        set('guideContext', 'Training and verification capture are disabled. Reopen the session normally when ready for fresh guided checks.');
        show('guideContext', true);
        for (const id of ['start', 'pause', 'undo', 'fit', 'reconnect', 'captureStatus', 'retryNotice']) show(id, false);
        const g = s.diagnostic_guide;
        if (g) {
            const percent = Math.round(100 * Math.max(0, Math.min(1, g.progress)));
            set('goalTitle', g.done ? 'All diagnostic holds saved' : `${g.step}/${g.total} · ${g.title}`);
            set('instruction', g.instruction);
            set('guideContext', 'Use a rigid support and rotate only when asked. Each hold settles for 3 seconds, then records for 5 seconds. Failed alignment is recorded too. Diagnostic evidence does not train or qualify the calibration.');
            show('captureStatus', true);
            set('captureMessage', `${g.message} Left ${g.counts.left} · right ${g.counts.right} · shared ${g.counts.shared}/12 minimum.`);
            $('captureMessage').title = g.message;
            set('holdPercent', g.done ? 'Saved' : `${percent}%`);
            $('holdFill').style.width = `${g.done ? 100 : percent}%`;
            $('holdTrack').setAttribute('aria-valuenow', g.done ? 100 : percent);
            show('illustration', !g.done && g.stage !== 'stopped');
            updateMovementGuide(adjustment, s.board, {
                holding:['settling', 'sampling'].includes(g.stage), paused:!g.active, goal:s.goal, comparison:true,
            });
            show('readiness', false);
        }
    }
}

function updateResults(s) {
    if (s.diagnostic_guide) {
        show('results', false);
        resultsKey = null;
        return;
    }
    const key = JSON.stringify([s.has_model, s.phase, s.report, s.candidate, s.fit_rms, s.refinement_reason]);
    if (key === resultsKey) return;
    resultsKey = key;
    show('results', s.has_model || !!s.report);
    set('fitRms', s.fit_rms ? `${s.fit_rms.map(v => number(v, 3)).join(' / ')} px` : '—');
    const report = s.report;
    show('qualitySummary', !!report);
    // Board size in checks versus training: a warning only, never a pass/fail criterion.
    const size = report?.size_consistency;
    show('sizeConsistency', !!size?.difference_percent || !!size?.warning);
    set('sizeConsistency', size?.message || '');
    $('sizeConsistency').classList.toggle('warning', !!size?.warning);
    const surface = s.report?.work_surface;
    show('workSurface', !!surface);
    set('workSurface', surface?.message || '');
    $('workSurface').classList.toggle('warning', !!surface?.warning);
    const statusLabel = value => ({passed:'Passed', failed:'Failed', pending:'Pending'})[value] || 'Pending';
    set('geometryStatus', statusLabel(report?.geometry_status));
    set('rectificationStatus', statusLabel(report?.rectification_status));
    const passed = report?.passed && !s.refinement_reason;
    const failures = report?.validation_views?.filter(v => v.active && !v.passed).length || 0;
    const complete = report?.goals_complete;
    const fitFailed = report && !report.fit_passed;
    const checking = s.phase === 'validating' && !passed && !fitFailed && !failures;
    set('resultTitle', s.phase === 'needs_attention' ? 'Calibration stopped' : s.refinement_reason ? 'Refining calibration' : passed ? 'Geometric checks passed' : fitFailed || failures ? 'Retrying' : checking ? 'Checking geometry' : 'Keep following the guide');
    set('resultBadge', passed ? 'Passed' : complete || failures || fitFailed ? 'Needs attention' : 'Pending');
    $('resultBadge').classList.toggle('warning', !!failures || !!fitFailed);
    const regions = report?.regions || [];
    const summary = [['passed', 'passed'], ['failed', 'to improve'], ['confirm', 'to confirm'], ['missing', 'unchecked']]
        .map(([status, label]) => {
            const count = regions.filter(region => region.status === status).length;
            return count ? `${count} ${label}` : '';
        }).filter(Boolean).join(' · ');
    set('resultText', passed ? 'The current fresh attempt passes in every required area. Previous attempts remain in history.' : regions.length ? `Areas: ${summary}` : checking ? 'Your saved captures built the fit. New images check each area.' : 'Capture, accuracy checks and retries run automatically.');
    set('retryReason', s.refinement_reason || '');
    show('retryReason', !!s.refinement_reason);
    set('baseline', report ? `${number(report.baseline_mm)} mm` : 'Pending');
    $('viewResults').replaceChildren();
    for (const [index, view] of(report?.validation_views || []).entries()) {
        const row = document.createElement('tr');
        const area = view.goals?.map(key => key.replace(/^check-/, '').replaceAll('-', ' ')).join(', ');
        const rectified = view.rectified;
        const perspective = rectified ? `All ${rectified.all.count}: ${number(rectified.all.median_px, 3)} / ${number(rectified.all.p95_px, 3)}; in view ${rectified.in_view.count}: ${number(rectified.in_view.median_px, 3)} / ${number(rectified.in_view.p95_px, 3)}` : '—';
        // Show the metric that decided this check first; the other stays as context.
        const rectifiedText = rectified && view.acceptance_metric === 'equal_angle' && rectified.angular
            ? `Equal-angle ${number(rectified.angular.median_px, 3)} / ${number(rectified.angular.p95_px, 3)} · perspective ${perspective}`
            : perspective;
        const history = view.superseded_by ? `Replaced by attempt ${view.replaced_by_attempt}. ` : view.reused ? 'Historical evidence. ' : '';
        for (const value of [`${index + 1} · ${area || view.name.slice(0, 8)} · attempt ${view.attempt}`, `${number(view.left_reprojection_rms_px, 3)} / ${number(view.right_reprojection_rms_px, 3)}`, `${number(view.left_to_right_rms_px, 3)} / ${number(view.right_to_left_rms_px, 3)}`, rectifiedText, view.physical?.error || physicalText(view.physical), history + (view.passed ? 'Pass' : view.error || view.failed_checks?.join('; ') || 'Review')]) {
            const cell = document.createElement('td');
            cell.textContent = value;
            row.append(cell);
        }
        row.lastChild.className = view.passed ? 'pass' : 'fail';
        $('viewResults').append(row);
    }
    $('artifacts').replaceChildren();
    show('artifacts', !!passed);
    if (s.candidate)
        for (const [filename, label] of [
                ['stereo_params.npz', 'Calibration NPZ'],
                ['stereo_params.yaml', 'Calibration YAML'],
                ['report.json', 'Validation report'],
                ['physical_report.json', 'Millimetre diagnostics']
            ]) {
            if (filename === 'report.json' && !report) continue;
            if (filename === 'physical_report.json' && !report?.physical_diagnostics_available) continue;
            const link = document.createElement('a');
            link.href = `/api/artifacts/${s.candidate}/${filename}`;
            link.textContent = `${label} ↓`;
            $('artifacts').append(link);
        }
}

function update(s) {
    const changed = state?.workspace_id !== s.workspace_id;
    state = s;
    if (changed) {
        guidedPreview = false;
        initialized = false;
        dirty = false;
        video.reset();
        savedViewsKey = null;
        goalsKey = null;
        resultsKey = null;
        inspector.clear('Waiting for frame');
        show('frame', false);
        show('emptyFrame', true);
        $('projection').value = 'raw';
        $('previewSource').value = s.replay ? 'measured' : 'live';
        $('previewSource').disabled = !!s.replay;
    }
    sessions.update(s);
    updateFolders(s);
    const picker = s.phase === 'picker';
    show('streamOnly', !picker);
    $('streamOnly').dataset.action = s.stream_only ? 'resume_detection' : 'stream_only';
    $('streamOnly').disabled = busy || !!s.diagnostic_guide;
    set('streamOnly', s.stream_only ? 'Resume board detection' : 'Stream only');
    if (s.stream_only && $('previewSource').value !== 'live' && !s.replay) {
        $('previewSource').value = 'live';
        video.reset();
    }
    show('sessionLanding', picker);
    show('calibrationWorkspace', !picker);
    show('resultsShortcut', !!s.has_model && !s.diagnostic_guide);
    if (picker) {
        set('connection', 'Ready');
        $('connection').classList.add('online');
        return;
    }
    updateBoardGraphic(s.board);
    if (presets && !initialized) initializeForm(s);
    cameraPicker.locked = !!(s.configured || s.replay);
    cameraPicker.observeActual(s.camera.device, s.camera_actual);
    set('connection', s.stream_only ? 'Stream only' : s.replay ? 'Replay connected' : s.error ? 'Needs attention' : 'Connected');
    $('connection').classList.add('online');
    show('error', !!s.error);
    set('error', s.error || '');
    // A saved session's camera mode against what the camera offers, checked on opening.
    const mode = !s.replay && s.camera_mode;
    show('cameraMode', !!mode);
    set('cameraMode', mode ? mode.message : '');
    $('cameraMode').classList.toggle('error', mode?.level === 'error');
    takeover.update(s);
    // frame_id belongs to detection, which can be suspended while live video advances.
    if (s.error || (video.matched && s.frame_id < 0)) {
        inspector.clear(s.error ? 'Preview unavailable' : 'Waiting for frame');
        if (!$('frame').hidden) video.reset();
    }
    show('setupPanel', !s.configured && !s.replay);
    const recording = s.inspection_recording;
    show('inspectionRecording', !!recording);
    if (recording) {
        set('inspectionRecordingStatus', recording.error ? `Recording failed: ${recording.error}`
            : s.diagnostic_guide?.stage === 'waiting' ? 'Ready · press Begin diagnostics to record'
            : `${recording.active ? 'Recording' : 'Saved'} · ${recording.frames} ${recording.save_images ? 'images + readings' : 'detection frames'}`);
        $('inspectionRecordingStatus').title = recording.path;
        show('stopInspection', recording.active);
    }
    updateGuide(s);
    updateGoals(s);
    updateSavedViews(s);
    updateResults(s);
    for (const [i, eye] of ['left', 'right'].entries()) {
        set(`${eye}Corners`, s.quality[i]?.corners ?? '—');
        set(`${eye}Square`, `${number(s.quality[i]?.square_px, 1)} px / square`);
        heatmap(`${eye}Coverage`, s.coverage[eye]);
    }
    set('sharedCorners', s.common_corners);
    if (s.error) set('frameRate', 'Preview stopped · see error');
    if (!video.matched && !s.error) inspector.update(s, $('projection').value, false);
    $('frameWrap').style.setProperty('--stereo-aspect', `${s.camera.width}/${s.camera.height}`);
    $('frameWrap').style.setProperty('--eye-aspect', `${s.camera.width / 2}/${s.camera.height}`);
    set('sessionPath', s.session || 'A session is created when collection starts.');
    set('modeDetails', `${s.camera.lens_model || 'fisheye'} · ${s.camera.width} × ${s.camera.height} stereo · ${s.camera.width/2} × ${s.camera.height} per eye · ${s.board.square_mm} mm squares · ${s.board.dictionary} · ${s.board.legacy ? 'legacy' : 'modern'} layout`);
    set('timings', Object.entries(s.timings || {}).map(([key, value]) => `${key.replaceAll('_', ' ')}: ${number(value, 1)}`).join(' · '));
    const spread = eye => s.quality[eye]?.corner_spread_median_px;
    set('sharpness', s.quality.length ? `Recognized markers: left ${s.quality[0].markers ?? '—'}, right ${s.quality[1].markers ?? '—'}. `
        + (spread(0) != null || spread(1) != null
            ? `Corner sharpness (typical position uncertainty): left ${number(spread(0), 2)} px, right ${number(spread(1), 2)} px; capture waits while either exceeds 1 px.`
            : `Board-region sharpness (advisory): left ${number(s.quality[0].sharpness, 0)}, right ${number(s.quality[1].sharpness, 0)}.`) : '');
    $('projection').options[1].disabled = !s.has_model;
}

async function poll() {
    const start = performance.now();
    try {
        const revision = state?.workspace_id;
        const s = await request('/api/state');
        if (!sessions.busy && revision === state?.workspace_id) {
            update(s);
        }
    } catch (error) {
        inspector.clear('Preview disconnected');
        video.reset();
        set('connection', 'Disconnected');
        $('connection').classList.remove('online');
        show('error', true);
        set('error', `Connection lost. Captures remain on disk. ${error.message}`);
    }
    setTimeout(poll, Math.max(0, 100 - (performance.now() - start)));
}

document.querySelectorAll('[data-action]').forEach(button => button.addEventListener('click', async () => {
    if (busy) return;
    busy = true;
    button.disabled = true;
    try {
        update(await request('/api/control', {
            action: button.dataset.action
        }));
    } catch (error) {
        toast(error.message);
    } finally {
        busy = false;
        button.disabled = false;
    }
}));

document.querySelectorAll('[data-eye]').forEach(button => {
    if (button.tagName !== 'BUTTON') return;
    button.addEventListener('click', () => {
        $('frameWrap').dataset.eye = button.dataset.eye;
        document.querySelectorAll('.eye-labels span').forEach((label, index) => {
            label.hidden = button.dataset.eye !== 'both' && button.dataset.eye !== ['left', 'right'][index];
            label.style.width = button.dataset.eye === 'both' ? '50%' : '100%';
        });
        document.querySelectorAll('button[data-eye]').forEach(el => el.setAttribute('aria-pressed', String(el === button)));
    });
});

$('setupForm').addEventListener('input', () => {
    dirty = true;
    set('settingsStatus', 'Apply your changes before starting');
});
$('setupForm').addEventListener('submit', async (event) => {
    event.preventDefault();
    if (busy) return;
    busy = true;
    let device = cameraPicker.value;
    if (/^\d+$/.test(device)) device = Number(device);
    const camera = {
        device,
        width: Number($('width').value),
        height: Number($('height').value),
        fps: Number($('fps').value),
        swap: $('swap').checked,
        lens_model: $('lensModel').value,
        pixel_format: $('pixelFormat').value
    };
    try {
        update(await request('/api/configure', {
            board: boardSetup.selected(),
            camera
        }));
        dirty = false;
        set('settingsStatus', 'Settings applied');
        video.reset();
    } catch (error) {
        toast(error.message);
    } finally {
        busy = false;
    }
});

document.addEventListener('keydown', event => {
    if (!$('sessionDialog').open && event.code === 'Space' && !['INPUT', 'SELECT', 'TEXTAREA', 'BUTTON'].includes(document.activeElement.tagName) && !$('pause').hidden) {
        event.preventDefault();
        $('pause').click();
    }
});

try {
    const setup = await request('/api/setup');
    presets = setup.presets;
    boardSetup.load(presets);
    cameraPicker.load(setup.devices);
} catch (error) {
    toast(error.message);
}
poll();
video.run();
