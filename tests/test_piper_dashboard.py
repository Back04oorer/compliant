"""Fast Grasp dashboard routes and media responses."""
import http.client
import json
import threading
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from urllib.parse import urlencode

import pytest

from sim.piper_compliance import dashboard, dashboard_share
from sim.piper_fast_grasp import POSE_CONFIG
from sim.piper_fast_grasp.run_record import record_run, write_status


@contextmanager
def serve(handler, **settings):
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    for key, value in settings.items():
        setattr(server, key, value)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection(*server.server_address)

    def request(route, headers=None, method='GET', body=None):
        connection.request(method, route, headers=headers or {}, body=body)
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()

    try:
        yield request
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.fixture
def viewer(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, 'ROOT', tmp_path)
    with serve(dashboard.DashboardHandler) as get:
        yield get


def write_run(base, name):
    directory = base / name
    directory.mkdir(parents=True)
    cfg = dict(**POSE_CONFIG, initial_timesteps=512, steps=512, device='cpu', n_envs=1, seed=3)
    (directory/'config.json').write_text(json.dumps(cfg))
    (directory/'progress.json').write_text('{"phase":"complete","steps":1024}')
    return directory


def test_archived_episode_summary_is_used_only_without_csv(tmp_path):
    from sim.piper_fast_grasp.monitor import episode_summary

    path = tmp_path / 'monitor.csv'
    saved = tmp_path / 'monitor_summary.json'
    saved.write_text('{"count":1000,"recent":[],"trend":[{"episode":1000}],"sampled":true}')
    assert episode_summary(path) == (1000, [], [{'episode': 1000}], True)
    path.write_text('#{}\ntouched_both,success,best_lift_m,best_alignment_m\nTrue,True,0.2,0\n')
    assert episode_summary(path)[0] == 1
    path.unlink()
    saved.write_text('{}')
    assert episode_summary(path) == (0, [], [], False)


def test_protected_dashboard_shares_only_selected_runs_and_replays(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, 'ROOT', tmp_path)
    cube = dashboard_share.RUN
    old = 'lift20/ppo_vertical_gpu_04'
    private = 'lift20/later_training'
    for key in (old, cube, private):
        run = write_run(tmp_path / 'outputs', key)
        (run / 'frame.jpg').write_bytes(key.encode())
        if key == cube:
            config = json.loads((run / 'config.json').read_text())
            config['resume'] = f'outputs/{old}/policy.pt'
            (run / 'config.json').write_text(json.dumps(config))
    video = tmp_path / 'outputs' / old / 'replays/grasp.mp4'
    video.parent.mkdir()
    video.write_bytes(b'0123456789')
    route = '/replays/ppo_vertical_gpu_04/grasp.mp4'
    api = '/api/fast-grasp'
    frame = '/media/fast-grasp/pose/frame.jpg'
    auth = {'Authorization': 'Basic test'}
    for shared in ({cube}, {old, cube}):
        with serve(dashboard_share.SharedDashboard, authorization=b'Basic test', shared_runs=shared) as get:
            for target in (api, api + '/runs', route, frame):
                assert get(target)[0] == 401
                assert get(target, method='HEAD')[0] == 401
            entries = json.loads(get(api + '/runs', auth)[2])
            assert {row['id'] for row in entries} == shared
            expected_parent = old if old in shared else None
            assert next(row for row in entries if row['id'] == cube)['parent'] == expected_parent
            current = json.loads(get(api, auth)[2])
            assert current['id'] == cube
            assert current['details']['source_checkpoint'].get('parent') == expected_parent
            assert get(frame, auth)[2] == cube.encode()
            for suffix in ('?run=' + private, '?run=' + cube + '&run=' + old, '?run='):
                assert get(api + suffix, auth)[0] == get(frame + suffix, auth)[0] == 404
            if old in shared:
                assert json.loads(get(api + '?run=' + old, auth)[2])['id'] == old
                assert get(frame + '?run=' + old, auth)[2] == old.encode()
                status, headers, body = get(route, dict(auth, Range='bytes=2-4'))
                assert (status, headers['Content-Range'], body) == (206, 'bytes 2-4/10', b'234')
            else:
                assert get(route, auth)[0] == 404
            assert get('/replays/ppo_vertical_gpu_04/policy.pt', auth)[0] == 404


def test_fast_grasp_page_live_metrics_and_camera(viewer, tmp_path):
    get = viewer
    for route in ('/', '/index.html', '/fast-grasp', '/fast-grasp/'):
        status, headers, body = get(route)
        assert status == 200 and b'/fast-grasp/live.js' in body
        assert "frame-ancestors 'none'" in headers['Content-Security-Policy']
    for route in ('/fast-grasp/style.css', '/fast-grasp/live.js'):
        assert get(route)[0] == 200
    assert get('/.git/config')[0] == 404
    assert get('/media/../../README.md')[0] == 404
    assert json.loads(get('/api/fast-grasp')[2]) == {'available': False}
    base = tmp_path/'outputs/nero_fast_grasp'
    old = base/'old_visual_session'
    old.mkdir(parents=True)
    (old/'config.json').write_text('{"robot":"nero_agx_gripper"}')
    (old/'progress.json').write_text('{"phase":"complete"}')
    assert json.loads(get('/api/fast-grasp')[2]) == {'available': False}
    run = write_run(base, 'pose_test')
    (run/'monitor.csv').write_text('#{}\nr,l,t,success,lost,touched_both,best_lift_m,best_alignment_m\n'
                                   '2,200,1,False,False,True,0.012,0.01\n')
    (run/'frame.jpg').write_bytes(b'frame')
    (run/'top.jpg').write_bytes(b'top')
    data = json.loads(get('/api/fast-grasp')[2])
    assert set(data['runs']) == {'pose'} and data['start'] == 512 and data['target'] == 1024
    assert data['runs']['pose']['recent'] == dict(n=1, contact=100, success=0, lift=12)
    assert get('/media/fast-grasp/pose/frame.jpg')[2] == b'frame'
    assert get('/media/fast-grasp/pose/top.jpg')[2] == b'top'
    assert get('/media/fast-grasp/pose/latest.zip')[0] == 404


def test_dashboard_preserves_range_requests_and_head_for_grasp_video(viewer, tmp_path):
    base = tmp_path / 'outputs/nero_fast_grasp'
    batch = write_run(base, 'pose_test') / 'best_rollouts/steps_0_512'
    batch.mkdir(parents=True)
    (batch / 'rank_01.mp4').write_bytes(b'0123456789')

    get = viewer
    route = '/media/fast-grasp/pose/steps_0_512/rank_01.mp4'
    status, headers, body = get(route, {'Range': 'bytes=2-5'})
    assert status == 206 and body == b'2345'
    assert headers['Content-Range'] == 'bytes 2-5/10'
    assert headers['Accept-Ranges'] == 'bytes'
    assert get(route, {'Range': 'bytes=-3'})[2] == b'789'
    assert get(route, {'Range': 'bytes=7-'})[2] == b'789'
    for invalid in ('bytes=50-', 'bytes=5-2', 'bytes=-0', 'bytes=0-1,5-6', 'invalid'):
        assert get(route, {'Range': invalid})[0] == 416
    status, headers, body = get(route, method='HEAD')
    assert status == 200 and headers['Content-Length'] == '10' and not body


def test_snapshot_uses_checkpoint_eval_until_final_eval(tmp_path):
    from sim.piper_fast_grasp.monitor import snapshot

    run = write_run(tmp_path, 'pose_test')
    def result():
        return snapshot(tmp_path, run)['runs']['pose']['evaluation']

    (run/'before_deterministic.json').write_text('[{"success": false}]')
    assert result() == dict(n=1, held=0, steps=512)
    (run/'checkpoint_eval.json').write_text(json.dumps(dict(steps=768, episodes=[dict(success=True)])))
    assert result() == dict(n=1, held=1, steps=768)
    (run/'after_deterministic.json').write_text('[{"success": false}]')
    assert result() == dict(n=1, held=0, steps=1024)


def test_training_catalog_selects_active_and_keeps_historical_media_separate(viewer, tmp_path):
    outputs = tmp_path/'outputs'
    old = write_run(outputs/'nero_fast_grasp', 'shared_name')
    (old/'progress.json').unlink()
    (old/'timing.json').write_text('{"final_timesteps":1024}')
    (old/'frame.jpg').write_bytes(b'historical')
    (old/'policy_side.jpg').write_bytes(b'historical preview')
    checkpoint = old/'policy.zip'
    checkpoint.write_bytes(b'weights')

    current = outputs/'lift20/shared_name'
    current.mkdir(parents=True)
    config = dict(POSE_CONFIG, task='lift20', steps=512)
    with record_run(current, config, checkpoint):
        (current/'frame.jpg').write_bytes(b'current')
        (current/'policy_side.jpg').write_bytes(b'current preview')
        write_status(current, 'training', 256)
        entries = json.loads(viewer('/api/fast-grasp/runs')[2])
        assert [(run['id'], run['phase'], run['steps']) for run in entries] == [
            ('lift20/shared_name', 'training', 256), ('nero_fast_grasp/shared_name', 'complete', 1024)]
        assert entries[0]['parent'] == entries[1]['id']
        assert entries[0]['checkpoint'] == 'policy.zip'
        assert entries[1]['parent'] is None
        active = json.loads(viewer('/api/fast-grasp')[2])
        assert active['id'] == 'lift20/shared_name'
        assert active['details']['config'] == config
        source = active['details']['source_checkpoint']
        assert source['path'] == str(checkpoint)
        assert source['parent'] == 'nero_fast_grasp/shared_name'

        history = '?' + urlencode({'run': 'nero_fast_grasp/shared_name'})
        details = json.loads(viewer('/api/fast-grasp' + history)[2])
        assert details['id'] == 'nero_fast_grasp/shared_name'
        assert details['runs']['pose']['phase'] == 'complete'
        assert viewer('/media/fast-grasp/pose/frame.jpg' + history)[2] == b'historical'
        assert viewer('/media/policy/side.mjpg' + history, method='HEAD')[0] == 200
        assert viewer('/media/fast-grasp/pose/frame.jpg')[2] == b'current'
        assert viewer('/media/fast-grasp/pose/frame.jpg?run=lift20%2F..%2Fnero_fast_grasp%2Fshared_name')[0] == 404


def test_training_lineage_keeps_legacy_branches_and_missing_sources(tmp_path):
    from sim.piper_fast_grasp.monitor import catalog, snapshot

    base = tmp_path/'outputs/lift20'
    scenarios = (
        ('baseline', 'missing/policy.pt', {}),
        ('fork-a', 'baseline/policy.pt', dict(layout_scale=2.0, seed=11, eval_seeds=[10000, 10001])),
        ('fork-b', 'baseline/latest.pt', dict(reward='lift20_vertical_xy', drift_cost_per_m_s=20.0)),
        ('resume-a', 'fork-a/policy.pt', dict(layout_scale=2.0, steps=2048, training_seconds=3600)),
    )
    for name, source, overrides in scenarios:
        run = write_run(base, name)
        config_file = run/'config.json'
        config = json.loads(config_file.read_text())
        config.update(task='lift20', reward='lift20_progress', drift_cost_per_m_s=0.0,
                      resume='outputs/lift20/' + source)
        config.update(overrides)
        config_file.write_text(json.dumps(config))

    training = {run['name']: run for run in catalog(tmp_path)}
    assert {name: run['parent'] for name, run in training.items()} == {
        'baseline': None, 'fork-a': 'lift20/baseline', 'fork-b': 'lift20/baseline', 'resume-a': 'lift20/fork-a',
    }
    assert training['baseline']['source_name'] == 'missing'
    assert training['baseline']['changes'] is None
    assert training['fork-b']['checkpoint'] == 'latest.pt'
    assert training['fork-a']['changes'] == dict(task=[dict(field='layout_scale', before=1.0, after=2.0)], reward=[])
    assert training['fork-b']['changes'] == dict(task=[], reward=[
        dict(field='reward', before='lift20_progress', after='lift20_vertical_xy'),
        dict(field='drift_cost_per_m_s', before=0.0, after=20.0),
    ])
    assert training['resume-a']['changes'] == dict(task=[], reward=[])
    details = snapshot(tmp_path, key='lift20/fork-a')['details']
    assert details['changes'] == training['fork-a']['changes']
    assert details['source_checkpoint']['path'] == 'outputs/lift20/baseline/policy.pt'


def test_failed_launch_remains_in_history_and_preserves_the_original_record(tmp_path):
    from sim.piper_fast_grasp.monitor import catalog, snapshot

    run = tmp_path/'custom'
    run.mkdir()
    config = dict(POSE_CONFIG, steps=512)
    with pytest.raises(RuntimeError, match='startup failure'):
        with record_run(run, config):
            raise RuntimeError('startup failure')
    assert catalog(tmp_path, run)[0]['phase'] == 'failed'
    assert snapshot(tmp_path, run, 'custom')['details']['config'] == config
    with pytest.raises(FileExistsError):
        with record_run(run, dict(POSE_CONFIG, steps=1024)):
            pytest.fail('An existing training record must be preserved')
    assert json.loads((run/'run.json').read_text())['config'] == config


def test_tracking_run_exposes_tracking_metrics_and_scoped_replay(viewer, tmp_path):
    run = tmp_path/'outputs/tcp_tracking/scratch'
    run.mkdir(parents=True)
    config = dict(robot='nero_agx_gripper', task='tcp_tracking', observation='joint_tcp_error',
                  n_envs=4, steps=256)
    with record_run(run, config):
        write_status(run, 'complete', 256, episodes=4)
    (run/'tracking_curve.json').write_text('[{"steps":256,"pos_mm":1.2}]')
    (run/'tracking.webm').write_bytes(b'replay')
    data = json.loads(viewer('/api/fast-grasp?run=tcp_tracking%2Fscratch')[2])
    state = data['runs']['pose']
    assert state['trend'] == [dict(steps=256, pos_mm=1.2)]
    assert state['episodes'] == 4 and state['replay'] and 'lift_target_m' not in state
    route = '/media/fast-grasp/tracking.webm'
    assert viewer(route + '?run=tcp_tracking%2Fscratch')[2] == b'replay'
    assert viewer(route + '?run=tcp_tracking%2F..%2Fscratch')[0] == 404


def test_paired_trajectory_media(viewer, tmp_path):
    route = '/replays/tcp_tracking_03/'
    folder = tmp_path/'outputs/tcp_tracking/lift20_domain_03/paired_30'
    folder.mkdir(parents=True)
    (folder/'metrics.json').write_text('{"cases":[]}')
    (folder/'case_30.webm').write_bytes(b'video')
    (folder/'paired_traces.npz').write_bytes(b'trace')
    assert viewer(route)[0] == 200
    assert viewer(route+'metrics.json')[2] == b'{"cases":[]}'
    status, headers, body = viewer(route+'case_30.webm', {'Range':'bytes=1-3'})
    assert (status, body) == (206, b'ide')
    assert headers['Content-Type'] == 'video/webm'
    assert viewer(route+'paired_traces.npz')[0] == 404


def test_new_scene_labels_follow_config_and_both_replays_are_available(viewer, tmp_path):
    base = tmp_path / 'outputs/lift20'
    old = write_run(base, 'd435_name_only')
    new = write_run(base, 'renamed_run')
    config = json.loads((new/'config.json').read_text())
    config.update(scene='d435-right', resume=str(old/'policy.pt'))
    (new/'config.json').write_text(json.dumps(config))
    runs = {r['name']: r for r in json.loads(viewer('/api/fast-grasp/runs')[2])}
    assert runs[old.name]['scene'] is None
    assert runs[new.name]['scene'] == 'd435-right'
    assert runs[new.name]['changes']['task'] == [
        dict(field='scene', before='original', after='d435-right')]

    route = '/replays/d435_right_30hz/'
    folder = tmp_path/'outputs/pose_student/d435_right_30hz'
    folder.mkdir(parents=True)
    for name in ('top_replay.mp4', 'student_replay.mp4'):
        (folder/name).write_bytes(b'0123456789')
    status, _, page = viewer(route)
    assert status == 200 and '新场景 · Pose Student' in page.decode()
    for name in ('top_replay.mp4', 'student_replay.mp4'):
        status, headers, body = viewer(route+name, {'Range': 'bytes=2-4'})
        assert (status, headers['Content-Type'], body) == (206, 'video/mp4', b'234')
    assert viewer(route+'student.pt')[0] == 404
