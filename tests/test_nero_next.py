"""Offline-only protocol, continuity and end-to-end tests for the right NERO."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import socket
import struct
import tempfile
import unittest

import h5py
import numpy as np

from next_nero import cli
from next_nero.guide import DemoClock, MOVES, LOOP, accepted, cue
from next_nero.ranges import JointRanges, summary
from next_nero.pipeline import Monitor, Recording, inspect_file, profile, train_model
from next_nero.stream import Decoder, GAIN, MOTOR_IDS, PERIOD, RAD, MotionStart
from student_feedback import JOINT_IDS, MIT_TARGETS


def packets(k):
    pos = [(i+1)*1000 + (i+1)*k for i in range(7)] + [0]
    for j, ident in enumerate(JOINT_IDS):
        yield ident, struct.pack(">ii", *pos[j*2:j*2+2])
    for j, ident in enumerate(MOTOR_IDS):
        yield ident, struct.pack(">hhi", 0, (-1)**j*(j*100+180+k%70), 0)
    for j, ident in enumerate(MIT_TARGETS):
        yield ident, struct.pack(">H6x", 33000+j*30+k)


def samples(decoder, start=0, stop=100, omit=()):
    result = []
    for k in range(start, stop):
        for j, (ident, data) in enumerate(packets(k)):
            if ident not in omit:
                sample = decoder.feed((k+1)*PERIOD+j*50000, ident, data)
                if sample is not None:
                    result.append(sample)
    return result


class NextTest(unittest.TestCase):
    def test_estimation_menu_does_not_record(self):
        args = SimpleNamespace()
        actions = []
        with patch("builtins.input", side_effect=["2", "1", "m", "3", "4", "5", "6", "b"]), \
                patch("builtins.print") as output, \
                patch.object(cli, "execute", lambda a: actions.append(a.action)):
            cli.menu(args)
        self.assertEqual(actions, ["check", "train", "monitor", "preview", "coverage"])
        self.assertNotIn("切换监听模式", str(output.call_args_list))
        self.assertNotIn("JS", str(output.call_args_list))

    def test_only_mit_is_accepted(self):
        with self.assertRaises(ValueError):
            Decoder("js")
        with self.assertRaises(ValueError):
            profile("js", "fixture")
        with patch("sys.argv", ["nero_next", "record", "--mode", "js"]), \
                patch("sys.stderr"), patch.object(cli, "execute") as execute:
            with self.assertRaises(SystemExit) as err:
                cli.main()
            self.assertEqual(err.exception.code, 2)
            execute.assert_not_called()
        for flags in ([], ["--mode", "mit"]):
            with patch("sys.argv", ["nero_next", "record", "--root", "fixture", *flags]), \
                    patch.object(cli, "observe") as observe:
                cli.main()
                _, root, meta = observe.call_args.args
                self.assertEqual(root, Path("fixture/mit"))
                self.assertEqual(meta["mode"], "mit")

    def test_guide_loop(self):
        self.assertEqual(len(MOVES), 10)
        self.assertEqual(LOOP, 18000)
        self.assertEqual({j for m in MOVES for j in m[3]}, set(range(1,8)))
        clock = DemoClock()
        for n, idx, remaining, frame in [(0, 0, 10, 0), (999, 0, 1, 249),
                                         (1000, 1, 10, 250), (5999, 5, 1, 1499),
                                         (6000, 6, 7, 1500), (6700, 7, 7, 1675),
                                         (7400, 8, 8, 1850), (8200, 9, 8, 2050),
                                         (8999, 9, 1, 2249), (9000, 0, 10, 0)]:
            step = cue(n, preview=True)
            self.assertEqual((step["index"], step["remaining"], step["frame"]),
                             (idx, remaining, frame))
            for state in ("preview", "preview_pause"):
                self.assertEqual(clock.frame(0, n, state), frame)
        self.assertEqual(cue(LOOP-1)["following"], cue(LOOP)["name"])
        self.assertEqual(cue(LOOP)["lap"], 2)

    def test_two_replays_share_one_countdown(self):
        clock = DemoClock()
        for lap in (0, 1):
            for i, (start, *_) in enumerate(MOVES):
                seconds = [10]*6 + [7, 7, 8, 8]
                length = seconds[i]*100
                begin = lap*LOOP + start*200
                for offset in (0, 4, length-1, length, length+4, 2*length-1):
                    step = cue(begin+offset)
                    self.assertEqual((step["index"],step["start"],step["end"]),
                                     (i, begin, begin+2*length))
                    self.assertEqual(step["repeat"], 1+offset//length)
                    self.assertEqual(step["remaining"], 2*seconds[i]-offset//100)
                    self.assertEqual(step["fraction"], offset/(2*length))
                    self.assertEqual(clock.frame(0, begin+offset, "record"),
                                     start*25+(offset%length)//4)

    def test_ranges_ignore_repositioning_and_short_fragments(self):
        spans = JointRanges()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"ranges.h5"
            meta = profile("mit", "fixture")
            log = Recording(path, meta)
            for start, angles in [(0, np.linspace(0, 8, 72)), (90, np.linspace(35, 39, 60)),
                                  (170, np.linspace(-20, 20, 12))]:
                for i, a in enumerate(angles, start):
                    q = np.full(7, np.deg2rad(a))
                    spans.add(i*PERIOD, q)
                    log.add(i*PERIOD, np.stack([q, q, q, q*0, q*0]))
                if start == 0:
                    spans.pause()
                    log.pause()
                if start == 90:
                    self.assertEqual(spans.snapshot(), [[4.]*7, [8.]*7])
            spans.pause()
            log.close()
            self.assertEqual(spans.snapshot(), [[0.]*7, [8.]*7])
            n, count, angles = summary([path], meta)
            self.assertEqual((n, count), (132, 2))
            np.testing.assert_allclose(angles, [[0.]*7, [39.]*7, [8.]*7], atol=1.e-5)

    def test_offline_preview(self):
        args = SimpleNamespace(action="preview", root=Path("."), text=False, seconds=None)
        with patch.object(cli, "listen") as listen, patch.object(cli, "Recording") as log, \
                patch.object(cli, "keyboard", return_value=nullcontext(None)), \
                patch.object(cli, "Guide") as gui:
            window = gui.return_value.__enter__.return_value
            window.key.side_effect = (b"r", b"r", b"q")
            cli.execute(args)
            self.assertEqual([c.args[3] for c in window.show.call_args_list],
                             ["preview_pause", "preview"])
            listen.assert_not_called()
            log.assert_not_called()

    def test_preview_loops_before_r_and_through_waiting_for_motion(self):
        clock = DemoClock()
        self.assertEqual(clock.frame(10., 0, "waiting"), 0)
        self.assertEqual(clock.frame(11., 0, "ready"), 25)
        self.assertEqual(clock.frame(12., 0, "armed"), 50)
        self.assertEqual(clock.frame(20., 0, "armed_missing"), 0)
        self.assertEqual(clock.frame(23., 20, "record"), 5)
        self.assertEqual(clock.frame(29., 20, "missing"), 5)
        self.assertEqual(clock.frame(30., 120, "pause"), 0)
        self.assertEqual(clock.frame(32., 120, "armed"), 50)
        self.assertEqual(clock.frame(34., 140, "record"), 35)
        for start, length in ((2000, 10), (12000, 7), (16400, 8), (18000, 10)):
            first = cue(start)["frame"]
            self.assertEqual(clock.frame(100., start, "complete"), first)
            self.assertEqual(clock.frame(100.+length-1, start, "complete"), first+(length-1)*25)
            self.assertEqual(clock.frame(100.+length, start, "armed"), first)
            self.assertEqual(clock.frame(101.+length, start, "record"), first)

    def test_trigger_ignores_noise_commands_and_gaps(self):
        gate = MotionStart()
        for i in range(100):
            row = np.zeros((5, 7))
            row[0, 0] = np.deg2rad(2 if i in (0, 22) else (i%3)*.01)
            row[2] = i
            self.assertIsNone(gate.feed((i*PERIOD, row)))
        for i in range(101, 112):
            self.assertIsNone(gate.feed((i*PERIOD, np.ones((5, 7)))))
        self.assertIsNone(gate.feed(None))
        for i in range(112, 125):
            self.assertIsNone(gate.feed((i*PERIOD, np.zeros((5, 7)))))

    def test_quit_or_cancel_during_rehearsal_does_not_open_a_file(self):
        args = SimpleNamespace(action="record", text=False, seconds=None)
        rows = samples(Decoder("mit"))
        still = [(t, rows[0][1]) for t, _ in rows]
        with patch.object(cli, "keyboard", return_value=nullcontext(None)), \
                patch.object(cli.sys.stdin, "isatty", return_value=True), \
                patch.object(cli, "listen", return_value=still+rows+still), \
                patch.object(cli, "Guide") as gui, patch.object(cli, "Recording") as log:
            window = gui.return_value.__enter__.return_value
            keys = {0:b"r", 60:b"r", 200:b"r", 250:b"q"}
            window.key.side_effect = [keys.get(i) for i in range(251)]
            cli.observe(args, Path("."), profile("mit", "fixture"))
            log.assert_not_called()

    def guided_recording(self, rows, keys):
        args = SimpleNamespace(action="record", text=False, seconds=None)
        meta = profile("mit", "fixture")
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(cli, "keyboard", return_value=nullcontext(None)), \
                patch.object(cli.sys.stdin, "isatty", return_value=True), \
                patch.object(cli, "listen", return_value=rows), patch.object(cli, "Guide") as gui:
            window = gui.return_value.__enter__.return_value
            window.key.side_effect = [keys.get(i) for i in range(len(rows))]
            cli.observe(args, Path(tmp), meta)
            reports = [c.args[1:4] for c in window.show.call_args_list]
            path, = Path(tmp).glob("data/*.h5")
            inspect_file(path, meta)
            with h5py.File(path) as f:
                episodes = [ep["joint_pos/timestamps"][:] for ep in f.values()]
            return reports, episodes

    def test_guide_follows_recording(self):
        rows = samples(Decoder("mit"), stop=200)
        rows[55:58] = [None]*3
        keys = {0:b"r", 60:b"r", 80:b"r", 150:b"q"}
        reports, episodes = self.guided_recording(rows, keys)
        self.assertEqual(reports[55:58], [(55, "mit", "missing")]*3)
        self.assertEqual(reports[60:80], [(55, "mit", "pause")]*20)
        self.assertEqual(reports[-1], (125, "mit", "record"))
        self.assertEqual(list(map(len, episodes)), [55, 70])

    def test_guide_does_not_wait_for_first_history_window(self):
        rows = samples(Decoder("mit"), stop=250)
        reports, episodes = self.guided_recording(
            rows, {0:b"r", 20:b"r", 40:b"r", 110:b"r", 130:b"r", 190:b"q"})
        self.assertEqual(reports[0], (0, "mit", "armed"))
        self.assertEqual(reports[19], (20, "mit", "record"))
        self.assertEqual(reports[20], (0, "mit", "pause"))
        self.assertEqual([r[0] for r in reports[59:110]], list(range(20, 71)))
        self.assertEqual([r[0] for r in reports[149:190]], list(range(90, 131)))
        self.assertEqual(list(map(len, episodes)), [70, 60])

    def test_long_wait_does_not_advance_timer_or_shorten_either_take(self):
        rows = samples(Decoder("mit"), stop=5210)
        for i in (0, 2600):
            for j in range(i, i+500):
                rows[j] = (rows[j][0], rows[i+500][1])
        reports, episodes = self.guided_recording(rows, {5:b"r", 2600:b"r", 5200:b"q"})
        self.assertEqual(reports[4], (0, "mit", "ready"))
        self.assertEqual(reports[5:500], [(0, "mit", "armed")]*495)
        self.assertEqual(reports[2599], (2000, "mit", "complete"))
        self.assertEqual(reports[2600:3100], [(2000, "mit", "armed")]*500)
        self.assertEqual(reports[-1], (4000, "mit", "complete"))
        self.assertEqual(list(map(len, episodes)), [2000, 2000])
        for stamps, first in zip(episodes, (500, 3100)):
            self.assertGreaterEqual(stamps[0], rows[first-20][0])
            self.assertLessEqual(stamps[0], rows[first][0])

    def test_guide_sends_state_changes_immediately(self):
        from next_nero.guide import Guide
        import json
        with Guide(False) as guide:
            guide.sock, listener = socket.socketpair(type=socket.SOCK_SEQPACKET)
            with listener:
                listener.settimeout(.1)
                for i, state in enumerate(("ready", "armed", "record", "pause", "armed", "record", "complete")):
                    guide.show(i*.005, i, "mit", state, 100.)
                    self.assertEqual(json.loads(listener.recv(256))[2], state)

    def test_wait_after_each_action_including_loop(self):
        sizes = [2000]*6 + [1400,1400,1600,1600,2000]
        starts = np.cumsum([0]+[n+200 for n in sizes[:-1]]).tolist()
        quit_at = sum(sizes)+200*len(sizes)
        rows = samples(Decoder("mit"), stop=quit_at+5)
        keys = {i:b"r" for i in starts}
        keys[quit_at] = b"q"
        reports, episodes = self.guided_recording(rows, keys)
        self.assertEqual(list(map(len, episodes)), sizes)
        for i, (start, stamps, end) in enumerate(zip(starts, episodes, np.cumsum(sizes))):
            stop = start+len(stamps)
            self.assertEqual((stamps[0], stamps[-1]), (rows[start][0], rows[stop-1][0]))
            self.assertEqual(reports[start], (end-len(stamps), "mit", "armed"))
            self.assertEqual(reports[start+19], (end-len(stamps)+20, "mit", "record"))
            self.assertEqual(reports[start+len(stamps)//2-1], (end-len(stamps)//2, "mit", "record"))
            self.assertEqual(reports[stop-1:stop+200], [(end, "mit", "complete")]*201)
            done = cue(end, complete=True)
            self.assertEqual((done["index"], done["remaining"], done["fraction"]), (i%len(MOVES), 0, 1))
            self.assertEqual(done["frame"], cue(end-1)["frame"])
            self.assertEqual(done["following"], cue(end)["name"])

    def test_resume_close_to_boundary(self):
        rows = samples(Decoder("mit"), stop=4250)
        rows[1990:2000] = [None]*10
        reports, episodes = self.guided_recording(rows, {0:b"r", 2100:b"r", 4200:b"q"})
        self.assertEqual(list(map(len, episodes)), [1990, 50, 2000])
        self.assertEqual(reports[2048], (1999, "mit", "record"))
        self.assertEqual(reports[2049:2100], [(2000, "mit", "complete")]*51)
        self.assertEqual(reports[-1], (4000, "mit", "complete"))

    def test_listen_standard_data_filters(self):
        from next_nero.stream import WATCH, listen
        with patch("next_nero.stream.socket.socket") as factory:
            bus = factory.return_value.__enter__.return_value
            bus.recvmsg.side_effect = socket.timeout
            stream = listen("fixture", Decoder("mit"))
            self.assertIsNone(next(stream))
            stream.close()
            data, = [args[2] for args, _ in bus.setsockopt.call_args_list
                     if args[:2] == (socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER)]
            masks = dict(struct.iter_unpack("=II", data))
            self.assertEqual(set(masks), WATCH)
            for mask in masks.values():
                self.assertFalse(mask & socket.CAN_ERR_FLAG)
                self.assertEqual(mask, 0xC00007FF)

    def test_read_mit_commands(self):
        rows = samples(Decoder())
        self.assertEqual(len(rows), 97)
        t, a = rows[0]
        self.assertEqual(t, 4*PERIOD)
        self.assertEqual(a.shape, (5, 7))
        np.testing.assert_allclose(a[0], np.arange(1,8)*1002*RAD, atol=1e-7)
        np.testing.assert_allclose(a[1], np.arange(1,8)*100*RAD, atol=1e-7)
        np.testing.assert_allclose(a[4], [(-1)**j*(.182+j*.1) for j in range(7)], atol=1e-6)
        np.testing.assert_allclose(a[3], a[4]*GAIN, atol=1e-6)
        target = (33002+np.arange(7)*30)*25/65535-12.5
        np.testing.assert_allclose(a[2], target, atol=1e-6)

    def test_missing_or_wrong_mode(self):
        for missing in [JOINT_IDS[-1], MOTOR_IDS[4], MIT_TARGETS[2]]:
            self.assertFalse(samples(Decoder("mit"), omit=[missing]))
        d = Decoder()
        samples(d, stop=30)
        self.assertLessEqual(len(samples(d, 30, 80, omit=[MOTOR_IDS[3]])), 2)
        self.assertTrue(samples(d, 80, 110))

    def test_foreign_command_discards_previous_and_partial_targets(self):
        for ident, raw in [(0x151, bytes((1, 1, 100, 0xad, 0, 0, 0, 0))), (0x155, bytes(8))]:
            d = Decoder()
            self.assertTrue(samples(d, stop=30))
            stamp = 30*PERIOD + 1_000_000
            d.feed(stamp, MIT_TARGETS[0], bytes(8))
            d.feed(stamp, ident, raw)
            for target in MIT_TARGETS[1:]:
                d.feed(stamp, target, bytes(8))
            self.assertFalse(samples(d, 30, 35, omit=MIT_TARGETS))
            self.assertTrue(samples(d, 35, 45))

    def test_record_train_reload_and_stream(self):
        from factr2_next.inference.offline_eval import predict_sequence
        from next_nero.stream import FIELDS
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = profile("mit", "fixture")
            log = Recording(root/"demo.h5", meta)
            rows = samples(Decoder("mit"), stop=360)
            for row in rows[:15]:
                log.add(*row)
            self.assertEqual(accepted(log), 0)
            log.pause()
            for row in rows[15:192]+rows[210:]:
                log.add(*row)
            self.assertEqual(accepted(log), 324)
            log.close()
            self.assertEqual(log.dropped, 15)
            self.assertEqual(inspect_file(log.path, meta), (324,226))
            with h5py.File(log.path, "r+") as f:
                f.attrs["mode"] = "js"
            with self.assertRaises(ValueError):
                inspect_file(log.path, meta)
            with h5py.File(log.path, "r+") as f:
                f.attrs["mode"] = "mit"
                self.assertEqual(len(f), 2)
                arrays = {k:f["ep_0000"][k]["data"][:] for k in FIELDS}
            run = train_model([log.path], root/"models", meta, 1, "cpu")
            with self.assertRaises(ValueError):
                Monitor(run, profile("mit", "other"))
            monitor = Monitor(run, meta)
            pred, measured = predict_sequence(monitor.loaded, arrays)
            res = [monitor.update(*row) for row in rows[15:192]]
            self.assertTrue(all(x is None for x in res[:49]))
            np.testing.assert_allclose(np.stack(res[49:]), measured-pred, atol=1e-6)
            self.assertIsNone(monitor.update(*rows[210]))
            with h5py.File(log.path, 'r+') as f:
                f["ep_0000/joint_pos/timestamps"][4] += 1
            with self.assertRaises(ValueError):
                inspect_file(log.path, meta)


if __name__ == "__main__":
    unittest.main()
