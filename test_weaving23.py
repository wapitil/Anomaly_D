import queue
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

with patch.dict(sys.modules, {name: Mock() for name in ('device', 'run_worker', 'requests')}):
    import run_dispatch as dispatch


class Alarm(unittest.TestCase):
    def enterContext(self, context):
        self.addCleanup(context.stop)
        return context.start()

    def setUp(self):
        self.worker = w = Mock(control=threading.Lock(), notes=queue.Queue(), task_name='inspect')
        w.pending = {'event_id': 'e', 'alarm_id': 'a'}
        config = {'server': {'machine_id': 1}, 'paths': {'data_dir': '.'}, 'gpio': {'alarm_pin': 4}}
        class Config(dict):
            resolve = staticmethod(Path)
        with patch.object(threading.Thread, 'start'):
            self.d = dispatch.Dispatcher(w, queue.Queue(), Config(config), None)
        self.d.phase = 'alert'
        self.gpio = self.enterContext(patch.object(dispatch, 'gpio'))
        self.enterContext(patch.object(dispatch.uplink, '_device_id', return_value='d'))
        self.clock = self.enterContext(patch.object(dispatch.time, 'monotonic', return_value=10))

    def send(self, action='误报', seq=1, alarm='a', eid='e', requested=9):
        self.d._handle_event((action, requested, ('d', 1, seq, alarm, eid)))

    def test_early(self):
        self.worker.pending.pop('alarm_id')
        self.send()
        self.assertTrue(self.d.status_queue.empty())
        self.worker.pending['alarm_id'] = 'a'
        self.d._drain_events()
        self.worker.resume_trip.assert_called_once()

    def test_wrong(self):
        self.send(alarm='b')
        self.send('停机', eid='f')
        self.send('复机', eid='f')
        self.assertTrue(self.d.status_queue.empty())
        self.assertFalse(self.gpio.mock_calls)

    def test_retry(self):
        self.gpio.alarm_off.side_effect = [OSError(), None]
        with self.assertLogs(dispatch.logger, 'ERROR'):
            self.send()
        self.assertTrue(self.d.status_queue.empty())
        self.send()
        self.send()
        self.assertEqual(self.gpio.alarm_off.call_count, 2)
        self.worker.resume_trip.assert_called_once()
        self.assertEqual(self.d.status_queue.qsize(), 2)

    def test_stop(self):
        self.d.events.put(('误报', 9, ('d', 1, 1, 'a', 'e')))
        self.d.events.put(('停机', 9, ('d', 1, 2, 'a', 'e')))
        self.d._drain_events()
        self.send('复机', 3)
        self.send('复机', 4, alarm='b')
        self.assertEqual(self.d.phase, 'stop')
        self.gpio.alarm_off.assert_not_called()

    def test_no_upload(self):
        self.worker.pending['uploaded'] = False
        self.send('超时')
        self.assertEqual(self.d.phase, 'alert')
        self.worker.end_trip.assert_not_called()
        self.gpio.alarm_off.assert_not_called()

    def test_stop_timeout(self):
        self.worker.pending['uploaded'] = True
        self.send('停机')
        self.send('超时', 2)
        self.assertEqual(self.d.phase, 'stop')
        self.gpio.alarm_off.assert_not_called()

    def test_timeout_next(self):
        self.worker.pending['uploaded'] = True
        self.send('超时')
        self.send('超时')
        self.worker.end_trip.assert_called_once_with(self.d.timeout_dir, 10)
        self.worker.resume_trip.assert_not_called()
        self.worker.pending = {'alarm_id': 'b', 'event_id': 'f', 'uploaded': True}
        self.d.phase = 'alert'
        self.send('超时')
        self.assertEqual(self.d.phase, 'alert')
        self.send('误报', 2, 'b', 'f')
        self.worker.resume_trip.assert_called_once()

    def test_departure(self):
        with patch.dict(sys.modules, {name: Mock() for name in ('config', 'task_detection.archive',
                'task_detection.base', 'task_detection.collect', 'task_detection.inspect')}):
            from run_worker import InferWorker
        w = InferWorker.__new__(InferWorker)
        w.task_kind = 'inspect'
        w.task = Mock(trip_active=True, paused=True)
        w.task.on_event.return_value = False
        w.pending = None
        w.active_generation = w.generation = 1
        w.duration = 3
        w._end_trip(None, 6)
        self.assertFalse(w.task.trip_active or w.task.paused)
        for t in (6, 7, 11):
            w._forward_event(('出发', t))
        w.task.on_event.assert_not_called()
        w._forward_event(('出发', 9))
        w.task.on_event.assert_called_once_with('出发')

    def test_disconnect(self):
        u = dispatch.uplink
        config = {'server': {'base_url': 'mock', 'timeout': 1}}
        with patch.object(u, '_headers', return_value={}), patch.object(u, 'requests') as http:
            http.RequestException = OSError
            http.post.side_effect = OSError('断网')
            self.send()
            with self.assertLogs(u.logger, 'WARNING'):
                self.assertFalse(u.post_output(config, self.d.status_queue.get_nowait()))
            self.send()
            http.post.side_effect = None
            http.post.return_value.status_code = 200
            http.post.return_value.json.return_value = {'code': 0, 'output_executed': True}
            self.assertTrue(u.post_output(config, self.d.status_queue.get_nowait()))
            self.gpio.alarm_off.assert_called_once()
