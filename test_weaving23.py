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
