"""单板单进程日志；任何未完成的写入都要求人工核查。"""
import fcntl
import hashlib
import json
import os
import threading
from pathlib import Path


class Journal:
    def __init__(self, directory, device, server):
        self.lock = threading.RLock()
        self.failed = False
        self.online = False
        self.directory = Path(directory)
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.guard = (self.directory / 'owner').open('a+b')
        fcntl.flock(self.guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.path = self.directory / 'state.json'
        self.tmp = self.directory / 'state.new'
        if self.tmp.exists():
            raise RuntimeError('状态写入中断，保持停机，核查 state.new')
        self.data = dict(version=1, device=device, server=server, mid=None, valid=False,
                         stop=None, executed=None, action=None, ack=False, alarms={})
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            if self.guard.tell():
                raise RuntimeError('已初始化设备丢失状态文件')
            return
        digest, payload = raw.split(b'\n', 1)
        if hashlib.sha256(payload).hexdigest().encode() != digest:
            raise RuntimeError('状态校验失败，保持停机')
        state = json.loads(payload)
        if (state.keys() != self.data.keys() or state['version'] != 1 or
                state['device'] != device or state['server'] != server or
                type(state['valid']) is not bool or not isinstance(state['alarms'], dict)):
            raise RuntimeError('状态格式、设备或服务地址不符')
        key = state['executed']
        if key is not None and (len(key) != 5 or key[:2] != [device, int(state['mid'])]
                                or key[2] <= 0 or not all(key[3:])):
            raise RuntimeError('输出记录无效')
        if state['stop'] is not None and (not key or state['stop'] != key or state['action'] != '停机'):
            raise RuntimeError('停机记录不一致')
        self.data = state

    def update(self, **changes):
        with self.lock:
            if self.failed:
                raise RuntimeError('状态不可写，禁止继续')
            state = dict(self.data, **changes)
            if state == self.data:
                return
            try:
                payload = json.dumps(state, ensure_ascii=False).encode()
                if not self.guard.tell():
                    self.guard.write(b'1')
                    self.guard.flush()
                    os.fsync(self.guard.fileno())
                with self.tmp.open('xb') as stream:
                    stream.write(hashlib.sha256(payload).hexdigest().encode() + b'\n' + payload)
                    stream.flush()
                    os.fsync(stream.fileno())
                self.tmp.replace(self.path)
                fd = os.open(self.directory, os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            except BaseException:
                self.failed = True
                raise
            self.data = state

    def remember(self, result):
        with self.lock:
            eid = result['event_id']
            files = [str(Path(path).resolve()) for path in result['files']]
            record = dict(files=files, captured_at=result['captured_at'], alarm_id=None)
            if 'detect_roi' in result:
                record.update(detect_roi=result['detect_roi'], defect_boxes=result['defect_boxes'])
            self.update(alarms={**self.data['alarms'], eid: record})

    def receipt(self, eid, alarm):
        with self.lock:
            records = self.data['alarms'].copy()
            if eid not in records:
                return
            if not isinstance(alarm, str) or not alarm.strip() or records[eid]['alarm_id'] not in (None, alarm):
                self.reject('同一事件的报警编号不一致')
            records[eid] = dict(records[eid], alarm_id=alarm)
            self.update(alarms=records)

    def finish(self, key, action):
        with self.lock:
            records = self.data['alarms'].copy()
            records.pop(key[4], None)
            self.update(alarms=records, executed=list(key), action=action, ack=True,
                        stop=list(key) if action == '停机' else None)

    def restore_stop(self, data, seq):
        ids = [data.get('alarm_id'), data.get('event_id')]
        key = [self.data['device'], int(self.data['mid']), seq, *ids]
        last = self.data['executed']
        if (data.get('command') != 'stop' or data.get('status') != 'stopped' or not seq
                or not all(isinstance(i, str) and i.strip() for i in ids)
                or (last and (seq < last[2] or (seq == last[2] and key != last)))
                or self.data['stop'] not in (None, key)):
            self.reject('服务端停机记录冲突')
        alarms = self.data['alarms'].copy()
        alarms.pop(ids[1], None)
        self.update(stop=key, executed=key, action='停机', alarms=alarms,
                    ack=data.get('output_executed') is not True)

    def reject(self, reason):
        self.online = False
        self.update(valid=False)
        raise RuntimeError(reason)

    def bind(self, mid):
        if self.data['mid'] not in (None, mid):
            self.reject('机台与持久记录不符')
        self.update(mid=mid, valid=True)
        self.online = True
