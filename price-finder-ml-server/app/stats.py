"""Numbers for the dashboard, of this process since it started: totals, and a line for every minute of the last
day and every hour of the last week."""
import threading
import time
from collections import deque

OUTCOMES = ('answered', 'listing_pages', 'no_candidates', 'bad_requests')
MINUTES_KEPT = 24 * 60
HOURS_KEPT = 7 * 24
SAMPLES_A_MINUTE = 400

_lock = threading.Lock()
started = time.time()
counts = dict.fromkeys(('requests', 'bytes_in', 'elements_in') + OUTCOMES, 0)
_took_ms = deque(maxlen=5000)
_minutes = {}   # minute -> {'requests', outcomes..., 'peak', 'took': [ms]}
_hours = {}     # hour -> {'requests', outcomes...}
_in_flight = 0


def _bucket(store, key, kept, with_samples):
    bucket = store.get(key)
    if bucket is None:
        bucket = dict.fromkeys(('requests',) + OUTCOMES, 0)
        if with_samples:
            bucket.update({'peak': 0, 'took': []})
        store[key] = bucket
        for old in [k for k in store if k <= key - kept]:
            del store[old]
    return bucket


def begin():
    """A request came in. Returns how many are being answered now, this one included."""
    global _in_flight
    with _lock:
        _in_flight += 1
        minute = _bucket(_minutes, int(time.time() // 60), MINUTES_KEPT, True)
        minute['peak'] = max(minute['peak'], _in_flight)
        return _in_flight


def record(outcome, took_ms=0.0, bytes_in=0, elements_in=0):
    """The request that began is answered"""
    global _in_flight
    now = time.time()
    with _lock:
        _in_flight = max(0, _in_flight - 1)
        counts['requests'] += 1
        counts[outcome] += 1
        counts['bytes_in'] += bytes_in
        counts['elements_in'] += elements_in
        minute = _bucket(_minutes, int(now // 60), MINUTES_KEPT, True)
        hour = _bucket(_hours, int(now // 3600), HOURS_KEPT, False)
        for bucket in (minute, hour):
            bucket['requests'] += 1
            bucket[outcome] += 1
        if outcome != 'bad_requests':
            _took_ms.append(took_ms)
            if len(minute['took']) < SAMPLES_A_MINUTE:
                minute['took'].append(took_ms)


def _at(ordered, share):
    return round(ordered[min(len(ordered) - 1, int(len(ordered) * share))], 3) if ordered else None


def snapshot(minutes=60, hours=24):
    now = time.time()
    this_minute, this_hour = int(now // 60), int(now // 3600)
    with _lock:
        out = dict(counts)
        took = sorted(_took_ms)
        in_flight = _in_flight
        by_minute = []
        for m in range(this_minute - minutes + 1, this_minute + 1):
            b = _minutes.get(m)
            samples = sorted(b['took']) if b else []
            by_minute.append({'t': m * 60, 'requests': b['requests'] if b else 0, 'peak_concurrent': b['peak'] if b else 0,
                              'ms_median': _at(samples, 0.5), 'ms_p95': _at(samples, 0.95)})
        by_hour = []
        for h in range(this_hour - hours + 1, this_hour + 1):
            b = _hours.get(h) or {}
            by_hour.append(dict({'t': h * 3600, 'requests': b.get('requests', 0)}, **{o: b.get(o, 0) for o in OUTCOMES}))

    last_full = by_minute[-2]['requests'] if len(by_minute) > 1 else 0
    out.update({'uptime_seconds': int(now - started), 'in_flight': in_flight, 'requests_last_minute': last_full,
                'requests_last_hour': sum(m['requests'] for m in by_minute[-60:]),
                'ms_median': _at(took, 0.5), 'ms_p95': _at(took, 0.95), 'ms_p99': _at(took, 0.99), 'ms_slowest': round(took[-1], 3) if took else None,
                'by_minute': by_minute, 'by_hour': by_hour})
    return out
