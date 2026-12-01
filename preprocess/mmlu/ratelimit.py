#!/usr/bin/env python
"""
Client-side sliding-window rate limiter, retry helper and call budget for the API cache scripts.
"""
import time, random, threading
from collections import deque


class RateLimiter:
    """Sliding 60s window over BOTH requests and tokens. Thread-safe.

    Account limits these scripts are tuned against:
      gpt-5.4 : 2,000,000 TPM, 5,000 RPM, 100,000,000 TPD -> RPM binds (TPM would allow 10,309 rpm)
      gpt-4o  :   800,000 TPM, 5,000 RPM, 100,000,000 TPD -> TPM binds (allows only 4,938 rpm)
    Callers pass 80% of the binding cap.
    """

    def __init__(self, rpm, tpm):
        self.rpm, self.tpm = rpm, tpm
        self._lock = threading.Lock()
        self._reqs = deque()            # timestamps
        self._toks = deque()            # (timestamp, tokens)

    def acquire(self, est_tokens):
        while True:
            with self._lock:
                now = time.time()
                while self._reqs and now - self._reqs[0] > 60:
                    self._reqs.popleft()
                while self._toks and now - self._toks[0][0] > 60:
                    self._toks.popleft()
                tok_in_window = sum(t for _, t in self._toks)
                if len(self._reqs) < self.rpm and tok_in_window + est_tokens <= self.tpm:
                    self._reqs.append(now)
                    self._toks.append((now, est_tokens))
                    return
            time.sleep(0.05 + random.random() * 0.05)      # jittered spin, releases the lock


def with_retry(fn, *, tries=6, base=1.5, what=""):
    """Exponential backoff + JITTER."""
    last = None
    for k in range(tries):
        try:
            return fn()
        except Exception as e:
            last = e
            s = str(e)
            retryable = any(x in s for x in
                            ("429", "500", "502", "503", "504", "rate", "timeout", "overload",
                             "Connection", "connection"))
            if k == tries - 1 or not retryable:
                raise
            sleep = base ** k + random.random() * base      # jitter
            time.sleep(sleep)
    raise last


class Budget:
    """Hard cost fuse: at most max_calls calls per run."""

    def __init__(self, max_calls):
        self.max_calls = max_calls
        self._n = 0
        self._lock = threading.Lock()

    def take(self):
        with self._lock:
            if self._n >= self.max_calls:
                raise RuntimeError(f"BUDGET FUSE TRIPPED: {self.max_calls} calls reached, aborting.")
            self._n += 1
            return self._n
