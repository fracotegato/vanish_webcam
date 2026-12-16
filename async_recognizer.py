"""Run the (slow) MediaPipe recognisers on a worker thread so the video loop never blocks on them.

The main loop calls ``recognizer.recognize_*`` every 80-100 ms and each call used to take 25-40 ms
(up to 100+ ms with hands in view) inside the 33 ms frame budget, so frames were dropped whenever an
analysis ran. ``AsyncRecognizer`` keeps the same method names and return values:

  * a call hands the newest image to the worker (if it is idle) and returns the most recent result;
  * a result is reused only while it is fresh (``max_age`` seconds), otherwise the neutral default is
    returned, so a stale "Victory" can never re-trigger an effect after a phase change;
  * exceptions raised by the model are re-raised in the caller's thread, as before;
  * attributes such as ``last_hand_count`` or ``preferred_crop`` pass through to the real recogniser.

Set VANISH_SYNC_ANALYSIS=1 to fall back to the original synchronous behaviour.
"""
from __future__ import annotations

import threading
import time

# method name -> neutral result when no fresh result exists
DEFAULTS = {
    "recognize_gesture": ("No_Hand", 0.0),
    "recognize_joined_hands": False,
    "recognize_pose": False,
}


class AsyncRecognizer:
    def __init__(self, inner, max_age: float = 0.35):
        self._inner = inner
        self._max_age = max_age
        self._cond = threading.Condition()
        self._job = None            # (method, args) waiting or running
        self._busy = False
        self._results: dict[str, tuple[object, float]] = {}
        self._error: BaseException | None = None
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True, name="vanish-analysis")
        self._thread.start()

    # ---- worker
    def _run(self) -> None:
        while True:
            with self._cond:
                while self._job is None and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                method, args = self._job
                self._job = None
                self._busy = True
            try:
                value = getattr(self._inner, method)(*args)
                with self._cond:
                    self._results[method] = (value, time.monotonic())
            except BaseException as error:  # re-raised in the caller's thread
                with self._cond:
                    self._error = error
            finally:
                with self._cond:
                    self._busy = False

    # ---- API used by the app
    def _call(self, method: str, *args):
        with self._cond:
            if self._error is not None:
                error, self._error = self._error, None
                raise error
            if self._job is None and not self._busy:
                self._job = (method, args)
                self._cond.notify()
            result = self._results.get(method)
            if result is not None and time.monotonic() - result[1] <= self._max_age:
                return result[0]
            return DEFAULTS[method]

    def recognize_gesture(self, image, timestamp_ms):
        return self._call("recognize_gesture", image, timestamp_ms)

    def recognize_joined_hands(self, image, timestamp_ms):
        return self._call("recognize_joined_hands", image, timestamp_ms)

    def recognize_pose(self, image, timestamp_ms, *rest):
        return self._call("recognize_pose", image, timestamp_ms, *rest)

    def __getattr__(self, name):  # last_hand_count, preferred_crop, ...
        return getattr(self._inner, name)

    def close(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._thread.join(timeout=3.0)
        self._inner.close()
