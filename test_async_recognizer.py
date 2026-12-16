import time
import unittest

from async_recognizer import AsyncRecognizer


class SlowInner:
    last_hand_count = 2

    def __init__(self, delay=0.05):
        self.delay, self.calls, self.closed = delay, [], False

    def recognize_gesture(self, image, ts):
        time.sleep(self.delay)
        self.calls.append(ts)
        return ("Victory", 0.9)

    def recognize_joined_hands(self, image, ts):
        time.sleep(self.delay)
        return True

    def recognize_pose(self, image, ts, mask=None):
        raise ValueError("model failed")

    def close(self):
        self.closed = True


class AsyncRecognizerTests(unittest.TestCase):
    def test_calls_never_block_and_results_arrive_one_cycle_later(self):
        inner = SlowInner(0.05)
        rec = AsyncRecognizer(inner)
        t = time.perf_counter()
        first = rec.recognize_gesture("img", 0)
        self.assertLess(time.perf_counter() - t, 0.02)          # returned immediately
        self.assertEqual(first, ("No_Hand", 0.0))               # nothing ready yet: neutral default
        time.sleep(0.12)
        t = time.perf_counter()
        second = rec.recognize_gesture("img", 100)
        self.assertLess(time.perf_counter() - t, 0.02)
        self.assertEqual(second, ("Victory", 0.9))
        rec.close()
        self.assertTrue(inner.closed)

    def test_busy_worker_drops_new_submissions_instead_of_queueing(self):
        inner = SlowInner(0.2)
        rec = AsyncRecognizer(inner)
        for ts in range(10):
            rec.recognize_gesture("img", ts)
            time.sleep(0.005)
        time.sleep(0.3)
        rec.close()
        self.assertLessEqual(len(inner.calls), 2)               # not 10: no backlog
        self.assertEqual(inner.calls, sorted(inner.calls))      # timestamps stay monotonic

    def test_stale_results_expire(self):
        rec = AsyncRecognizer(SlowInner(0.01), max_age=0.1)
        rec.recognize_joined_hands("img", 0)
        time.sleep(0.05)
        self.assertTrue(rec.recognize_joined_hands("img", 1))   # fresh
        time.sleep(0.35)                                        # worker idle too long -> result is stale
        rec._results["recognize_joined_hands"] = (True, time.monotonic() - 1)
        self.assertIs(rec.recognize_joined_hands("img", 2), False)
        rec.close()

    def test_model_errors_reach_the_caller(self):
        rec = AsyncRecognizer(SlowInner())
        rec.recognize_pose("img", 0)
        time.sleep(0.05)
        with self.assertRaises(ValueError):
            rec.recognize_pose("img", 1)
        rec.close()

    def test_attributes_pass_through(self):
        rec = AsyncRecognizer(SlowInner())
        self.assertEqual(rec.last_hand_count, 2)
        rec.close()

    def test_module_level_helper_accepts_the_wrapper(self):
        import vanish_cam
        rec = AsyncRecognizer(SlowInner())
        self.assertEqual(vanish_cam.recognize_gesture(rec, "img", 0), ("No_Hand", 0.0))
        rec.close()


if __name__ == "__main__":
    unittest.main()
