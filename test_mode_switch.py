import os
import argparse
import unittest
from contextlib import ExitStack
from unittest.mock import Mock, patch

import numpy as np

from local_app import vanish_cam as app

os.environ["VANISH_SYNC_ANALYSIS"] = "1"


def arguments(**overrides):
    values = dict(
        camera=0, width=120, height=80, fps=30.0, fullscreen=False,
        no_mirror=True, virtual_camera=None, virtual_backend=None, virtual_device=None,
        gesture_debug=False, mode="normal",
    )
    values.update(overrides)
    return argparse.Namespace(**values)


class ModeKeyTests(unittest.TestCase):
    modes = app.ALL_MODES

    def test_digits_pick_a_mode_directly(self):
        self.assertEqual(app.next_mode_for_key(ord("3"), "normal", self.modes), "particles")
        self.assertEqual(app.next_mode_for_key(ord("5"), "normal", self.modes), "itachi")

    def test_same_mode_or_missing_slot_is_ignored(self):
        self.assertIsNone(app.next_mode_for_key(ord("1"), "normal", self.modes))
        self.assertIsNone(app.next_mode_for_key(ord("9"), "normal", self.modes))

    def test_n_and_b_cycle_and_wrap(self):
        self.assertEqual(app.next_mode_for_key(ord("n"), "normal", self.modes), "naruto")
        self.assertEqual(app.next_mode_for_key(ord("n"), "itachi", self.modes), "normal")
        self.assertEqual(app.next_mode_for_key(ord("b"), "normal", self.modes), "itachi")

    def test_single_mode_edition_and_other_keys_do_nothing(self):
        self.assertIsNone(app.next_mode_for_key(ord("n"), "naruto", ("naruto",)))
        for key in (0, 255, ord("v"), ord("r"), ord(" "), ord("f"), ord("q")):
            self.assertIsNone(app.next_mode_for_key(key, "normal", self.modes))


class SessionSwitchTests(unittest.TestCase):
    def run_two_modes(self, first_keys, second_keys):
        frame = np.full((80, 120, 3), 90, np.uint8)
        background = np.full((80, 120, 3), 30, np.uint8)
        capture = Mock()
        capture.read.return_value = (True, frame)
        camera = Mock(width=120, height=80)
        tasks = [(Mock(name="seg1"), Mock(name="rec1")), (Mock(name="seg2"), Mock(name="rec2"))]
        keys = iter(first_keys + second_keys)
        session = {"modes": app.ALL_MODES, "background": background}
        shown = []
        with ExitStack() as mocks:
            mocks.enter_context(patch.object(app, "download_models"))
            mocks.enter_context(patch.object(app, "recognize_gesture", return_value=("None", 0.0)))
            opener = mocks.enter_context(patch.object(app, "open_camera", return_value=capture))
            mocks.enter_context(patch.object(app, "create_tasks", side_effect=tasks))
            vcam = mocks.enter_context(patch.object(app, "open_virtual_camera", return_value=camera))
            window = mocks.enter_context(patch.object(app.cv2, "namedWindow"))
            mocks.enter_context(patch.object(app.cv2, "resizeWindow"))
            destroy = mocks.enter_context(patch.object(app.cv2, "destroyAllWindows"))
            mocks.enter_context(patch.object(app.cv2, "imshow", side_effect=lambda n, f: shown.append(f.copy())))
            mocks.enter_context(patch.object(app.cv2, "waitKey", side_effect=lambda _d: next(keys)))
            mocks.enter_context(patch("builtins.print"))
            with ExitStack() as resources:
                app.run_camera(arguments(), resources, "normal", None, session)
                between = dict(released=capture.release.call_count, closed=camera.close.call_count,
                               seg1=tasks[0][0].close.call_count, rec1=tasks[0][1].close.call_count,
                               destroyed=destroy.call_count, next_mode=session.get("next_mode"))
                session.pop("next_mode", None)
                app.run_camera(arguments(), resources, session.get("target", "particles"), None, session)
            return dict(between=between, capture=capture, camera=camera, tasks=tasks, opener=opener,
                        vcam=vcam, window=window, destroy=destroy, session=session, shown=shown)

    def test_switch_keeps_camera_output_and_background_and_closes_only_the_mode(self):
        r = self.run_two_modes([0, ord("3")], [0, ord("q")])
        self.assertEqual(r["between"], dict(released=0, closed=0, seg1=1, rec1=1, destroyed=0,
                                            next_mode="particles"))
        # one camera, one OBS output, one window for the whole run; all released at the end
        self.assertEqual(r["opener"].call_count, 1)
        self.assertEqual(r["vcam"].call_count, 1)
        self.assertEqual(r["window"].call_count, 1)
        self.assertEqual(r["capture"].release.call_count, 1)
        self.assertEqual(r["camera"].close.call_count, 1)
        self.assertEqual(r["destroy"].call_count, 1)
        for seg, rec in r["tasks"]:
            seg.close.assert_called_once()
            rec.close.assert_called_once()

    def test_new_mode_starts_ready_with_the_old_background_and_a_preview_only_label(self):
        r = self.run_two_modes([0, ord("3")], [0, ord("q")])
        self.assertEqual(len(r["shown"]), 4)
        label_frame = r["shown"][2]  # first frame after the switch: toast on the preview
        self.assertFalse(np.array_equal(label_frame, r["shown"][1]))
        sent = [c.args[0] for c in r["camera"].send.call_args_list]
        np.testing.assert_array_equal(sent[2], np.full((80, 120, 3), 90, np.uint8))  # OBS feed clean
        # the capture was reused: no recalibration was needed (phase ready, plain camera frame)
        np.testing.assert_array_equal(r["shown"][1], np.full((80, 120, 3), 90, np.uint8))

    def test_quitting_in_the_first_mode_releases_everything(self):
        frame = np.zeros((80, 120, 3), np.uint8)
        capture, camera = Mock(), Mock(width=120, height=80)
        capture.read.return_value = (True, frame)
        session = {"modes": app.ALL_MODES, "background": frame}
        with ExitStack() as mocks:
            mocks.enter_context(patch.object(app, "download_models"))
            mocks.enter_context(patch.object(app, "recognize_gesture", return_value=("None", 0.0)))
            mocks.enter_context(patch.object(app, "open_camera", return_value=capture))
            mocks.enter_context(patch.object(app, "create_tasks", return_value=(Mock(), Mock())))
            mocks.enter_context(patch.object(app, "open_virtual_camera", return_value=camera))
            for name in ("namedWindow", "resizeWindow", "destroyAllWindows", "imshow"):
                mocks.enter_context(patch.object(app.cv2, name))
            mocks.enter_context(patch.object(app.cv2, "waitKey", side_effect=[0, ord("q")]))
            mocks.enter_context(patch("builtins.print"))
            with ExitStack() as resources:
                app.run_camera(arguments(), resources, "normal", None, session)
        self.assertNotIn("next_mode", session)
        capture.release.assert_called_once()
        camera.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
