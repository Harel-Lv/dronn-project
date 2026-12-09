"""Face-name requests must not block the control loop during flight."""
from contextlib import ExitStack
import importlib
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np


class ManualFacePromptTests(unittest.TestCase):
    def run_prompt(self, *, airborne, height, link_lost=False, live=True):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        drone = Mock(is_live_tello=live, is_airborne=airborne)
        drone.read_fpv_frame.return_value = frame
        drone.poll_flight_status.return_value = SimpleNamespace(height_cm=height, link_lost=link_lost)
        ctx = Mock()
        ctx.ensure_drone.return_value = drone
        inp = SimpleNamespace(
            face_id_toggle_requested=True, face_save_requested=False, hand_mode_toggle_requested=False,
            takeoff_requested=False, emergency_land=False, quit_requested=False, follow_mode=False,
            paused=False, start=Mock(), stop=Mock(), clear_pending=Mock(),
            compute_manual_rc=Mock(return_value=(0, 0, 0, 0)),
        )
        insight = Mock()
        insight.embed.return_value = (np.ones(4), (0, 0, 20, 20))
        gallery = Mock()
        gallery.best_match.return_value = (None, 0.1)
        waits = 0

        def next_key(_):
            nonlocal waits
            waits += 1
            if waits == 1:
                inp.face_save_requested = True
                inp.emergency_land = airborne
            else:
                inp.quit_requested = True
            return 255

        # Camera-model and desktop-hook imports are substituted; the production
        # manual loop executes unchanged against simulated input and video.
        deps = {"pynput": SimpleNamespace(keyboard=Mock()),
                "app.detection.hand_detector": SimpleNamespace(HandDetector=Mock())}
        with patch.dict(sys.modules, deps):
            manual = importlib.import_module("app.run_pc_control")
            with ExitStack() as stack:
                for name in ("namedWindow", "imshow", "destroyWindow"):
                    stack.enter_context(patch.object(manual.cv2, name))
                stack.enter_context(patch.object(manual.cv2, "getWindowProperty", return_value=1))
                stack.enter_context(patch.object(manual.cv2, "waitKey", side_effect=next_key))
                stack.enter_context(patch.object(manual, "PcInputController", return_value=inp))
                stack.enter_context(patch.object(manual, "draw_manual_mode_hud"))
                stack.enter_context(patch.object(manual, "draw_flight_status"))
                prompt = stack.enter_context(patch("builtins.input", return_value="Owner"))
                save = stack.enter_context(patch.object(manual, "save_embedding_to_gallery_file", return_value=None))
                manual.run_pc_control_loop({}, insightface_backend=insight, face_gallery=gallery, session_ctx=ctx)
        return drone, inp, prompt.call_count, save.call_count

    def test_airborne_name_request_is_ignored_and_emergency_land_still_runs(self):
        drone, inp, prompts, saves = self.run_prompt(airborne=True, height=80)
        self.assertEqual((prompts, saves), (0, 0))
        drone.land.assert_called_once()
        self.assertGreaterEqual(drone.poll_flight_status.call_count, 2)
        self.assertFalse(inp.paused)

    def test_positive_height_blocks_prompt_despite_stale_grounded_flag(self):
        self.assertEqual(self.run_prompt(airborne=False, height=80)[2:], (0, 0))

    def test_unknown_height_and_lost_telemetry_block_prompt(self):
        for height, lost in ((None, False), (0, True)):
            with self.subTest(height=height, lost=lost):
                self.assertEqual(self.run_prompt(airborne=False, height=height, link_lost=lost)[2:], (0, 0))

    def test_confirmed_ground_still_allows_name_and_save(self):
        self.assertEqual(self.run_prompt(airborne=False, height=0)[2:], (1, 1))


if __name__ == "__main__":
    unittest.main()
