"""Exercise emergency keys with a flying Tello and a stale grounded flag."""
from contextlib import ExitStack
import importlib
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from app.drone.drone_controller import DroneController
from app.gestures.intent_stabilizer import GestureIntentStabilizer
from app.run_gesture_session import _gesture_emergency_land
from app import run_body_follow as follow


class EmergencyKeyTests(unittest.TestCase):
    def setUp(self):
        self.drone = DroneController({"drone": {"enabled": True, "backend": "tello"}})
        self.drone._airborne = False
        self.drone._tello = Mock()
        self.drone._tello.get_current_state.return_value = {"h": 80, "bat": 50, "temph": 60}
        self.drone._tello.get_battery.return_value = 50
        self.ctx = Mock(tracking_calib=None)
        self.ctx.ensure_drone.return_value = self.drone
        self.frame = np.zeros((360, 640, 3), dtype=np.uint8)

    def patch_gui(self, module, stack):
        for name in ("namedWindow", "imshow", "destroyWindow"):
            stack.enter_context(patch.object(module.cv2, name))
        stack.enter_context(patch.object(module.cv2, "getWindowProperty", return_value=1))
        stack.enter_context(patch.object(module.cv2, "waitKey", side_effect=[ord("l"), 27]))
        stack.enter_context(patch.object(module, "draw_flight_status"))

    def test_gesture_emergency_key_reaches_tello_with_stale_grounded_flag(self):
        stabilizer = GestureIntentStabilizer(initial_intent="FORWARD")
        _gesture_emergency_land(self.drone, stabilizer)
        self.drone._tello.land.assert_called_once()
        self.assertEqual(stabilizer.displayed_intent, "HOVER")

    def test_tracking_calibration_emergency_key_reaches_tello_with_stale_flag(self):
        with ExitStack() as stack:
            self.patch_gui(follow, stack)
            stack.enter_context(patch.object(follow, "_read_follow_frame", return_value=self.frame))
            stack.enter_context(patch.object(follow, "_metrics_on_frame", return_value=None))
            stack.enter_context(patch.object(follow, "_draw_follow_hud"))
            follow.run_body_follow_loop(
                {"tracking": {"calibration_seconds": 10}},
                webcam=Mock(), pose_detector=Mock(), session_ctx=self.ctx,
            )
        self.drone._tello.land.assert_called_once()

    def test_chase_emergency_key_reaches_tello_with_stale_grounded_flag(self):
        # Substitute only the desktop keyboard hook dependency; the actual chase
        # loop and DroneController execute with simulated camera/GUI input.
        with patch.dict(sys.modules, {"pynput": SimpleNamespace(keyboard=Mock())}):
            chase = importlib.import_module("app.run_chase_mode")
            with ExitStack() as stack:
                self.patch_gui(chase, stack)
                hold = stack.enter_context(patch.object(chase, "_SpaceHoldController"))
                hold.return_value.update.return_value = False
                stack.enter_context(patch.object(chase, "_read_frame", return_value=self.frame))
                stack.enter_context(patch.object(chase, "_detect_largest_face", return_value=None))
                stack.enter_context(patch.object(chase, "_draw_chase_hud"))
                chase.run_chase_loop({}, webcam=Mock(), insight=Mock(), session_ctx=self.ctx)
        self.drone._tello.land.assert_called_once()


if __name__ == "__main__":
    unittest.main()
