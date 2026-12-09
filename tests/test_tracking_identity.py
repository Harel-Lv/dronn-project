"""Identity loss must stop automatic body-follow RC, including cached calibration."""
from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from app import run_body_follow as follow


class TrackingIdentityTests(unittest.TestCase):
    def run_frames(self, *, identity_results, required=True, profile=True, backend="insightface"):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        drone = Mock(is_live_tello=False, is_airborne=True)
        drone.poll_flight_status.return_value = SimpleNamespace(height_cm=100)
        ctx = Mock(tracking_calib=(0.1, 0.08, 0.13))
        ctx.ensure_drone.return_value = drone
        store = Mock()
        store.exists.return_value = profile
        store.verify.side_effect = [ok if isinstance(ok, Exception) else (ok, 0.9 if ok else 0.1, "Owner") for ok in identity_results]
        verifier = Mock()
        verifier.process.side_effect = [ok if isinstance(ok, Exception) else SimpleNamespace(ok=ok) for ok in identity_results]
        face = Mock() if backend == "landmarks" else None
        if face is not None:
            face.first_face_landmarks.return_value = [object()]
        insight = Mock() if backend == "insightface" else None
        with ExitStack() as stack:
            for name in ("namedWindow", "imshow", "destroyWindow"):
                stack.enter_context(patch.object(follow.cv2, name))
            stack.enter_context(patch.object(follow.cv2, "getWindowProperty", return_value=1))
            stack.enter_context(patch.object(follow.cv2, "waitKey", side_effect=[255] * (len(identity_results)-1) + [27]))
            stack.enter_context(patch.object(follow, "FaceProfileStore", return_value=store))
            stack.enter_context(patch.object(follow, "resolve_identity_detectors", return_value=(backend, 0.4, face, insight)))
            stack.enter_context(patch.object(follow, "CachedInsightFaceVerifier", return_value=verifier))
            stack.enter_context(patch.object(follow, "face_landmarks_to_embedding", return_value=np.ones(4)))
            stack.enter_context(patch.object(follow, "_read_follow_frame", return_value=frame))
            stack.enter_context(patch.object(follow, "_metrics_on_frame", return_value=SimpleNamespace()))
            stack.enter_context(patch.object(follow, "_center_errors", return_value=(0.2, 0.1)))
            stack.enter_context(patch.object(follow, "_compute_follow_rc", return_value=(20, 30, 0, 10)))
            stack.enter_context(patch.object(follow, "_draw_follow_hud"))
            stack.enter_context(patch.object(follow, "draw_flight_status"))
            follow.run_body_follow_loop(
                {"tracking": {"require_identity_profile": required}, "identity": {"profile_path": "profile.npz"}},
                webcam=Mock(), pose_detector=Mock(), session_ctx=ctx,
            )
        return [c.args for c in drone.send_rc.call_args_list[:len(identity_results)]]

    def test_identity_loss_stops_immediately_and_matching_face_resumes(self):
        commands = self.run_frames(identity_results=[True, False, True])
        self.assertTrue(any(commands[0]))
        self.assertEqual(commands[1], (0, 0, 0, 0))
        self.assertTrue(any(commands[2]))

    def test_missing_profile_blocks_required_tracking(self):
        self.assertEqual(self.run_frames(identity_results=[False], profile=False), [(0, 0, 0, 0)])

    def test_landmark_backend_also_enforces_identity(self):
        self.assertEqual(self.run_frames(identity_results=[False], backend="landmarks"), [(0, 0, 0, 0)])

    def test_optional_identity_keeps_body_only_tracking(self):
        self.assertTrue(any(self.run_frames(identity_results=[False], required=False)[0]))

    def test_verifier_error_stops_motion_and_a_later_match_resumes(self):
        commands = self.run_frames(identity_results=[True, RuntimeError("model offline"), True])
        self.assertTrue(any(commands[0]))
        self.assertEqual(commands[1], (0, 0, 0, 0))
        self.assertTrue(any(commands[2]))

    def test_unavailable_identity_backend_blocks_motion(self):
        self.assertEqual(self.run_frames(identity_results=[False], backend="unavailable"), [(0, 0, 0, 0)])


if __name__ == "__main__":
    unittest.main()
