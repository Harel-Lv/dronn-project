"""Flight state regressions, without hardware, GUI, or network access."""
import unittest
from unittest.mock import Mock

from app.drone.drone_controller import DroneController
from app.drone.rt_cpp_client import RtCommandRejected, RtCommandTimeout


class LandingTests(unittest.TestCase):
    def tello(self, height, airborne=False):
        drone = DroneController({"drone": {"enabled": True, "backend": "tello"}})
        drone._airborne = airborne
        drone._tello = Mock()
        drone._tello.get_current_state.return_value = {"h": height} if height is not None else {}
        drone._tello.send_command_with_return.return_value = "error"
        return drone

    def test_failed_landing_with_positive_height_preserves_airborne(self):
        for airborne in (False, True):
            with self.subTest(airborne=airborne):
                drone = self.tello(80, airborne)
                drone._tello.land.side_effect = RuntimeError("network timeout")
                with self.assertRaisesRegex(RuntimeError, "network timeout"):
                    drone.land()
                self.assertTrue(drone.is_airborne)

    def test_failed_landing_with_unknown_height_preserves_airborne(self):
        drone = self.tello(None)
        drone._tello.land.side_effect = RuntimeError("network timeout")
        with self.assertRaises(RuntimeError):
            drone.land()
        self.assertTrue(drone.is_airborne)

    def test_grounded_error_is_resolved_from_height(self):
        drone = self.tello(0, airborne=True)
        drone._tello.land.side_effect = RuntimeError("already grounded")
        drone.land()
        self.assertFalse(drone.is_airborne)

    def test_successful_landing_clears_airborne(self):
        drone = self.tello(80, airborne=True)
        drone.land()
        self.assertFalse(drone.is_airborne)

    def test_shutdown_checks_real_drone_despite_stale_grounded_flag(self):
        drone = self.tello(80)
        drone.safe_land_if_airborne()
        drone._tello.land.assert_called_once()

    def rt(self):
        drone = DroneController({"drone": {"enabled": True, "backend": "rt_cpp"}})
        drone._rt_client = Mock()
        return drone

    def test_rt_takeoff_result_must_arrive_before_airborne(self):
        drone = self.rt()
        drone._rt_client.takeoff.side_effect = lambda: self.assertFalse(drone.is_airborne)
        drone.takeoff()
        self.assertTrue(drone.is_airborne)

    def test_rt_takeoff_timeout_preserves_landing_and_blocks_second_takeoff(self):
        drone = self.rt()
        drone._rt_client.takeoff.side_effect = RtCommandTimeout("unknown")
        with self.assertRaises(RtCommandTimeout):
            drone.takeoff()
        self.assertTrue(drone.is_airborne)
        drone.takeoff()
        drone._rt_client.takeoff.assert_called_once()
        drone.land()
        self.assertFalse(drone.is_airborne)

    def test_rt_rejected_takeoff_does_not_claim_flight(self):
        drone = self.rt()
        drone._rt_client.takeoff.side_effect = RtCommandRejected("rejected")
        with self.assertRaises(RtCommandRejected):
            drone.takeoff()
        self.assertFalse(drone.is_airborne)

    def test_rt_landing_timeout_does_not_claim_grounded(self):
        drone = self.rt()
        drone._airborne = True
        drone._rt_client.land.side_effect = RtCommandTimeout("unknown")
        with self.assertRaises(RtCommandTimeout):
            drone.land()
        self.assertTrue(drone.is_airborne)

    def test_rt_land_reaches_service_even_when_local_flag_is_grounded(self):
        drone = self.rt()
        drone.land()
        drone._rt_client.land.assert_called_once()


if __name__ == "__main__":
    unittest.main()
