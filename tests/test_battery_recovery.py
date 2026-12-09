"""Critical-battery landing retries, without wall-clock sleeps or hardware."""
import unittest
from unittest.mock import Mock, patch

from app.drone.drone_controller import DroneController


class BatteryRecoveryTests(unittest.TestCase):
    def drone(self):
        d = DroneController({"drone": {"enabled": True, "backend": "tello"}})
        d._airborne = True
        d._tello = Mock()
        d._tello.get_current_state.side_effect = lambda: {"h": 80, "bat": 9, "temph": 60}
        d._tello.get_battery.return_value = 9
        return d

    def test_failed_land_is_retried_after_cooldown_and_stops_after_success(self):
        d = self.drone()
        d._tello.land.side_effect = [RuntimeError("temporary timeout"), None]
        with patch("app.drone.drone_controller.time.monotonic", return_value=100) as clock:
            d.poll_flight_status()
            self.assertTrue(d.is_airborne)
            self.assertFalse(d._battery_autolanded)
            clock.return_value = 100.1
            d.poll_flight_status()
            self.assertEqual(d._tello.land.call_count, 1)
            clock.return_value = 102.1
            d.poll_flight_status()
            self.assertEqual(d._tello.land.call_count, 2)
            self.assertFalse(d.is_airborne)
            clock.return_value = 105
            d.poll_flight_status()
            self.assertEqual(d._tello.land.call_count, 2)

    def test_failed_zero_rc_does_not_prevent_critical_landing(self):
        d = self.drone()
        d._tello.send_rc_control.side_effect = RuntimeError("RC send failed")
        d.poll_flight_status()
        d._tello.land.assert_called_once()
        self.assertFalse(d.is_airborne)

    def test_retry_is_suspended_while_telemetry_is_lost(self):
        d = self.drone()
        state = {"h": 80, "bat": 9, "temph": 60}
        d._tello.get_current_state.side_effect = None
        d._tello.get_current_state.return_value = state
        d._tello.land.side_effect = RuntimeError("temporary timeout")
        with patch("app.drone.drone_controller.time.monotonic", return_value=100) as clock:
            d.poll_flight_status()
            clock.return_value = 103
            self.assertTrue(d.poll_flight_status().link_lost)
            self.assertEqual(d._tello.land.call_count, 1)
            d._tello.get_current_state.return_value = dict(state)
            clock.return_value = 104
            d.poll_flight_status()
            self.assertEqual(d._tello.land.call_count, 2)

    def test_next_takeoff_rearms_battery_landing_without_a_grounded_poll(self):
        d = self.drone()
        with patch("app.drone.drone_controller.time.monotonic", return_value=100):
            d.poll_flight_status()
            self.assertFalse(d.is_airborne)
            d.takeoff()
            d.poll_flight_status()
        self.assertEqual(d._tello.land.call_count, 2)
        self.assertFalse(d.is_airborne)


if __name__ == "__main__":
    unittest.main()
