from types import SimpleNamespace
import unittest

from pick_place_sac.arm_io_feedback import AppliedTargetBus


class FakePacket:
    def __init__(self):
        self.calls = []
        self.result = 0
        self.error = 0
        self.registers = bytearray(27)
        self.registers[0] = 1
        self.registers[2:4] = (2100).to_bytes(2, "little")
        self.registers[16:18] = (2047).to_bytes(2, "little")
        self.registers[26] = 1

    def readTxRx(self, servo_id, address, length):
        self.calls.append((servo_id, address, length))
        return self.registers, self.result, self.error

    def getTxRxResult(self, result):
        return f"status {result}"

    def scs_tohost(self, word, sign_bit):
        return -(word & ~(1 << sign_bit)) if word & (1 << sign_bit) else word


class WristRegisterReadbackTests(unittest.TestCase):
    def setUp(self):
        self.packet = FakePacket()
        driver_bus = SimpleNamespace(
            config=SimpleNamespace(servo_id={"wrist_roll": 5}),
            _controller=SimpleNamespace(packet_handler=self.packet),
        )
        self.bus = AppliedTargetBus(driver_bus, ["wrist_roll"])

    def test_one_read_reports_wrist_goal_actual_torque_and_moving(self):
        self.assertEqual(self.bus.read_wrist_registers(), {
            "servo_id": 5, "torque_enable": 1, "goal_ticks": 2100,
            "present_ticks": 2047, "moving": 1, "servo_error": 0,
        })
        self.assertEqual(self.packet.calls, [(5, 40, 27)])

    def test_servo_error_bits_are_preserved_if_the_read_succeeds(self):
        self.packet.error = 4
        self.assertEqual(self.bus.read_wrist_registers()["servo_error"], 4)

    def test_communication_failure_does_not_return_sample(self):
        self.packet.result = -1
        with self.assertRaisesRegex(RuntimeError, "status -1"):
            self.bus.read_wrist_registers()

    def test_short_response_does_not_return_sample(self):
        self.packet.registers = bytearray(10)
        with self.assertRaisesRegex(RuntimeError, "10 of 27"):
            self.bus.read_wrist_registers()


if __name__ == "__main__":
    unittest.main()
