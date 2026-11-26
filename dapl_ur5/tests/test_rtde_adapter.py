import numpy as np

from dapl_ur5.contracts import JointResidualAction
from dapl_ur5.rtde_adapter import SafeRTDEAdapter


class FakeReceiver:
    def getActualQ(self):
        return [1, 2, 3, 4, 5, 6]

    def getActualQd(self):
        return [0] * 6

    def getActualTCPPose(self):
        return [0] * 6


class FakeController:
    def __init__(self):
        self.commands = []

    def moveJ(self, q, speed, acceleration):
        self.commands.append((q, speed, acceleration))
        return True


def test_dry_run_never_commands_controller():
    controller = FakeController()
    adapter = SafeRTDEAdapter(FakeReceiver(), controller, armed=False)
    target = adapter.command_residual(
        JointResidualAction(np.full(6, 0.1)), speed=0.1, acceleration=0.1, confirm_motion=True
    )
    np.testing.assert_allclose(target, np.arange(1, 7) + 0.1)
    assert controller.commands == []


def test_armed_still_requires_per_command_confirmation():
    controller = FakeController()
    adapter = SafeRTDEAdapter(FakeReceiver(), controller, armed=True)
    adapter.command_residual(JointResidualAction(np.zeros(6)), speed=0.1, acceleration=0.1)
    assert controller.commands == []

