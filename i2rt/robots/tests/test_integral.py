"""The integral torque of MotorChainRobot's position loops, on a motor chain that stands still."""

from typing import List, Optional

import numpy as np
import pytest

import i2rt.robots.motor_chain_robot as mcr
from i2rt.motor_drivers.utils import MotorInfo
from i2rt.robots.motor_chain_robot import MotorChainRobot

N = 3
KP, KD = 80.0, 5.0
KI = np.array([400.0, 400.0, 0.0])
LIMIT = np.array([2.0, 2.0, 2.0])
DEADBAND = np.array([0.004, 0.004, 0.004])
DT = 0.004


class StandingChain:
    """Motors that stay where they are whatever they are sent, and keep what they were sent."""

    running = True
    enable_auto_recovery = False

    def __init__(self) -> None:
        self.pos = np.zeros(N)
        self.torques: List[np.ndarray] = []

    def __len__(self) -> int:
        return N

    def _states(self) -> List[MotorInfo]:
        return [MotorInfo(id=i + 1, error_code=0, pos=float(p), timestamp=0.0) for i, p in enumerate(self.pos)]

    def read_states(self) -> List[MotorInfo]:
        return self._states()

    def set_commands(
        self,
        torques: np.ndarray,
        pos: Optional[np.ndarray] = None,
        vel: Optional[np.ndarray] = None,
        kp: Optional[np.ndarray] = None,
        kd: Optional[np.ndarray] = None,
    ) -> List[MotorInfo]:
        self.torques.append(np.array(torques, dtype=float))
        return self._states()

    def close(self) -> None:
        pass


class Clock:
    """The control loop's clock, stepped by the test."""

    def __init__(self) -> None:
        self.now = 100.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    c = Clock()
    monkeypatch.setattr(mcr.time, "monotonic", c.monotonic)
    return c


def make(clock: Clock, **kw: object) -> tuple[MotorChainRobot, StandingChain]:
    """A robot on a StandingChain with its control thread stopped: the test runs each cycle."""
    chain = StandingChain()
    robot = MotorChainRobot(
        chain, use_gravity_comp=False, kp=KP, kd=KD, joint_limits=np.array([[-3.0, 3.0]] * N), **kw
    )
    robot._stop_event.set()
    robot._server_thread.join()
    chain.torques.clear()
    return robot, chain


def cycles(robot: MotorChainRobot, chain: StandingChain, clock: Clock, n: int) -> np.ndarray:
    """`n` control cycles DT apart; the torques the last one sent."""
    for _ in range(n):
        clock.now += DT
        robot.update()
    return chain.torques[-1]


def integral(clock: Clock) -> tuple[MotorChainRobot, StandingChain]:
    return make(clock, ki=KI, integral_limit=LIMIT, integral_deadband=DEADBAND)


def test_a_robot_without_ki_sends_no_integral_torque(clock: Clock) -> None:
    robot, chain = make(clock)
    robot.command_joint_pos(np.array([0.02, -0.02, 0.02]))
    assert not cycles(robot, chain, clock, 200).any()
    assert not robot.get_integral_torques().any()


def test_a_standing_command_integrates_its_error_once_it_has_stood(clock: Clock) -> None:
    robot, chain = integral(clock)
    error = np.array([0.02, -0.01, 0.02])
    robot.command_joint_pos(error)
    waiting = round(robot._integral_wait / DT)
    assert not cycles(robot, chain, clock, waiting - 1).any(), "nothing while the command is new"
    sent = cycles(robot, chain, clock, 11)
    # a cycle or two either side of the wait's end, by the clock's rounding
    assert sent[0] == pytest.approx(KI[0] * error[0] * DT * 10, rel=0.25)
    assert sent[1] == pytest.approx(KI[1] * error[1] * DT * 10, rel=0.25)
    assert sent[2] == 0.0, "a joint whose ki is 0 has none"
    before = sent.copy()
    after = cycles(robot, chain, clock, 5)
    np.testing.assert_allclose(after - before, KI * error * DT * 5, atol=1e-9)
    np.testing.assert_allclose(robot.get_integral_torques(), after)


def test_the_integral_torque_stops_at_its_limit(clock: Clock) -> None:
    robot, chain = integral(clock)
    robot.command_joint_pos(np.array([0.05, -0.05, 0.0]))
    sent = cycles(robot, chain, clock, 400)
    np.testing.assert_allclose(sent, [LIMIT[0], -LIMIT[1], 0.0])


def test_an_error_inside_the_deadband_leaves_the_integral_as_it_is(clock: Clock) -> None:
    robot, chain = integral(clock)
    robot.command_joint_pos(np.array([0.003, -0.003, 0.0]))
    assert not cycles(robot, chain, clock, 200).any()
    robot.command_joint_pos(np.array([0.02, 0.0, 0.0]))
    grown = cycles(robot, chain, clock, 60)
    assert grown[0] > 0.0
    chain.pos[0] = 0.02 - 0.003  # the joint came inside the deadband
    held = cycles(robot, chain, clock, 100)
    # the loop reads the joints a cycle after they moved, so one more cycle's worth at most
    assert held[0] == pytest.approx(grown[0], abs=1.5 * KI[0] * 0.02 * DT)


def test_a_command_that_keeps_moving_integrates_nothing(clock: Clock) -> None:
    robot, chain = integral(clock)
    for i in range(1, 60):
        robot.command_joint_pos(np.array([0.001 * i, -0.001 * i, 0.0]))
        sent = cycles(robot, chain, clock, 12)  # a new command every 48 ms, under the wait
        assert not sent.any()
    assert cycles(robot, chain, clock, 40).any(), "and it does once the command stands"


def test_a_stalled_loop_integrates_no_more_than_20_ms(clock: Clock) -> None:
    robot, chain = integral(clock)
    robot.command_joint_pos(np.array([0.02, 0.0, 0.0]))
    before = cycles(robot, chain, clock, 40)
    clock.now += 5.0
    robot.update()
    assert chain.torques[-1][0] - before[0] == pytest.approx(KI[0] * 0.02 * 0.02)


def test_a_joint_standing_still_integrates_no_slower_than_its_ramp(clock: Clock) -> None:
    ramp = np.array([3.0, 0.0, 3.0])
    robot, chain = make(clock, ki=KI, integral_ramp=ramp, integral_limit=LIMIT, integral_deadband=DEADBAND)
    error = np.array([0.005, 0.005, 0.005])  # ki times it: 2 Nm/s on joints 1 and 2, under the ramp
    robot.command_joint_pos(error)
    before = cycles(robot, chain, clock, 40).copy()  # past the wait and the joints' standing time
    rate = (cycles(robot, chain, clock, 25) - before) / (25 * DT)
    np.testing.assert_allclose(rate, [3.0, KI[1] * error[1], 3.0], rtol=1e-6)
    robot.command_joint_pos(np.array([0.02, 0.005, 0.005]))  # ki times it: 8 Nm/s, over the ramp
    before = cycles(robot, chain, clock, 30).copy()
    rate = (cycles(robot, chain, clock, 10) - before) / (10 * DT)  # still under the limit
    assert rate[0] == pytest.approx(KI[0] * 0.02), "the greater of the two, not their sum"


def test_a_joint_that_moves_has_no_ramp_until_it_has_stood_still(clock: Clock) -> None:
    ramp = np.array([3.0, 3.0, 3.0])
    robot, chain = make(clock, ki=np.zeros(N), integral_ramp=ramp, integral_limit=LIMIT, integral_deadband=DEADBAND)
    robot.command_joint_pos(np.array([0.5, 0.0, 0.0]))
    for _ in range(60):  # 0.24 s on its way, 0.125 rad/s: past the command's wait, never still
        chain.pos[0] += 0.0005
        assert not cycles(robot, chain, clock, 1).any()
    assert not cycles(robot, chain, clock, 10).any(), "nor for its first 40 ms at a stand"
    grown = cycles(robot, chain, clock, 30)
    assert 0.0 < grown[0] <= ramp[0] * 30 * DT


@pytest.mark.parametrize("leave", ["zero_torque_mode", "enter_gravity_comp_idle"])
def test_a_joint_out_of_position_control_has_no_integral_torque(clock: Clock, leave: str) -> None:
    robot, chain = integral(clock)
    robot.command_joint_pos(np.array([0.05, -0.05, 0.0]))
    assert cycles(robot, chain, clock, 100).any()
    getattr(robot, leave)()
    assert not cycles(robot, chain, clock, 1).any()
    assert not robot.get_integral_torques().any()


@pytest.mark.parametrize(
    "kw",
    [
        {"ki": [1.0, 1.0]},
        {"ki": [1.0, -1.0, 1.0]},
        {"ki": [1.0, 1.0, 1.0], "integral_limit": [1.0]},
        {"ki": [1.0, 1.0, 1.0], "integral_deadband": [0.1, 0.1, -0.1]},
        {"integral_ramp": [1.0, 1.0]},
        {"integral_ramp": [1.0, 1.0, -1.0]},
    ],
)
def test_settings_of_the_wrong_length_or_sign_are_refused(clock: Clock, kw: dict) -> None:
    with pytest.raises(AssertionError):
        make(clock, **kw)
