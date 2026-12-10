"""The integral torque of MotorChainRobot's position loops, on a motor chain that stands still."""

import itertools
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


def test_a_settle_error_with_no_pulse_leaves_the_integral_holding_inside_the_deadband(clock: Clock) -> None:
    settle = np.array([0.0005, 0.0005, 0.0005])
    robot, chain = make(clock, ki=KI, integral_limit=LIMIT, integral_deadband=DEADBAND, integral_settle=settle)
    robot.command_joint_pos(np.array([0.003, -0.0004, 0.0]))  # both inside the deadband
    np.testing.assert_allclose(cycles(robot, chain, clock, 60), 0.0)
    chain.pos[0] = 0.003 - 0.006  # out of the deadband: the integral works as ever
    assert cycles(robot, chain, clock, 20)[0] > 0.0


def test_inside_the_deadband_the_integral_falls_for_each_rad_the_joint_travels(clock: Clock) -> None:
    shed = np.array([400.0, 400.0, 0.0])
    robot, chain = make(clock, ki=KI, integral_limit=LIMIT, integral_deadband=DEADBAND, integral_shed=shed)
    robot.command_joint_pos(np.array([0.02, 0.02, 0.02]))
    grown = cycles(robot, chain, clock, 60).copy()
    chain.pos[:] = 0.005  # on their way, still outside the deadband: nothing comes off
    assert (cycles(robot, chain, clock, 2) >= grown).all()
    # the loop reads the joints a cycle after they moved
    chain.pos[:] = 0.0165  # 0.5 mrad inside the deadband, whose edge is at 0.016
    before = cycles(robot, chain, clock, 2).copy()
    chain.pos[:] = 0.0175  # 1 mrad on
    np.testing.assert_allclose(cycles(robot, chain, clock, 2) - before, [-0.4, -0.4, 0.0], atol=1e-9)
    chain.pos[:] = 0.017  # and back by half of it
    np.testing.assert_allclose(cycles(robot, chain, clock, 2) - before, [-0.2, -0.2, 0.0], atol=1e-9)
    chain.pos[:] = 0.0  # out of the deadband again: only the travel inside it counts
    left = cycles(robot, chain, clock, 2) - before
    assert left[2] >= 0.0
    assert (left[:2] >= 0.2).all(), "the 1 mrad back to the edge is put on again, and the error grows it"


def test_a_shed_that_would_take_over_half_the_motors_damping_is_refused(clock: Clock) -> None:
    most = KD / (2 * mcr.SHED_DELAY)
    make(clock, ki=KI, integral_limit=LIMIT, integral_deadband=DEADBAND, integral_shed=np.full(N, most))
    with pytest.raises(AssertionError, match="integral_shed"):
        make(clock, ki=KI, integral_limit=LIMIT, integral_deadband=DEADBAND, integral_shed=np.full(N, most + 1))


SETTLE = np.array([0.0005, 0.0005, 0.0005])
MOST = np.array([0.8, 0.8, 0.0])


def pulsed(clock: Clock) -> tuple[MotorChainRobot, StandingChain]:
    return make(
        clock, ki=KI, integral_limit=LIMIT, integral_deadband=DEADBAND, integral_settle=SETTLE, integral_pulse=MOST
    )


def pulses(sent: List[np.ndarray], joint: int, level: float = 0.0) -> List[tuple[int, int, float]]:
    """The pulses in the torques sent to `joint`, over the torque `level` under them: (first cycle, cycles, height)."""
    out: List[tuple[int, int, float]] = []
    for k, row in enumerate(sent):
        height = row[joint] - level
        if abs(height) > 1e-9:
            if out and out[-1][0] + out[-1][1] == k:
                out[-1] = (out[-1][0], out[-1][1] + 1, out[-1][2])
            else:
                out.append((k, 1, float(height)))
    return out


def test_a_joint_off_its_new_command_inside_the_deadband_is_pulsed_toward_it(clock: Clock) -> None:
    robot, chain = pulsed(clock)
    robot.command_joint_pos(np.array([0.003, -0.0004, 0.003]))
    cycles(robot, chain, clock, 60)
    got = pulses(chain.torques, 0)
    assert got[0][0] * DT >= 0.07, "not before the command has stood"
    assert all(n == mcr.PULSE_CYCLES for _, n, _ in got)
    assert all(b[0] - a[0] >= mcr.PULSE_WATCH - 1 for a, b in itertools.pairwise(got))
    heights = [h for _, _, h in got]
    np.testing.assert_allclose(heights[0], MOST[0] / 2, err_msg="the least pulse first")
    np.testing.assert_allclose(
        np.diff(heights), MOST[0] / 16, err_msg="a step higher each time the joint has not moved"
    )
    assert not pulses(chain.torques, 1), "none within the settle error"
    assert not pulses(chain.torques, 2), "none on a joint without integral_pulse"
    assert robot.get_integral_torques()[0] == 0.0, "the integral does not grow inside the deadband"


def test_a_pulse_that_moved_the_joint_sets_the_level_of_the_next(clock: Clock) -> None:
    robot, chain = pulsed(clock)
    robot.command_joint_pos(np.array([0.003, 0.0, 0.0]))
    while not pulses(chain.torques, 0):
        cycles(robot, chain, clock, 1)
    chain.pos[0] = 0.0003  # the pulse moved the joint a little
    cycles(robot, chain, clock, 2 * mcr.PULSE_WATCH)
    first, second = pulses(chain.torques, 0)[:2]
    total = KP * 0.003 + first[2]  # the torque the first pulse took the joint to
    np.testing.assert_allclose(second[2], total - MOST[0] / 64 - KP * 0.0027)


def test_a_joint_is_pulsed_no_more_than_the_count_for_one_command(clock: Clock) -> None:
    robot, chain = pulsed(clock)
    robot.command_joint_pos(np.array([0.003, 0.0, 0.0]))
    cycles(robot, chain, clock, 3 * mcr.PULSE_COUNT * mcr.PULSE_WATCH)
    assert robot._pulse_given[0] == mcr.PULSE_COUNT
    assert robot.get_integral_torques()[0] > 0.0, "a level over the most pulse is one the integral grows toward"
    assert max(abs(h) for _, _, h in pulses(chain.torques, 0, 0.0)[:8]) <= MOST[0] + 1e-9
    robot.command_joint_pos(np.array([0.0035, 0.0, 0.0]))
    cycles(robot, chain, clock, 60)
    assert 0 < robot._pulse_given[0] < mcr.PULSE_COUNT, "a new command has its own"


def test_a_joint_that_does_not_come_in_stores_no_more_than_a_part_of_its_pulse(clock: Clock) -> None:
    robot, chain = pulsed(clock)
    most = mcr.PULSE_WALK * MOST[0]
    for k in range(6):  # each a new command, and the joint stays where it is
        robot.command_joint_pos(np.array([0.003 + 0.0002 * k, 0.0, 0.0]))
        chain.torques.clear()
        cycles(robot, chain, clock, 2 * mcr.PULSE_COUNT * mcr.PULSE_WATCH)
        stored = robot.get_integral_torques()[0]
        assert stored <= most + KI[0] * 0.004 * DT, "however many commands it is given there"
    np.testing.assert_allclose(stored, most, atol=KI[0] * 0.004 * DT)
    heights = [h for _, _, h in pulses(chain.torques, 0, stored)]
    assert len(heights) == mcr.PULSE_COUNT, "the pulses go on"
    np.testing.assert_allclose(heights, MOST[0], err_msg="at their most")


def test_a_joint_that_has_settled_or_left_its_deadband_stores_anew(clock: Clock) -> None:
    robot, chain = pulsed(clock)
    most = mcr.PULSE_WALK * MOST[0]
    robot.command_joint_pos(np.array([0.003, 0.0, 0.0]))
    cycles(robot, chain, clock, 2 * mcr.PULSE_COUNT * mcr.PULSE_WATCH)
    first = robot.get_integral_torques()[0]
    chain.pos[0] = 0.003  # the joint came in
    cycles(robot, chain, clock, 2)
    robot.command_joint_pos(np.array([0.006, 0.0, 0.0]))
    cycles(robot, chain, clock, 2 * mcr.PULSE_COUNT * mcr.PULSE_WATCH)
    second = robot.get_integral_torques()[0]
    np.testing.assert_allclose(second - first, most, atol=KI[0] * 0.004 * DT, err_msg="from what it held settled")
    robot.command_joint_pos(np.array([0.003 + 2 * DEADBAND[0], 0.0, 0.0]))
    np.testing.assert_allclose(
        cycles(robot, chain, clock, 400)[0], LIMIT[0], err_msg="outside the deadband the integral grows to its limit"
    )


def test_an_integral_that_holds_near_the_level_gives_way_before_the_pulse(clock: Clock) -> None:
    robot, chain = pulsed(clock)
    robot.command_joint_pos(np.array([0.003, 0.0, 0.0]))
    while not pulses(chain.torques, 0):
        cycles(robot, chain, clock, 1)
    chain.pos[0] = 0.0003  # the first pulse moved the joint: its level that way is known
    cycles(robot, chain, clock, mcr.PULSE_WATCH)
    robot.command_joint_pos(np.array([0.0203, 0.0, 0.0]))
    grown = cycles(robot, chain, clock, 60)[0]
    assert grown > MOST[0]
    chain.pos[0] = 0.0173  # friction let go and the joint came inside the deadband
    chain.torques.clear()
    while not robot._pulse[0]:
        cycles(robot, chain, clock, 1)
    left = robot.get_integral_torques()[0]
    assert 0.0 <= left < grown - MOST[0] / 2
    np.testing.assert_allclose(
        robot._pulse[0], MOST[0] / 2, err_msg="the least pulse, on what the integral was left with"
    )
    falls = -np.diff([row[0] for row in chain.torques[:-1]])
    assert (falls <= MOST[0] / 16 + 1e-9).all(), "it gives way a step a cycle"


def test_a_settle_error_over_the_deadband_is_refused(clock: Clock) -> None:
    with pytest.raises(AssertionError):
        make(clock, ki=KI, integral_limit=LIMIT, integral_deadband=DEADBAND, integral_settle=DEADBAND * 2)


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
        {"ki": [1.0, 1.0, 1.0], "integral_shed": [0.1, -0.1, 0.1]},
    ],
)
def test_settings_of_the_wrong_length_or_sign_are_refused(clock: Clock, kw: dict) -> None:
    with pytest.raises(AssertionError):
        make(clock, **kw)
