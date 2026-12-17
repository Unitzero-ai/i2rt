"""Exercise the real control thread with a simulated CAN interface."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from i2rt.motor_drivers import dm_driver as dm


@pytest.fixture
def bus(monkeypatch: pytest.MonkeyPatch) -> Mock:
    interface = Mock()
    interface.motor_on.return_value = SimpleNamespace(position=0.0, torque=0.0, error_code="0x1")
    monkeypatch.setattr(dm, "run_startup_checks", Mock())
    monkeypatch.setattr(dm, "DMSingleMotorCanInterface", Mock(return_value=interface))
    return interface


def chain() -> dm.DMChainCanInterface:
    return dm.DMChainCanInterface(
        [(1, dm.MotorType.DM4310)], np.zeros(1), np.ones(1), channel="can-test", start_thread=False
    )


def test_close_waits_for_in_flight_can_exchange(bus: Mock) -> None:
    motors = chain()
    receiving = threading.Event()
    reply = threading.Event()
    order = []

    def exchange(**kwargs: object) -> SimpleNamespace:
        receiving.set()
        assert reply.wait(5)
        order.append("reply")
        return bus.motor_on.return_value

    bus.set_control.side_effect = exchange
    bus.close.side_effect = lambda: order.append("close")
    motors.start_thread()
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            assert receiving.wait(2)
            closing = pool.submit(motors.close)
            deadline = time.monotonic() + 2
            while motors.running and time.monotonic() < deadline:
                time.sleep(0.001)
            assert not motors.running
        finally:
            reply.set()
        closing.result(timeout=2)
    assert order == ["reply", "close"]


def test_close_without_starting_thread(bus: Mock) -> None:
    motors = chain()
    motors.close()
    motors.start_thread()
    motors.close()
    bus.set_control.assert_not_called()
    bus.close.assert_called_once_with()


def test_motor_failure_reaches_thread_exception_handler(bus: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    motors = chain()
    failure = RuntimeError("motor feedback failure")
    bus.set_control.side_effect = failure
    errors = []
    monkeypatch.setattr(threading, "excepthook", lambda error: errors.append(error.exc_value))
    motors.start_thread()
    motors.close()
    assert errors == [failure]
    bus.close.assert_called_once_with()


def test_shutdown_during_recovery_does_not_reenable_motors(bus: Mock) -> None:
    motors = chain()
    bus.try_receive_message.side_effect = lambda **kwargs: setattr(motors, "running", False)
    assert not motors._try_recover_motors()
    motors.close()
    bus.motor_on.assert_called_once_with(1, dm.MotorType.DM4310)
    bus.set_control.assert_not_called()
    bus.close.assert_called_once_with()
