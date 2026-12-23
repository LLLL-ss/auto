"""Exercise capture shutdown with an in-memory link and simulated /state responses."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gui_run


def state(**changes):
    return dict(dict(mode='CARLA', backend_ok=True, route_available=True, route_enabled=True,
                     route_error='', collision_count=0, collision_latched=False, watchdog_count=0,
                     watchdog_fired=False, local_lane=False, gear='N', brake_at=200, throttle_at=254,
                     speed_kmh=0., frame_sequence=501), **changes)


@pytest.fixture
def shut_down(monkeypatch):
    def run(*replies, clicked=True, idle=True, local_lane=False, online=True,
            preview_seq=None, active=True, visible=True, paint_error=False):
        events, errors = [], []
        now = 0.
        index = 0

        def sleep(seconds):
            nonlocal now
            now += seconds
            assert now < 20, 'shutdown must finish within the acceptance runner timeout'

        def read():
            nonlocal index
            reply = replies[min(index, len(replies) - 1)]
            index += 1
            events.append('read')
            if isinstance(reply, Exception):
                raise reply
            return reply

        def disengage(enabled, reason=''):
            events.append('engage' if enabled else 'disengage')

        link = SimpleNamespace(set_auto=disengage, wait_idle=lambda timeout: events.append('sent') or idle,
                               snapshot=lambda: dict(gear='N', connection='online' if online else 'lost'))
        window = SimpleNamespace(vehicle=SimpleNamespace(link=link), close=lambda: events.append('close'))
        if preview_seq is not None:
            def repaint():
                events.append('paint')
                if paint_error:
                    raise RuntimeError('paint unavailable')
            window._carla_preview = SimpleNamespace(current=(preview_seq, 0., None), last_painted=6482,
                                                    timer=SimpleNamespace(isActive=lambda: active))
            window.view = SimpleNamespace(isVisible=lambda: visible, repaint=repaint)
        monkeypatch.setattr(gui_run, 'time', SimpleNamespace(sleep=sleep, monotonic=lambda: now))
        monkeypatch.setattr(gui_run, 'read_state', read)
        gui_run._close_capture(window, clicked, local_lane, errors)
        assert events[-1] == 'close' and events.count('close') == 1
        return events, errors

    return run


def test_shutdown_paints_pending_preview_after_disengaging(shut_down):
    events, errors = shut_down(state(), preview_seq=6484)
    assert not errors
    assert events == ['disengage', 'paint', 'sent', 'read', 'close']


@pytest.mark.parametrize('options', [dict(preview_seq=6482), dict(preview_seq=6484, active=False),
                                     dict(preview_seq=6484, visible=False)])
def test_shutdown_skips_drawn_or_inactive_preview(shut_down, options):
    events, errors = shut_down(state(), **options)
    assert not errors and 'paint' not in events


def test_shutdown_still_checks_parking_after_paint_error(shut_down):
    events, errors = shut_down(state(), preview_seq=6484, paint_error=True)
    assert events == ['disengage', 'paint', 'sent', 'read', 'close']
    assert len(errors) == 1 and 'paint unavailable' in errors[0]


def test_client_sent_neutral_is_not_a_server_acknowledgement(shut_down):
    # Both reported failures had D, Y254, X200, V0 at the server on disconnect.
    events, errors = shut_down(state(gear='D'), state(speed_kmh=.2), state(frame_sequence=502))
    assert not errors
    assert events == ['disengage', 'sent', 'read', 'read', 'read', 'close']


def test_no_automatic_output_never_initiates_control(shut_down):
    events, errors = shut_down(clicked=False)
    assert events == ['close'] and not errors


@pytest.mark.parametrize('change', [dict(gear='D'), dict(brake_at=0), dict(throttle_at=170),
                                   dict(speed_kmh=1.), dict(watchdog_count=1), dict(watchdog_fired=True),
                                   dict(collision_count=1), dict(backend_ok=False), dict(mode='other')])
def test_unconfirmed_or_faulted_state_is_reported_to_runner(shut_down, change):
    events, errors = shut_down(state(**change))
    assert errors and events.count('disengage') == 1


def test_failed_send_or_lost_connection_is_not_success(shut_down):
    for options in [dict(idle=False), dict(online=False)]:
        _, errors = shut_down(state(), **options)
        assert errors


def test_transient_watchdog_is_kept_while_waiting_for_standstill(shut_down):
    events, errors = shut_down(state(watchdog_fired=True, speed_kmh=.5), state())
    assert errors and events.count('read') == 2


def test_local_lane_transient_read_failure_retries_only_observation(shut_down):
    parked = state(local_lane=True, route_available=False, route_enabled=False,
                   route_id=0, visited_road_segments=0)
    events, errors = shut_down(ConnectionResetError('10054'), parked, local_lane=True)
    assert not errors and events == ['disengage', 'sent', 'read', 'read', 'close']


def test_disconnect_still_happens_after_unreachable_server(shut_down):
    events, errors = shut_down(TimeoutError('unreachable'))
    assert errors and events.count('disengage') == 1
