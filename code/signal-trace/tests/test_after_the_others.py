"""A reading's turn on a card (after-the-others.sh): behind this repository's jobs, and ON the lock when the card is another project's."""
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
WAITER = ROOT / 'records/development/2026-11-12-path-forward/after-the-others.sh'
OURS = ROOT / 'code/signal-trace'   # a job of this repository: its working folder is inside it

pytestmark = pytest.mark.skipif(not (shutil.which('flock') and shutil.which('lslocks')), reason='needs util-linux flock and lslocks')


@pytest.fixture
def card():
    """A card nobody has: its lock is a file of this test's own beside the real ones."""
    name = f'test-{os.getpid()}-{time.monotonic_ns()}'
    lock = Path(f'/run/user/{os.getuid()}/gpu{name}.lock')
    yield name, lock
    lock.unlink(missing_ok=True)


def reading(name, log, said='reading', code=0):
    return subprocess.Popen(['bash', str(WAITER), name, 'sh', '-c', f'echo {said} >> {log}; exit {code}'], cwd=OURS)


def test_a_free_lock_is_taken_at_once_and_the_commands_exit_code_is_the_waiters(card, tmp_path):
    name, _ = card
    began = time.monotonic()
    assert reading(name, tmp_path / 'log', code=7).wait(timeout=20) == 7
    assert time.monotonic() - began < 1 and (tmp_path / 'log').read_text().split() == ['reading']


def test_another_projects_series_back_to_back_does_not_keep_the_reading_out(card, tmp_path):
    """What happened on November 14: every test of the series takes the lock the instant the last one lets go. The reading waits ON the
    lock, so it gets the first release, and the series goes on after it."""
    name, lock = card
    log = tmp_path / 'log'
    series = subprocess.Popen(['bash', '-c', f'for i in 1 2 3 4; do flock {lock} sh -c "sleep 1.5; echo test >> {log}"; done'], cwd=tmp_path)
    time.sleep(0.4)
    assert reading(name, log).wait(timeout=30) == 0
    series.wait(timeout=30)
    order = log.read_text().split()
    assert order.count('test') == 4 and order.index('reading') < 3, order


def test_the_reading_stays_behind_a_job_of_this_repository_that_waits(card, tmp_path):
    """One of our jobs holds the lock and another waits ON it; the reading, started last, is not a second waiter the kernel could wake
    first: it goes after both."""
    name, lock = card
    log = tmp_path / 'log'
    holder = subprocess.Popen(['flock', str(lock), 'sh', '-c', f'sleep 2; echo holder >> {log}'], cwd=OURS)
    time.sleep(0.3)
    waiting = subprocess.Popen(['flock', str(lock), 'sh', '-c', f'sleep 1; echo waiting >> {log}'], cwd=OURS)
    time.sleep(0.3)
    assert reading(name, log).wait(timeout=40) == 0
    holder.wait(timeout=10)
    waiting.wait(timeout=10)
    assert log.read_text().split() == ['holder', 'waiting', 'reading']
