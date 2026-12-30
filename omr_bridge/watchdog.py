# omr_bridge/watchdog.py
"""[v11.01] 일괄 검증이 한 곡에 갇히지 않게 지키는 파수꾼.

가곡 164곡을 밤새 돌리던 중 한 곡이 파이썬 처리에서 끝나지 않자, 차례(PY_LOCK)를 기다리던 나머지 곡까지 모두 멈췄다.
Audiveris에는 시간 제한이 있었지만 우리 처리에는 없었다. 이제 한 곡이 '우리 처리'에 쓴 시간(Audiveris를 기다린 시간은 뺀다)이
한도를 넘으면, 그때 어느 줄을 돌고 있었는지 적어 두고 그 곡만 실패로 끝낸 뒤 다음 곡으로 넘어간다."""
import ctypes
import os
import signal
import subprocess
import sys
import threading
import time
import traceback

LIMIT = 30 * 60.0          # 한 곡의 우리 처리 한도(초). 보통 곡은 1~5분이다


class SongTimeout(BaseException):
    """Exception이 아니라 BaseException이다: 처리 곳곳의 'except Exception'이 삼키지 못하게"""


class Watch:
    """with Watch(limit) as w: … — 이 스레드의 일이 한도를 넘으면 SongTimeout을 던진다. on_tick(지난 초)은 약 1분마다"""

    def __init__(self, limit=None, on_tick=None, held=None, step=5.0):
        self.limit, self.on_tick, self.held, self.step = LIMIT if limit is None else limit, on_tick, held, step
        self.used, self.where, self._stop, self._mu = 0.0, "", threading.Event(), threading.Lock()

    def __enter__(self):
        self.tid = threading.get_ident()
        threading.Thread(target=self._run, daemon=True).start()
        return self

    def __exit__(self, *a):
        with self._mu:                                        # 끝난 뒤에 늦게 던져지지 않게
            self._stop.set()

    def _run(self):
        t0 = last = tick = time.monotonic()
        while not self._stop.wait(self.step):
            now = time.monotonic()
            if self.held is None or self.held():
                self.used += min(now - last, 3 * self.step)   # 절전에서 깨어난 시간은 세지 않는다
            last = now
            if self.on_tick and now - tick >= 60:
                tick = now
                try:
                    self.on_tick(now - t0)
                except Exception:
                    pass
            if self.used > self.limit:
                with self._mu:
                    if self._stop.is_set():
                        return
                    if not self.where:
                        fr = sys._current_frames().get(self.tid)
                        self.where = "".join(traceback.format_stack(fr)[-8:]) if fr else "?"
                    ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(self.tid), ctypes.py_object(SongTimeout))
                self._stop.wait(30.0)                         # 정리하는 동안 거듭 던지지 않는다. 그래도 안 끝나면 다시


def run_tree(cmd, timeout=None, **k):
    """subprocess.run과 같되, 시간이 넘으면 자식의 자식(자바)까지 끝낸다. 윈도우의 Audiveris.exe는 자바를 따로 띄우므로
    부모만 끝내면 자바가 남아 CPU와 파일을 계속 붙든다."""
    if not sys.platform.startswith("win"):
        k.setdefault("start_new_session", True)
    p = subprocess.Popen(cmd, **k)
    try:
        p.wait(timeout=timeout)
    except BaseException:
        try:
            if sys.platform.startswith("win"):
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            else:
                os.killpg(p.pid, signal.SIGKILL)
        except Exception:
            pass
        try:
            p.kill()
            p.wait(timeout=30)
        except Exception:
            pass
        raise
    return subprocess.CompletedProcess(cmd, p.returncode)
