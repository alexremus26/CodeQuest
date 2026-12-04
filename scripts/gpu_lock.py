"""Lacăt între procese pentru modelele grele (Qwen-VL, Ollama): un singur test greu rulează odată.

    from scripts.gpu_lock import gpu_lock
    with gpu_lock():
        ...  # încarcă Qwen / rulează solverul

shortcut: lacăt pe director (mkdir e atomic); un proces mort e detectat după PID.
"""
import os
import time
from contextlib import contextmanager
from pathlib import Path

LOCK = Path("/tmp/codequest_gpu.lock")


def _stale() -> bool:
    try:
        os.kill(int((LOCK / "pid").read_text()), 0)
        return False
    except (FileNotFoundError, ValueError, ProcessLookupError):
        return True
    except PermissionError:
        return False


@contextmanager
def gpu_lock(poll: float = 3.0):
    waited = False
    while True:
        try:
            LOCK.mkdir()
            (LOCK / "pid").write_text(str(os.getpid()))
            break
        except FileExistsError:
            if _stale():
                (LOCK / "pid").unlink(missing_ok=True)
                LOCK.rmdir()
                continue
            if not waited:
                print("[gpu_lock] alt test folosește GPU-ul, aștept...", flush=True)
                waited = True
            time.sleep(poll)
    try:
        yield
    finally:
        (LOCK / "pid").unlink(missing_ok=True)
        LOCK.rmdir()
