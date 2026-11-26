"""Windows-safe process worker for executing timed SymPy operations.

Because ``signal.SIGALRM`` is unavailable on Windows, potentially slow symbolic
operations (``sympy.integrate``, ``sympy.solveset``, ``singularities``) execute
in a reusable spawned child process. If an operation exceeds its timeout, the
child process is forcibly terminated so it never leaks CPU in the background.
"""

from __future__ import annotations

import atexit
import multiprocessing as mp
import queue
import threading
from typing import Any

import sympy


def _worker_loop(req_q: Any, resp_q: Any) -> None:
    """Persistent child-process loop handling symbolic SymPy jobs."""
    from sympy.calculus.util import singularities

    resp_q.put(("ready", None))

    while True:
        try:
            task = req_q.get()
        except (EOFError, OSError):
            break
        if task is None:
            break

        op, payload = task
        try:
            if op == "solveset":
                expr, sym, domain = payload
                res = sympy.solveset(expr, sym, domain=domain)
                resp_q.put(("ok", res))
            elif op == "integrate":
                integrand, sym, a, b = payload
                res = sympy.integrate(integrand, (sym, a, b))
                resp_q.put(("ok", res))
            elif op == "singularities":
                expr, sym, domain = payload
                res = singularities(expr, sym, domain)
                resp_q.put(("ok", res))
            else:
                resp_q.put(("error", f"Unknown operation: {op}"))
        except Exception as exc:  # noqa: BLE001
            resp_q.put(("error", f"{type(exc).__name__}: {exc}"))


class _TimedSymPyWorker:
    """Thread-safe manager around a single reusable spawned SymPy worker."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ctx = mp.get_context("spawn")
        self._proc: Any = None
        self._req_q: Any = None
        self._resp_q: Any = None

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            return
        self._cleanup_unlocked()
        self._req_q = self._ctx.Queue()
        self._resp_q = self._ctx.Queue()
        self._proc = self._ctx.Process(
            target=_worker_loop,
            args=(self._req_q, self._resp_q),
            daemon=True,
        )
        self._proc.start()
        try:
            status, _ = self._resp_q.get(timeout=15.0)
            if status != "ready":
                raise RuntimeError(f"Unexpected SymPy worker startup status: {status!r}")
        except Exception:  # noqa: BLE001
            self._cleanup_unlocked()
            raise

    def _cleanup_unlocked(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.is_alive():
                    self._proc.terminate()
                    self._proc.join(timeout=1.0)
            except Exception:  # noqa: BLE001
                pass
            self._proc = None
        for q in (self._req_q, self._resp_q):
            if q is not None:
                try:
                    q.close()
                    q.cancel_join_thread()
                except Exception:  # noqa: BLE001
                    pass
        self._req_q = None
        self._resp_q = None

    def run(self, op: str, payload: tuple[Any, ...], timeout: float) -> tuple[str, Any]:
        """Run a symbolic op with a hard timeout.

        Returns ``("ok", result)``, ``("timeout", None)``, or ``("error", message)``.
        """
        with self._lock:
            self._ensure_started()
            try:
                self._req_q.put((op, payload))
                status, value = self._resp_q.get(timeout=timeout)
                return status, value
            except queue.Empty:
                self._cleanup_unlocked()
                return "timeout", None
            except Exception as exc:  # noqa: BLE001
                self._cleanup_unlocked()
                return "error", str(exc)

    def warm_up(self) -> None:
        """Pre-start the child worker and complete SymPy imports."""
        with self._lock:
            self._ensure_started()

    def shutdown(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.is_alive() and self._req_q is not None:
                try:
                    self._req_q.put(None)
                    self._proc.join(timeout=0.5)
                except Exception:  # noqa: BLE001
                    pass
            self._cleanup_unlocked()


_WORKER = _TimedSymPyWorker()
atexit.register(_WORKER.shutdown)


def warm_up_worker() -> None:
    """Pre-start the reusable SymPy worker process."""
    _WORKER.warm_up()


def run_timed_sympy(op: str, payload: tuple[Any, ...], timeout: float = 4.0) -> tuple[str, Any]:
    """Execute a SymPy operation in the isolated worker with a hard timeout."""
    return _WORKER.run(op, payload, timeout=timeout)
