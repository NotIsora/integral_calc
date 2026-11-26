"""Isolated subprocess case runner with hard per-case timeout support."""

from __future__ import annotations

import base64
import pickle
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import sympy

from core import CalculatorError, calculate_solid_volume
from core._worker import warm_up_worker

REPO_ROOT = Path(__file__).resolve().parent.parent


def _worker_main() -> None:
    """Read pickled case dicts as base64 lines, run calculate_solid_volume, reply."""
    while True:
        raw_line = sys.stdin.readline()
        if not raw_line:
            break
        line = raw_line.strip()
        if not line:
            continue
        case = pickle.loads(base64.b64decode(line.encode("ascii")))
        if case is None:
            break
        if case == "__ping__":
            warm_up_worker()
            payload: dict[str, Any] = {"status": "pong"}
            sys.stdout.write(base64.b64encode(pickle.dumps(payload)).decode("ascii") + "\n")
            sys.stdout.flush()
            continue

        t0 = time.perf_counter()
        try:
            res = calculate_solid_volume(
                f_latex=case["f_latex"],
                g_latex=case["g_latex"],
                a_latex=case["a"],
                b_latex=case["b"],
                axis=case["axis"],
                symbolic_timeout=2.0,
            )
            payload = {
                "status": "ok",
                "elapsed": time.perf_counter() - t0,
                "numeric_volume": res.numeric_volume,
                "numeric_error": res.numeric_error,
                "exact_volume_str": str(res.exact_volume) if res.exact_volume is not None else None,
                "exact_volume_latex": res.exact_volume_latex,
                "used_numerical_fallback": res.used_numerical_fallback,
                "warnings": res.warnings,
                "methods": [s.method for s in res.sub_intervals],
                "intervals": [(float(sympy.N(lo)), float(sympy.N(hi))) for lo, hi in res.bounds.selected_intervals],
            }
        except CalculatorError as exc:
            payload = {
                "status": "calc_error",
                "elapsed": time.perf_counter() - t0,
                "exc_type": type(exc).__name__,
                "exc_msg": str(exc),
            }
        except Exception as exc:  # noqa: BLE001
            payload = {
                "status": "crash",
                "elapsed": time.perf_counter() - t0,
                "exc_type": type(exc).__name__,
                "exc_msg": str(exc),
            }
        sys.stdout.write(base64.b64encode(pickle.dumps(payload)).decode("ascii") + "\n")
        sys.stdout.flush()


class TimedCaseRunner:
    """Reusable subprocess runner enforcing hard wall-clock timeouts per case."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen[str] | None = None
        self._q: queue.Queue[dict[str, Any]] | None = None
        self._reader: threading.Thread | None = None

    def _read_loop(self, stdout: Any, out_q: queue.Queue[dict[str, Any]]) -> None:
        try:
            while True:
                line = stdout.readline()
                if not line:
                    break
                s = line.strip()
                if not s:
                    continue
                out_q.put(pickle.loads(base64.b64decode(s.encode("ascii"))))
        except Exception:  # noqa: BLE001
            pass

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self.close()
        self._q = queue.Queue()
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "tests._case_runner"],
            cwd=str(REPO_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._reader = threading.Thread(target=self._read_loop, args=(self._proc.stdout, self._q), daemon=True)
        self._reader.start()

        # Warm up imports so cold start never counts against Case 1's timeout
        assert self._proc.stdin is not None
        self._proc.stdin.write(base64.b64encode(pickle.dumps("__ping__")).decode("ascii") + "\n")
        self._proc.stdin.flush()
        msg = self._q.get(timeout=15.0)
        if msg.get("status") != "pong":
            raise RuntimeError(f"Worker warm-up failed: {msg}")

    def run_case(self, case: dict[str, Any]) -> dict[str, Any]:
        timeout = float(case.get("timeout_sec", 5.0))
        self._ensure_started()
        assert self._proc is not None and self._proc.stdin is not None and self._q is not None
        t0 = time.perf_counter()
        try:
            self._proc.stdin.write(base64.b64encode(pickle.dumps(case)).decode("ascii") + "\n")
            self._proc.stdin.flush()
            return self._q.get(timeout=timeout)
        except queue.Empty:
            self.close()
            return {
                "status": "timeout",
                "elapsed": time.perf_counter() - t0,
                "exc_type": "TimeoutError",
                "exc_msg": f"Case exceeded hard timeout of {timeout:.1f}s",
            }
        except Exception as exc:  # noqa: BLE001
            self.close()
            return {
                "status": "crash",
                "elapsed": time.perf_counter() - t0,
                "exc_type": type(exc).__name__,
                "exc_msg": str(exc),
            }

    def close(self) -> None:
        if self._proc is not None:
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.close()
                except Exception:  # noqa: BLE001
                    pass
            if self._proc.poll() is None:
                try:
                    if sys.platform == "win32":
                        subprocess.run(
                            ["taskkill", "/F", "/T", "/PID", str(self._proc.pid)],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=5,
                            check=False,
                        )
                    else:
                        self._proc.kill()
                except Exception:  # noqa: BLE001
                    try:
                        self._proc.kill()
                    except Exception:  # noqa: BLE001
                        pass
                try:
                    self._proc.wait(timeout=2.0)
                except Exception:  # noqa: BLE001
                    pass
            self._proc = None
        if self._reader is not None:
            self._reader.join(timeout=1.0)
            self._reader = None
        self._q = None


if __name__ == "__main__":
    _worker_main()
