"""プロセスのメモリを測る（macOS の phys_footprint。アクティビティモニタの「メモリ」と同じ値）。

DISTILL_PLAN.md の決まり: 常駐メモリは「プロセスの phys_footprint の最大値」で比べる。
  - phys_footprint は CPU 側も GPU（Metal / MPS）側も、このプロセスが持つ分をまとめて数える。
  - 区間の最大値は proc_reset_footprint_interval で区切って ri_interval_max_phys_footprint を読む。
    区切れない環境では、起動からの最大値（ri_lifetime_max_phys_footprint）だけを返す。
torch も mlx も import しない（どちらの環境からも使える）。
"""
from __future__ import annotations

import ctypes
import os
import sys

RUSAGE_INFO_V4 = 4
# rusage_info_v4 の並び（<sys/resource.h>）: 先頭 16 バイトの uuid のあとに uint64 が並ぶ
_PHYS_FOOTPRINT = 7
_LIFETIME_MAX = 28
_INTERVAL_MAX = 33

_lib = None


def _libproc():
    global _lib
    if _lib is None:
        if sys.platform != "darwin":
            raise OSError("phys_footprint は macOS でだけ測れる")
        _lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        _lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        _lib.proc_pid_rusage.restype = ctypes.c_int
    return _lib


def _rusage(pid=None):
    buf = (ctypes.c_uint64 * 64)()  # v4 は 2+35 個。余裕を持たせる
    if _libproc().proc_pid_rusage(pid or os.getpid(), RUSAGE_INFO_V4, ctypes.byref(buf)) != 0:
        raise OSError(ctypes.get_errno(), "proc_pid_rusage に失敗")
    return list(buf)[2:]


def reset_interval(pid=None) -> bool:
    """区間の最大値を今の値に戻す。できなければ False。"""
    lib = _libproc()
    fn = getattr(lib, "proc_reset_footprint_interval", None)
    if fn is None:
        return False
    fn.argtypes = [ctypes.c_int]
    fn.restype = ctypes.c_int
    return fn(pid or os.getpid()) == 0


class FootprintMeter:
    """with で囲んだ区間の phys_footprint の最大値（GB）を測る。

      m = FootprintMeter().start()
      ...
      m.stop()  # -> {"phys_footprint_peak_gb": ..., ...}
    """

    def __init__(self):
        self.interval_ok = False
        self.error = None

    def start(self):
        try:
            self.interval_ok = reset_interval()
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
        return self

    def stop(self) -> dict:
        if self.error:
            return {"phys_footprint_peak_gb": None, "memory_error": self.error}
        try:
            v = _rusage()
        except Exception as e:  # noqa: BLE001
            return {"phys_footprint_peak_gb": None, "memory_error": f"{type(e).__name__}: {e}"}
        lifetime = v[_LIFETIME_MAX] / 1e9
        return {
            # 区間を区切れたときは区間の最大値、区切れないときは起動からの最大値
            "phys_footprint_peak_gb": (v[_INTERVAL_MAX] if self.interval_ok else v[_LIFETIME_MAX]) / 1e9,
            "phys_footprint_peak_scope": "eval_interval" if self.interval_ok else "process_lifetime",
            "phys_footprint_lifetime_max_gb": lifetime,
            "phys_footprint_end_gb": v[_PHYS_FOOTPRINT] / 1e9,
        }

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.result = self.stop()
        return False
