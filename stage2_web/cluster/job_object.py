"""Own the server and all its workers with one non-inheritable Windows Job handle."""

import ctypes
from ctypes import wintypes as w
import os


KILL_ON_JOB_CLOSE = 0x2000
_handle = None


class _Basic(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", w.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", w.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", w.DWORD), ("SchedulingClass", w.DWORD)]


class _Extended(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", _Basic), ("IoInfo", ctypes.c_uint64 * 6),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


def _kernel():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    signatures = {
        "CreateJobObjectW": (w.HANDLE, [w.LPVOID, w.LPCWSTR]),
        "SetInformationJobObject": (w.BOOL, [w.HANDLE, ctypes.c_int, w.LPVOID, w.DWORD]),
        "AssignProcessToJobObject": (w.BOOL, [w.HANDLE, w.HANDLE]),
        "TerminateJobObject": (w.BOOL, [w.HANDLE, w.UINT]),
        "GetCurrentProcess": (w.HANDLE, []),
        "IsProcessInJob": (w.BOOL, [w.HANDLE, w.HANDLE, ctypes.POINTER(w.BOOL)]),
        "QueryInformationJobObject": (w.BOOL, [w.HANDLE, ctypes.c_int, w.LPVOID, w.DWORD, w.LPVOID]),
        "GetHandleInformation": (w.BOOL, [w.HANDLE, ctypes.POINTER(w.DWORD)]),
        "OpenProcess": (w.HANDLE, [w.DWORD, w.BOOL, w.DWORD]),
        "CloseHandle": (w.BOOL, [w.HANDLE]),
    }
    for name, (result, arguments) in signatures.items():
        function = getattr(kernel, name)
        function.restype = result
        function.argtypes = arguments
    return kernel


def _checked(value):
    if not value:
        raise ctypes.WinError(ctypes.get_last_error())
    return value


def attach():
    """Never close an assigned handle, even when later verification fails."""
    global _handle
    if os.name != "nt":
        return {"ok": False, "reason": "job_object_unsupported"}
    operation = "load_kernel32"
    try:
        kernel = _kernel()
        if _handle is None:
            operation = "CreateJobObjectW"
            handle = _checked(kernel.CreateJobObjectW(None, None))
            try:
                limits = _Extended()
                limits.BasicLimitInformation.LimitFlags = KILL_ON_JOB_CLOSE
                operation = "SetInformationJobObject"
                _checked(kernel.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)))
                operation = "AssignProcessToJobObject"
                _checked(kernel.AssignProcessToJobObject(handle, kernel.GetCurrentProcess()))
            except BaseException:
                kernel.CloseHandle(handle)
                raise
            _handle = handle
        member = w.BOOL()
        limits = _Extended()
        flags = w.DWORD()
        operation = "IsProcessInJob"
        _checked(kernel.IsProcessInJob(kernel.GetCurrentProcess(), _handle, ctypes.byref(member)))
        operation = "QueryInformationJobObject"
        _checked(kernel.QueryInformationJobObject(_handle, 9, ctypes.byref(limits), ctypes.sizeof(limits), None))
        operation = "GetHandleInformation"
        _checked(kernel.GetHandleInformation(_handle, ctypes.byref(flags)))
        limit_flags = limits.BasicLimitInformation.LimitFlags
        ok = bool(member.value and limit_flags == KILL_ON_JOB_CLOSE and not flags.value & 1)
        return {"ok": ok, "in_job": bool(member.value), "limit_flags": limit_flags,
                "inheritable": bool(flags.value & 1), "reason": None if ok else "job_object_verification"}
    except (OSError, AttributeError) as exc:
        return {"ok": False, "reason": "job_object_unavailable", "operation": operation,
                "winerror": getattr(exc, "winerror", None)}


def contains(pid):
    if _handle is None:
        return False
    kernel = _kernel()
    process = _checked(kernel.OpenProcess(0x1000, False, pid))
    try:
        member = w.BOOL()
        _checked(kernel.IsProcessInJob(process, _handle, ctypes.byref(member)))
        return bool(member.value)
    finally:
        kernel.CloseHandle(process)
