"""Controle da árvore de subprocessos iniciada por uma tarefa do NineCast."""

import os
import signal
import subprocess


if os.name == "nt":
    import ctypes as ct
    from ctypes import wintypes as win

    class _Limits(ct.Structure):
        _fields_ = [
            ("process_time", ct.c_longlong), ("job_time", ct.c_longlong),
            ("flags", win.DWORD), ("min_working_set", ct.c_size_t),
            ("max_working_set", ct.c_size_t), ("active_processes", win.DWORD),
            ("affinity", ct.c_size_t), ("priority", win.DWORD), ("scheduling", win.DWORD),
        ]

    class _ExtendedLimits(ct.Structure):
        _fields_ = [("basic", _Limits), ("io", ct.c_ulonglong * 6), ("memory", ct.c_size_t * 4)]

    _kernel = ct.WinDLL("kernel32", use_last_error=True)
    _kernel.CreateJobObjectW.argtypes = [ct.c_void_p, win.LPCWSTR]
    _kernel.CreateJobObjectW.restype = win.HANDLE
    _kernel.SetInformationJobObject.argtypes = [win.HANDLE, ct.c_int, ct.c_void_p, win.DWORD]
    _kernel.AssignProcessToJobObject.argtypes = [win.HANDLE, win.HANDLE]
    _kernel.TerminateJobObject.argtypes = [win.HANDLE, win.UINT]
    _kernel.OpenProcess.argtypes = [win.DWORD, win.BOOL, win.DWORD]
    _kernel.OpenProcess.restype = win.HANDLE
    _kernel.CloseHandle.argtypes = [win.HANDLE]


class ProcessTree:
    def __init__(self, command):
        self.job = None
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            encoding="utf-8", start_new_session=os.name != "nt",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        if os.name != "nt":
            return
        try:
            self.job = _kernel.CreateJobObjectW(None, None)
            if not self.job:
                raise ct.WinError(ct.get_last_error())
            limits = _ExtendedLimits()
            limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not _kernel.SetInformationJobObject(self.job, 9, ct.byref(limits), ct.sizeof(limits)):
                raise ct.WinError(ct.get_last_error())
            handle = _kernel.OpenProcess(0x0101, False, self.process.pid)
            if not handle:
                raise ct.WinError(ct.get_last_error())
            try:
                if not _kernel.AssignProcessToJobObject(self.job, handle):
                    raise ct.WinError(ct.get_last_error())
            finally:
                _kernel.CloseHandle(handle)
        except OSError:
            self.process.kill()
            self.close()
            raise

    def kill(self):
        if self.job:
            if not _kernel.TerminateJobObject(self.job, 1):
                raise ct.WinError(ct.get_last_error())
        else:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def close(self):
        if self.job:
            _kernel.CloseHandle(self.job)
            self.job = None
        elif self.process.poll() is None:
            self.kill()
        with self.process:
            pass
