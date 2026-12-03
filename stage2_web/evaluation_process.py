"""Keep the evaluator and its numeric worker processes under one lifetime."""

from contextlib import ExitStack, contextmanager
import ctypes
import os
import signal
import subprocess


def watch_owner():
    # EOF also arrives when a standalone server dies outside a systemd unit.
    if os.name == "posix" and os.environ.pop("ORBIT_STUDIO_EVALUATOR_PARENT_PIPE", None) == "1":
        from threading import Thread
        def watch():
            os.read(0, 1)
            if os.getpid() == os.getpgrp():
                os.killpg(os.getpid(), signal.SIGKILL)
        Thread(target=watch, name="evaluation-owner", daemon=True).start()


@contextmanager
def evaluation_process(command, **kwargs):
    if os.name != "nt":
        with ExitStack() as pipes:
            reader, writer = os.pipe()
            pipes.callback(os.close, reader)
            pipes.callback(os.close, writer)
            kwargs["stdin"] = reader
            kwargs["env"] = dict(kwargs["env"], ORBIT_STUDIO_EVALUATOR_PARENT_PIPE="1")
            process = subprocess.Popen(command, start_new_session=True, **kwargs)

            def stop():
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

            try:
                yield process, stop
            finally:
                stop()
                process.wait()
        return

    import psutil
    from .cluster import job_object

    kernel = job_object._kernel()
    checked = job_object._checked
    handle = checked(kernel.CreateJobObjectW(None, None))
    process = None
    try:
        limits = job_object._Extended()
        limits.BasicLimitInformation.LimitFlags = job_object.KILL_ON_JOB_CLOSE
        checked(kernel.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)))
        # Suspend before assignment so even children of the venv launcher inherit this job.
        kwargs["creationflags"] |= 0x00000004  # CREATE_SUSPENDED
        process = subprocess.Popen(command, **kwargs)
        checked(kernel.AssignProcessToJobObject(handle, int(process._handle)))
        psutil.Process(process.pid).resume()
        yield process, lambda: checked(kernel.TerminateJobObject(handle, 1))
    finally:
        kernel.CloseHandle(handle)
        if process is not None:
            if process.poll() is None:
                process.terminate()
            process.wait()
