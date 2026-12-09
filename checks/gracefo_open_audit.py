"""기능 확인 전용. 실제 앱과 자식 프로세스가 여는 TEST 파일의 경로와 작업을 기록한다."""

import json
import os
from pathlib import Path
import shlex
import sys


def command_module(args):
    if "-m" in args:
        return args[args.index("-m") + 1]
    return ""


def install():
    work = Path(os.environ["GRACEFO_CHECK_WORK"])
    settings = json.loads((work / "audit/settings.json").read_bytes())
    test_numbers = frozenset(settings["test_folders"])
    module = command_module(sys.orig_argv)
    args = sys.orig_argv
    jobs = work / "state/runtime/jobs"
    operation, job = "검사", None
    permitted = []
    if module == "stage2_web.gracefo_jobs":
        source = Path(args[args.index(module) + 1]).resolve()
        if str(source) in settings["sources"]:
            operation, job = "준비", "등록-" + settings["sources"][str(source)]
            permitted = [source]
    elif module == "stage2_web.runs":
        directory = Path(args[-1]).resolve()
        if directory.parent == jobs:
            request = json.loads((directory / "request.json").read_bytes())
            if request.get("gracefo_replay") is True and request.get("source_id") in settings["registered"]:
                operation, job = "준비", directory.name
                permitted = [directory, jobs / request["source_id"]]
    elif module in ("stage2_web.stage9_worker", "stage2_web.valid_evaluation_worker"):
        job = Path(args[-1]).name
    log = os.open(work / "audit" / f"process-{os.getpid()}.jsonl", os.O_CREAT | os.O_APPEND | os.O_WRONLY)
    base = dict(pid=os.getpid(), parent_pid=os.getppid(), module=module, operation=operation, job=job)

    def record(event, **fields):
        os.write(log, (json.dumps(dict(base, event=event, **fields), ensure_ascii=False) + "\n").encode("utf-8"))

    record("start", child_args=list(sys.orig_argv[1:]))
    def is_test_window(candidate):
        return any(a.name in test_numbers and a.parent.name.lower() == "windows" for a in candidate.parents)

    def audit(event, args):
        if event == "subprocess.Popen":
            executable, command = args[:2]
            words = ([s.strip('"') for s in shlex.split(command, posix=False)]
                     if isinstance(command, str) else list(map(str, command)))
            if words and "python" in Path(executable or words[0]).name.lower():
                record("spawn", child_module=command_module(words), child_args=words[1:])
            return
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        name = os.fsdecode(args[0])
        path = Path(name).absolute()
        if is_test_window(path):
            path = path.resolve()
        elif path.is_relative_to(work) or any(path.is_relative_to(source) for source in settings["sources"]):
            path = path.resolve()
            if not is_test_window(path):
                return
        else:
            return
        allowed = any(path.is_relative_to(p) for p in permitted)
        if job and job.startswith("등록-") and path.is_relative_to(jobs):
            allowed = path.relative_to(jobs).parts[0].startswith(".register-")
        record("open", path=str(path), mode=args[1], flags=args[2], allowed=allowed)
        if not allowed:
            raise PermissionError("준비 작업 밖에서 TEST 창 파일을 열려고 했습니다.")
    sys.addaudithook(audit)
