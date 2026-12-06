"""Check disturbance regressions against deliberate single changes in a temporary source copy."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from checks.stage0_runtime import PROJECT, safe_state


APPLY = "srcs/disturbances/apply.py"
EVENTS = "srcs/disturbances/events.py"
MUTATIONS = [
    ("first sample leaks", APPLY, "left = int(times.searchsorted(start))",
     "left = max(0, int(times.searchsorted(start)) - 1)", "apply"),
    ("last sample lost", APPLY, 'times.searchsorted(end, side="right")', 'times.searchsorted(end)', "apply"),
    ("unchanged axis loses sign bit", APPLY, ", where=change != 0.", "", "apply"),
    ("drift clock in seconds", APPLY, "/ 3600.", "/ 1.", "apply"),
    ("noise variance", APPLY, 'np.sqrt(event["factor"] ** 2 - 1)', 'event["factor"] - 1', "apply"),
    ("pulse on time", APPLY, 'phase < event["duty"]', 'phase >= event["duty"]', "field"),
    ("stuck samples recaptured", APPLY, "if anchor_key not in self.anchors:", "if True:", "apply"),
    ("saturation omitted", APPLY, 'limit=event["file_value"]', 'limit=np.inf', "apply"),
    ("component sign", APPLY, "np.subtract(rows, original", "np.subtract(original, rows", "apply"),
    ("active ids lost", APPLY, 'fill[a:b]] = event["id"]', 'fill[a:b]] = 0', "apply"),
    ("saved count includes guards", APPLY, "if saved:", "if True:", "apply"),
    ("initialization mask", EVENTS, 'clear = cfg["init_window"] == "clear"', "clear = False", "config"),
    ("event seed ignored", EVENTS, "make_rng(seed, DISTURBANCE_EVENT_ID", "make_rng(0, DISTURBANCE_EVENT_ID", "config"),
    ("wrong channel accepted", "srcs/disturbances/settings.py", 'if kind == "external_field" and sensor != "mag":',
     "if False:", "config"),
    ("field response bypassed", "srcs/disturbances/field_stream.py", "perturbed_field[active] += delta[active]",
     "perturbed_field[active] += 0", "field"),
    ("publisher source identity", "srcs/datasets/writer.py", "\n", "\n# identity probe\n",
     "identity.WriterIdentity.test_original_source_hashes"),
]


def suite(root, names):
    modules = ["checks.test_disturbance_" + name for name in names]
    temp = root / ".tmp" / "temp"
    temp.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **dict.fromkeys(("TEMP", "TMP", "TMPDIR"), str(temp)),
           "ORBIT_STUDIO_STATE_DIR": str(temp.parent / "state")}
    return subprocess.run([sys.executable, "-B", "-m", "unittest", *modules], cwd=root,
                          env=env, capture_output=True, text=True, encoding="utf8", errors="replace", timeout=120)


def main():
    scratch = safe_state(os.environ["TEMP"])
    with TemporaryDirectory(prefix="mutants-", dir=scratch) as work:
        root = Path(work)
        for name in ("srcs", "config", "checks", "stage2_web"):
            shutil.copytree(PROJECT / name, root / name, ignore=shutil.ignore_patterns("__pycache__", "runtime"))
        names = sorted({case[-1] for case in MUTATIONS})
        baseline = suite(root, names)
        if baseline.returncode or "skipped=" in baseline.stderr:
            raise RuntimeError("The unmodified mutation controls failed.\n" + baseline.stderr[-1500:])
        detected = 0
        for label, file, original, replacement, test in MUTATIONS:
            target = root / file
            source = target.read_bytes()
            if original.encode() not in source:
                raise ValueError(f"Missing mutation site: {label}")
            try:
                target.write_bytes(source.replace(original.encode(), replacement.encode(), 1))
                outcome = suite(root, [test])
            finally:
                target.write_bytes(source)
            # An interpreter failure, setup error or skipped test does not kill a mutant.
            killed = bool(outcome.returncode == 1 and re.search(r"^FAIL:", outcome.stderr, re.M)
                          and not re.search(r"^ERROR:", outcome.stderr, re.M))
            print(f"{'detected' if killed else 'unverified'} · {label}", flush=True)
            if not killed and outcome.returncode:
                print(outcome.stderr[-900:], flush=True)
            detected += killed
        print(f"{detected}/{len(MUTATIONS)} detected")
        return int(detected != len(MUTATIONS))


if __name__ == "__main__":
    raise SystemExit(main())
