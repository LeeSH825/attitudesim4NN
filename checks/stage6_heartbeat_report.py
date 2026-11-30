"""Summarize per-peer successful coordinator heartbeat returns on a concurrent test run."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path

from checks.stage0_runtime import safe_state


def read_rows(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def number(value):
    return round(value, 6)


def maximum(rows, field):
    return number(max((r[field] for r in rows if r.get(field) is not None), default=0.))


def summary(folder):
    sessions = []
    observed = defaultdict(list)
    seen = defaultdict(list)
    for path in sorted(folder.glob("node-*-*.jsonl")):
        rows = read_rows(path)
        node_no = int(path.name.split("-")[1])
        sessions.append((node_no, rows))
        for row in rows:
            if row["event"] == "coord_seen":
                seen[row["peer"]].append(row["t"])
            if row["event"] == "coord_dispatch" and row["peer"]:
                observed[row["peer"]].append((row["t"] + row["duration"], row["db_wait"]))
    result = []
    for node_no, rows in sessions:
        events = defaultdict(list)
        for row in rows:
            events[row["event"]].append(row)
        if not events["send"]:
            continue
        peer = events["send"][0]["peer"]
        # A test can restart a server or restore a coordinator. Each live test-process
        # session gets its own observation interval, excluding planned downtime.
        start, end = events["send"][0]["t"], events["send_end"][-1]["t"]
        times = sorted((t, wait) for t, wait in observed[peer] if start <= t <= end)
        gaps = [(a,b) for (a,_),(b,_) in zip(times, times[1:])]
        seen_times = sorted(t for t in seen[peer] if start <= t <= end)
        longest = max(gaps, key=lambda pair: pair[1]-pair[0], default=(0.,0.))
        item = {"node": node_no, "samples": len(times),
                "max_seen_gap_s": number(max((b-a for a,b in zip(seen_times,seen_times[1:])), default=0.)),
                "max_send_gap_s": maximum(events["send"],"gap"),
                "max_committed_gap_s": number(longest[1]-longest[0]),
                "max_tick_lock_s": maximum(events["tick_lock"],"duration"),
                "max_coord_begin_s": number(max((wait for _, wait in times),default=0.)),
                "max_round_trip_s": maximum(events["send_end"],"duration"),
                "max_claim_s": maximum(events["Execution.claim"],"duration"),
                "committed_gaps_over_1s": sum(b-a > 1 for a,b in gaps),
                "committed_gaps_over_1_5s": sum(b-a > 1.5 for a,b in gaps)}
        stacks = Counter()
        for row in events["gap_frames"]:
            trace = row["stacks"].get(str(row["heartbeat_thread"]), [])
            if trace:
                stacks[trace[0]] += 1
        item["sampled_heartbeat_locations"] = stacks.most_common(6)
        completed = [(None, row["t"]) for row in events["job_completed"]]
        # An external read of SELECT ... FROM attempt_events in the unmodified
        # baseline retains only job kind and timestamp. No state is copied.
        baseline_completions = folder.parent / "completed.json"
        if baseline_completions.is_file():
            completed = [(row["kind"],row["t"]) for row in json.loads(baseline_completions.read_bytes())
                         if row["peer"] == peer and start <= row["t"] <= end]
        item["after_job_completion"] = []
        for kind, stamp in completed:
            candidates = [(a,b) for a,b in gaps if b>=stamp and a<=stamp+10]
            if candidates:
                a,b = max(candidates,key=lambda pair:pair[1]-pair[0])
                item["after_job_completion"].append(dict(kind=kind,
                    max_gap_s=number(b-a), start_offset_s=number(a-stamp), end_offset_s=number(b-stamp)))
        result.append(item)
    return result


def main():
    parser = ArgumentParser(description="Summarize stage 6 heartbeat test profiles")
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    folder = safe_state(args.folder)
    print(json.dumps(summary(folder), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
