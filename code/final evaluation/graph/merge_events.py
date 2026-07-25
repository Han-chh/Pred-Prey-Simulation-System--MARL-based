"""
Dependencies:
- tensorboard

Usage:
  python merge_events.py --event1 <path> --event2 <path> --outdir <merged_logdir>
"""
import argparse
import os

from tensorboard.backend.event_processing import event_accumulator
from tensorboard.summary.writer.event_file_writer import EventFileWriter
from tensorboard.compat.proto import event_pb2, summary_pb2


def load_scalars(path):
    ea = event_accumulator.EventAccumulator(path, size_guidance={'scalars': 0})
    ea.Reload()
    data = {}
    for tag in ea.Tags().get('scalars', []):
        data[tag] = ea.Scalars(tag)
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--event1', required=True)
    parser.add_argument('--event2', required=True)
    parser.add_argument('--outdir', required=True)
    parser.add_argument('--run', default='merged_run')
    args = parser.parse_args()

    s1 = load_scalars(args.event1)
    s2 = load_scalars(args.event2)

    max_step1 = 0
    for tag, events in s1.items():
        if events:
            max_step1 = max(max_step1, max(e.step for e in events))

    # Auto-detect offset scale based on observed max step
    if max_step1 <= 200000:
        offset = max_step1
    else:
        offset = max_step1

    print(f"[MERGE] max_step1={max_step1} offset={offset}")

    out_run = os.path.join(args.outdir, args.run)
    os.makedirs(out_run, exist_ok=True)
    writer = EventFileWriter(out_run)

    all_tags = set(s1.keys()) | set(s2.keys())
    for tag in sorted(all_tags):
        merged = {}
        conflicts = 0
        for e in s1.get(tag, []):
            merged[e.step] = (e.wall_time, e.value)
        for e in s2.get(tag, []):
            step = e.step + offset
            if step in merged:
                conflicts += 1
            merged[step] = (e.wall_time, e.value)
        if conflicts:
            print(f"[MERGE] tag={tag} step_conflicts={conflicts} (kept latter)")
        for step in sorted(merged.keys()):
            wt, val = merged[step]
            ev = event_pb2.Event(
                wall_time=wt,
                step=step,
                summary=summary_pb2.Summary(
                    value=[summary_pb2.Summary.Value(tag=tag, simple_value=val)]
                ),
            )
            writer.add_event(ev)

    writer.flush()
    writer.close()
    print(f"[MERGE] wrote to {out_run}")


if __name__ == '__main__':
    main()
