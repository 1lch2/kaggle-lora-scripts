"""Export per-step T4 timings from a downloaded Kaggle log to CSV."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median


def read_steps(raw):
    try:
        events = json.loads(raw)
    except json.JSONDecodeError:
        events = None
    if isinstance(events, list):
        raw = "\n".join(e["data"] for e in events if isinstance(e, dict) and isinstance(e.get("data"), str))

    steps = {}
    invalid = 0
    decoder = json.JSONDecoder()
    for part in raw.split("T4_STEP ")[1:]:
        try:
            row, _ = decoder.raw_decode(part.lstrip())
            step, seconds = row["step"], row["seconds"]
            if type(step) is not int or step < 1 or type(seconds) not in (int, float) or seconds <= 0:
                raise ValueError
            if any(isinstance(v, float) and not math.isfinite(v) for v in row.values()):
                raise ValueError
        except (KeyError, TypeError, ValueError):
            invalid += 1
            continue
        steps[step] = row
    return dict(sorted(steps.items())), invalid


def report(steps, invalid, expected, output):
    if not steps:
        print(f"未找到有效 T4_STEP 记录，异常记录 {invalid} 条")
        return 1
    keys = {key for row in steps.values() for key in row}
    fields = ["step", "seconds"] + sorted(keys - {"step", "seconds"})
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(steps.values())

    last = max(steps)
    missing = []
    previous = 0
    for step in [*steps, max(expected or 0, last) + 1]:
        if step > previous + 1:
            missing.append(str(previous + 1) if step == previous + 2 else f"{previous + 1}–{step - 1}")
        previous = step
    target = f"预期 {expected} 步" if expected else "仅检查到最后一条记录，未核对总步数"
    print(f"记录 {len(steps)} 步，{target}，缺步 {', '.join(missing) or '无'}，异常记录 {invalid} 条")
    if 1 in steps:
        print(f"首步 {steps[1]['seconds']:.3f} s")
    print(f"全程平均 {mean(r['seconds'] for r in steps.values()):.3f} s/step")
    steady = sorted(r["seconds"] for i, r in steps.items() if i > 1)
    if steady:
        p95 = steady[math.ceil(len(steady) * .95) - 1]
        print(f"稳态（排除首步）平均 {mean(steady):.3f}，中位 {median(steady):.3f}，P95 {p95:.3f} s/step")
    for key in fields:
        if key.endswith("_s"):
            values = [r[key] for r in steps.values() if type(r.get(key)) in (int, float)]
            if values:
                print(f"{key} 全程平均 {mean(values):.3f} s（{len(values)} 步）")
    return int(bool(missing or invalid or (expected and last != expected)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--expected", type=int, help="expected number of steps, including warmup")
    args = parser.parse_args()
    if args.expected is not None and args.expected < 1:
        parser.error("--expected must be positive")
    if args.log.resolve() == args.csv.resolve():
        parser.error("input and output paths must differ")
    steps, invalid = read_steps(args.log.read_text(encoding="utf-8-sig"))
    with args.csv.open("w", encoding="utf-8", newline="") as output:
        return report(steps, invalid, args.expected, output)


if __name__ == "__main__":
    raise SystemExit(main())
