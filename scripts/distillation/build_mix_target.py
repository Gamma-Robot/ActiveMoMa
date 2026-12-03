#!/usr/bin/env python3
"""Verified replan target, step 4: ActiveMoMa's mix, the parameterized mix with the Easter-egg labels of
giveup_labels.py: a replaced label takes the teacher's new reply as its last message; a new row is appended three
times, its images copied into the mix. Every other line is copied byte for byte. No row it changes or adds may come
from a test scene; it is built in <out>.tmp and renamed once it checks out.

    python3 scripts/distillation/build_mix_target.py --labels <giveup_labels.py out> --out <mix dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

D = Path("/data/activemoma")
V_PART = "/data/activemoma/sft/recover/V"
REPEAT = 3


def main() -> None:
    import shutil

    from plan_giveup import plan_instances
    from target_common import test_scenes

    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", type=Path, default=D / "sft/mix_param")
    ap.add_argument("--labels", type=Path, default=D / "sft/target_labels")
    ap.add_argument("--out", type=Path, default=D / "sft/mix_target")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    final, args.out = args.out, args.out.with_name(args.out.name + ".tmp")
    if args.out.exists():
        shutil.rmtree(args.out)  # a build that did not check out
    source = (args.mix / "train.jsonl").read_text().splitlines()
    metas = (args.mix / "meta.jsonl").read_text().splitlines()
    assert len(source) == len(metas)
    bad = test_scenes()
    ge = plan_instances("ge")
    repl = {}
    for line in (args.labels / "kind_replacements.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            assert r["v_index"] not in repl, r["v_index"]
            inst = int(re.search(r"instance_(\d+)", r["record"]).group(1))
            if inst in ge or ("eggs", inst) in bad:
                raise SystemExit(f"V row {r['v_index']}: instance {inst} is a ge or test scene")
            repl[int(r["v_index"])] = r
    same_dir = args.labels / "same"
    same_rows = [json.loads(x) for x in (same_dir / "train.jsonl").read_text().splitlines() if x.strip()]
    same_meta = [json.loads(x) for x in (same_dir / "meta.jsonl").read_text().splitlines() if x.strip()]
    assert len(same_rows) == len(same_meta)
    for m in same_meta:
        inst = int(re.search(r"instance_(\d+)", m["id"]).group(1))
        if ("eggs", inst) in bad or inst in ge or not m["id"].startswith("gv/"):
            raise SystemExit(f"{m['id']}: not a gv training scene")
    args.out.mkdir(parents=True)
    (args.out / "images_same").mkdir()
    changed = Counter()
    with (args.out / "train.jsonl").open("w") as train, (args.out / "meta.jsonl").open("w") as meta:
        for line, m in zip(source, metas):
            mm = json.loads(m)
            if mm["part"] == V_PART and int(mm["index"]) in repl:
                r = repl[int(mm["index"])]
                sample = json.loads(line)
                old = sample["messages"][-1]
                assert old["role"] == "assistant"
                sample["messages"][-1] = {**old, "content": r["text"]}
                mm["v2mg"] = {"kind": "kind", "state": r["state"]}
                train.write(json.dumps(sample) + "\n")
                meta.write(json.dumps(mm) + "\n")
                changed[int(mm["index"])] += 1
                continue
            train.write(line + "\n")
            meta.write(m + "\n")
        for j, (row, m) in enumerate(zip(same_rows, same_meta)):
            images = []
            for rel in row["images"]:
                dst = final / "images_same" / Path(rel).name  # the path the mix will have once renamed
                shutil.copy2(same_dir / rel, args.out / "images_same" / Path(rel).name)
                images.append(str(dst))
            row = {**row, "images": images}
            for _ in range(REPEAT):
                train.write(json.dumps(row) + "\n")
                meta.write(json.dumps({"part": str(same_dir), "repeat": REPEAT, "index": j, "meta": m, "v2mg": {"kind": "same", "state": m["state"]}}) + "\n")
    missing = sorted(set(repl) - set(changed))
    if missing or any(v != REPEAT for v in changed.values()):
        raise SystemExit(f"replacements not applied {REPEAT} times: missing {missing[:5]}, counts {sorted(set(changed.values()))}")
    # read it back
    out_lines = (args.out / "train.jsonl").read_text().splitlines()
    assert len(out_lines) == len(source) + REPEAT * len(same_rows), (len(out_lines), len(source), len(same_rows))
    diff = 0
    for i, (x, y) in enumerate(zip(source, out_lines[: len(source)])):
        if x == y:
            continue
        diff += 1
        p, q = json.loads(x), json.loads(y)
        assert p["images"] == q["images"] and p["messages"][:-1] == q["messages"][:-1], f"row {i}: more than the label differs"
    for y in out_lines[len(source):]:
        for img in json.loads(y)["images"]:
            assert (args.out / "images_same" / Path(img).name).exists() and Path(img).parent == final / "images_same", img
    digest = hashlib.sha256((args.out / "train.jsonl").read_bytes()).hexdigest()
    parts = json.loads((args.mix / "parts.json").read_text())
    report = {"source_mix": str(args.mix), "labels": str(args.labels), "samples": len(out_lines), "source_samples": len(source),
              "rows_replaced": diff, "kind_replacements": len(repl), "same_points": len(same_rows), "same_rows_added": REPEAT * len(same_rows),
              "shuffle": "the row count differs from the parameterized mix's, so the training order under seed 42 differs from it", "train_sha256": digest,
              "labels_judge": json.loads((args.labels / "judge.json").read_text())}
    (args.out / "parts.json").write_text(json.dumps({**parts, "train_sha256": digest, "v2mg": report}, indent=1))
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    args.out.rename(final)
    for y in (final / "train.jsonl").read_text().splitlines()[len(source):]:
        for img in json.loads(y)["images"]:
            assert Path(img).exists(), img
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
