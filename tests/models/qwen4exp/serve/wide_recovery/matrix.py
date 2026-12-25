"""Run the manual Qwen4 recovery matrix in disposable worktrees. See README.md."""
import argparse
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import traceback
import zipfile

HERE = Path(__file__).resolve().parent
REVS = {"A": "e3263458e4fe0154c50dd0ce7c236bc8d4bb46e8",
        "S": "528ccf906e5cf7ccd5d533a44775c68713d00d6f",
        "B": "9ee8dadd1cf8c83d2447327b2574dd8c9538d4f7"}
REVS["F"] = REVS["B"]
FIXTURES = ["conv", "struct", "prose", "grammar"]
EXE = ".exe" if os.name == "nt" else ""


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def execute(root, cmd, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with (evidence / "order.jsonl").open("a", encoding="utf-8") as f:
        print(json.dumps([datetime.datetime.now().astimezone().isoformat(), str(root),
                          str(log.relative_to(evidence)), list(map(str, cmd))]), file=f)
    print(log.relative_to(evidence), flush=True)
    with log.open("wb") as out, Path(str(log) + ".err").open("wb") as err:
        result = subprocess.run(cmd, cwd=root, stdout=out, stderr=err, check=cmd[0] != "ctest")
    if cmd[0] == "ctest" and (result.returncode or "Skipped" in log.read_text(errors="replace")):
        problems.append(f"Check failed or skipped tests in {log.name}")


def build():
    for arm, revision in REVS.items():
        root = work / arm
        logs = evidence / "build" / arm
        execute(repo, ["git", "worktree", "add", "--detach", root, revision], logs / "checkout.log")
        if arm == "F":
            execute(root, ["git", "apply", HERE / "oom.patch"], logs / "apply.log")
        execute(root, ["git", "rev-parse", "HEAD"], logs / "commit.txt")
        execute(root, ["git", "diff"], logs / "source.patch")
        execute(root, ["uv", "sync", "--locked", "--inexact"], logs / "uv.log")
        execute(root, ["cmake", "--preset", "release", "-DBASALT_MODELS=qwen4exp",
                       "-DBUILD_TESTING=ON"], logs / "configure.log")
        cmd = ["cmake", "--build", "--preset", "release", "--parallel", "8"]
        if arm == "F":
            cmd += ["--target", "basalt"]
        execute(root, cmd, logs / "build.log")
        files = ["bin/basalt" + EXE]
        if arm != "F":
            files += ["bin/basalt-bench" + EXE, "data/profiles/qwen4exp-40x256.prof",
                      "data/bench/conv.ids", "data/bench/struct.ids", "data/bench/prose.ids"]
        (logs / "inputs.sha256").write_text("".join(f"{digest(root / f)}  {f}\n" for f in files))


def test():
    for arm in ("A", "S", "B"):
        root = work / arm
        ctest = ["ctest", "--test-dir", "build", "-C", "Release", "--no-tests=error", "--output-on-failure"]
        execute(root, ctest + ["-L", "^cpu$", "-j", "8"], evidence / f"{arm}-cpu.log")
        if arm == "B":
            execute(root, ctest + ["-R", "^elastic_array_test$"], evidence / "B-gpu.log")
        plans = [(str(w), w, []) for w in (8, 16, 24, 32)]
        if arm == "B":
            plans.extend((d, 32, ["--drafter", d]) for d in ("dflash2", "mtp"))
        for label, width, flags in plans:
            execute(root, [root / "bin" / ("basalt" + EXE), "--model", model, "--serve", "--gpu-plan",
                           "--gpu", "0", "--grammar", "on", "--spec", str(width), "--kv", "int8",
                           "--max-context", "66661", "--expert-cache", "auto", "--adapt-every", "0",
                           "--pool-workers", "23", *flags], evidence / "plans" / f"{arm}-{label}.json")

    def replay(arm, case, label, width=32, cache="auto"):
        root = work / arm
        execute(root, [sys.executable, HERE / "replay.py", root, model, evidence / label,
                       case, str(width), str(cache)], evidence / "runs" / (label + ".log"))

    for arm in "AB":
        replay(arm, "greedy", f"ids-auto-8/{arm}", 8)
    for width in (32, 16, 24):
        for policy in ("auto", "fixed"):
            cache = "auto" if policy == "auto" else "6400"
            for i, arm in enumerate("ABBA", 1):
                root = work / arm
                folder = evidence / f"bench-{policy}-{width}" / f"{i}{arm}"
                spec = 8 if arm == "A" and policy == "fixed" else width
                execute(root, [root / "bin" / ("basalt-bench" + EXE), "--model", model, "-t",
                               ",".join(FIXTURES), "-r", "1", "--seed", "1", "-o", "json", "--logs",
                               folder / "engine", "--spec", str(spec), "--", "--kv", "int8", "--max-context",
                               "66661", "--expert-cache", cache, "--adapt-every", "0", "--pool-workers", "23"],
                        folder / "result.json")
            for arm in "AB":
                spec = 8 if arm == "A" and policy == "fixed" else width
                replay(arm, "greedy", f"ids-{policy}-{width}/{arm}", spec, cache)
    for control in ("A", "S"):
        for i, arm in enumerate(control + "BB" + control, 1):
            replay(arm, "mixed", f"mixed-{control}/{i}{arm}")
    replay("B", "repeat", "repeat/B")
    protocol = (evidence / "repeat/B/protocol.log").read_text(encoding="utf-8")
    slots = re.search(r" expert_slots=(\d+)", protocol)[1]
    replay("A", "repeat", "repeat/A", 8, slots)
    replay("B", "default", "default")
    for case in ("oom1", "oom7", "access", "oom7-adaptive"):
        replay("F", case, case)
    for case in ("steady", "staged", "heavy", "custom", "adaptive", "soak", "fresh", "reread"):
        replay("B", case, case)


def summarize():
    with (evidence / "requests.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow("leg task slots tokens decode_ms windows tok_s ms_per_window passes_s max_rows wide wall_s".split())
        for draft in sorted(evidence.rglob("draft.log")):
            d = draft.parent
            groups = []
            for line in draft.read_text().splitlines():
                if line.startswith("R "):
                    groups.append([])
                if line.startswith("W "):
                    groups[-1].append(int(line.split()[1]))
            if (d.parent / "result.json").exists():
                d = d.parent
                data = json.loads((d / "result.json").read_bytes())
                slots = data["engine_info"]["expert_slots"]
                rows = [(r["test"], r["tokens"], r["decode_ms"], r["windows"], "") for r in data["results"]]
            else:
                text = (d / "protocol.log").read_text(encoding="utf-8")
                slots = re.search(r" expert_slots=(\d+)", text)[1]
                done = [s.split() for s in text.splitlines() if s.startswith("BDONE ")]
                walls = re.findall(r"^WALL (\w+) ([\d.]+)", text, re.M)
                if not done:  # GEN identity runs have no BDONE.
                    continue
                rows = [(t, int(s[2]), float(s[4]), int(s[7]), wall)
                        for (t, wall), s in zip(walls, done, strict=True)]
            for (name, tokens, ms, count, wall), widths in zip(rows, groups, strict=True):
                if d.name in ("oom1", "oom7", "access", "oom7-adaptive"):
                    if name == "struct" and (max(widths) != 8 or tokens != 7230):
                        problems.append(f"Eight-row fallback failed in {d.name}")
                    if name == "struct2" and max(widths) != 32:
                        problems.append(f"Retry never reached 32 rows in {d.name}")
                if d.parent.name == "bench-auto-32" and d.name.endswith("B"):
                    if name == "tg struct" and max(widths) != 32:
                        problems.append(f"32-row path missing in {d.name}")
                    if name != "tg struct" and max(widths) > 8:
                        problems.append(f"Review wide windows in {d.name} {name}")
                w.writerow([d.relative_to(evidence), name, slots, tokens, ms, count, 1000*tokens/ms,
                            ms/count, 1000*count/ms, max(widths), sum(x > 8 for x in widths), wall])
    with (evidence / "identity.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["comparison", "fixture", "A", "B", "identical", "first_diff_zero_based"])
        for path in sorted(evidence.glob("*/A/*.ids")):
            left, right = [p.read_text().strip().split(",") for p in (path, path.parent.parent / "B" / path.name)]
            n = next((i for i, pair in enumerate(zip(left, right)) if pair[0] != pair[1]), min(len(left), len(right)))
            w.writerow([path.parent.parent.name, path.stem, len(left), len(right), left == right,
                        "" if left == right else n])
            if left != right and ("fixed" in path.parent.parent.name or path.stem.startswith("struct")):
                problems.append(f"Greedy mismatch in {path.parent.parent.name}/{path.stem} at {n}")
    with (evidence / "recovery.log").open("w", encoding="utf-8") as f:
        for path in sorted(evidence.rglob("engine.log")):
            text = path.read_text(encoding="utf-8", errors="replace")
            label = path.parent.relative_to(evidence)
            if "gpu_match=0" in text or "series refill mismatch" in text:
                problems.append(f"Residency or byte mismatch in {label}")
            if path.parent.name in ("oom1", "oom7", "oom7-adaptive", "access"):
                if text.count("series test: inject") != 1 or text.count("series rollback:") != 1:
                    problems.append(f"Missing single injection and rollback in {label}")
            snaps = re.findall(r"series (?:idle|returned): verifier=(\d+) MiB slots=(\d+).*?evicted=(\d+) map=(\w+)", text)
            if path.parent.name in ("steady", "staged", "heavy", "custom", "adaptive", "soak", "fresh", "reread",
                                    "oom1", "oom7", "oom7-adaptive", "access", "default") or label.as_posix() == "repeat/B":
                if not snaps or snaps[-1][:3] != snaps[0][:3] or snaps[-1][2] != "0":
                    problems.append(f"Check final verifier, capacity and evictions in {label}")
                elif path.parent.name not in ("adaptive", "default", "oom7-adaptive") and snaps[-1][3] != snaps[0][3]:
                    problems.append(f"Changed final expert map in {label}")
            for line in text.splitlines():
                if re.search(r"series |cache is whole|cache \d+ ->|ordinary verifier|VRAM reserve:", line):
                    print(path.parent.relative_to(evidence), line, file=f)


def archive():
    files = sorted(p for p in evidence.rglob("*") if p.is_file())
    manifest = evidence / "MANIFEST.sha256"
    manifest.write_text("".join(f"{digest(p)}  {p.relative_to(evidence).as_posix()}\n" for p in files),
                        encoding="utf-8", newline="\n")
    output = work / "Qwen4-Windows-results.zip"
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as z:
        for path in files + [manifest]:
            z.write(path, path.relative_to(evidence))
    with zipfile.ZipFile(output) as z:
        if z.testzip() is not None:
            raise RuntimeError("Archive integrity check failed")
    print(output, digest(output), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("work", type=Path, help="new short directory outside the checkout")
    args = parser.parse_args()
    repo = Path.cwd()
    model = args.model.resolve(strict=True)
    if not model.is_file():
        parser.error("Expected a single .basalt model file")
    work = args.work.resolve()
    if work.is_relative_to(repo):
        parser.error("Choose a new directory outside the clone for the worktrees and ZIP")
    problems = []
    work.mkdir(parents=True)
    evidence = work / "evidence"
    evidence.mkdir()
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    try:
        for name in ("replay.py", "matrix.py", "oom.patch", "README.md"):
            shutil.copyfile(HERE / name, evidence / name)
        execute(repo, ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,power.limit",
                       "--format=csv"], evidence / "gpu.csv")
        (evidence / "model.sha256").write_text(f"{digest(model)}  {model.name}\n", encoding="utf-8")
        build()
        with (evidence / "telemetry.csv").open("wb") as f:
            monitor = subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=timestamp,memory.free,"
                                        "memory.used,power.limit,power.draw,temperature.gpu,clocks.sm",
                                        "--format=csv", "-lms", "500"], stdout=f)
            try:
                test()
            finally:
                if monitor.poll() is None:
                    monitor.terminate()
                monitor.wait()
        summarize()
        if problems:
            (evidence / "REVIEW.txt").write_text("\n".join(problems) + "\n")
            print(*problems, sep="\n")
        (evidence / "COMPLETE.txt").write_text("Collection finished. Review the checks in README.md.\n")
    except (Exception, KeyboardInterrupt):
        (evidence / "INCOMPLETE.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        archive()
