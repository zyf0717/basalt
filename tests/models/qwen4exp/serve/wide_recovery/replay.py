"""Replay Basalt's Qwen4 fixtures in one persistent process. See README.md."""
import argparse
import csv
import ctypes as c
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time


class Pressure:
    """The test process owns the CUDA allocations. Initialize its context before sizing the engine."""

    def __init__(self):
        if os.name == "nt":
            self.cuda = c.WinDLL("nvcuda.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
            try:
                nv = c.WinDLL("nvml.dll", winmode=0x800)
            except FileNotFoundError:
                nv = c.WinDLL(str(Path(os.environ["ProgramFiles"]) / "NVIDIA Corporation/NVSMI/nvml.dll"))
        else:
            self.cuda = c.CDLL("libcuda.so.1")
            nv = c.CDLL("libnvidia-ml.so.1")
        self.buffers = []
        self.held = 0
        device, ctx = c.c_int(), c.c_void_p()
        self.call(self.cuda.cuInit, 0)
        self.call(self.cuda.cuDeviceGet, c.byref(device), 0)
        self.call(self.cuda.cuDevicePrimaryCtxRetain, c.byref(ctx), device)
        self.call(self.cuda.cuCtxSetCurrent, ctx)
        bus = c.create_string_buffer(32)
        self.call(self.cuda.cuDeviceGetPCIBusId, bus, len(bus), device)
        self.gpu = c.c_void_p()
        self.call(nv.nvmlInit_v2)
        self.call(nv.nvmlDeviceGetHandleByPciBusId_v2, bus, c.byref(self.gpu))
        self.memory = nv.nvmlDeviceGetMemoryInfo
        self.add(2)
        self.release()

    @staticmethod
    def call(fn, *args):
        result = fn(*args)
        if result:
            raise RuntimeError(f"{fn.__name__} returned {result}")

    def free(self):
        info = (c.c_uint64 * 3)()
        self.call(self.memory, self.gpu, c.byref(info))
        return info[1] / (1 << 20)

    def add(self, mib):
        ptr = c.c_uint64()
        size = c.c_size_t(mib << 20)
        self.call(self.cuda.cuMemAlloc_v2, c.byref(ptr), size)
        self.buffers.append(ptr)
        self.call(self.cuda.cuMemsetD8_v2, ptr, 0x5a, size)
        self.call(self.cuda.cuCtxSynchronize)
        self.held += mib

    def release(self):
        while self.buffers:
            self.call(self.cuda.cuMemFree_v2, self.buffers.pop())
        self.held = 0


def run(a):
    out = a.out.resolve()
    out.mkdir(parents=True)
    source = (a.root / "src/program/bench_common.hpp").read_text(encoding="utf-8")
    schema = "".join(re.findall(r'R"\((.*)\)"', source.split("kConvGrammar =")[1].split(";\n")[0]))
    json.loads(schema)
    tasks = ["conv", "struct", "prose", "grammar"]
    if a.case != "greedy":
        tasks = ["conv", "struct", "return"]
    if a.case in ("repeat", "oom7", "oom7-adaptive"):
        tasks += ["struct2", "return2"]
    amount = {"steady": 64, "staged": 64, "heavy": 256, "custom": 64, "adaptive": 64,
              "soak": 256, "fresh": 64, "reread": 64}.get(a.case)
    pressure = Pressure() if amount else None
    if pressure:
        tasks = ["conv"]
        for n in range(1, 8 if a.case == "soak" else 2):
            tasks.extend([f"struct{n}", f"held{n}"])
        tasks += ["recovery"]
        if a.case == "fresh":
            tasks += ["short"]
        if a.case == "reread":
            tasks += ["separator"]
        tasks += ["final"]
    adaptive = a.case in ("adaptive", "default", "oom7-adaptive")
    args = [str(a.root.resolve() / "bin" / ("basalt.exe" if os.name == "nt" else "basalt")),
            "--serve", "--model", str(a.model.resolve()), "--spec", str(a.spec), "--kv", "int8",
            "--max-context", "66661", "--expert-cache", a.cache, "--pool-workers", "23",
            "--grammar", "on", "--gpu", "0", "--draft-log", str(out / "draft.log")]
    if not adaptive:
        args += ["--adapt-every", "0"]
    if a.case == "custom":
        args += ["--vram-reserve-mib", "768"]
    if a.case == "fresh":
        args += ["--prompt-cache", "0"]
    if a.case not in ("mixed", "greedy", "default"):
        fault = {"oom1": 1, "oom7": 7, "oom7-adaptive": 7, "access": 99}.get(a.case)
        args += ["--exp", "series_check=1" + (f",series_oom={fault}" if fault else "")]
    (out / "command.json").write_text(json.dumps(args, indent=2), encoding="utf-8")
    start = time.monotonic()
    stage = "load"
    stop = threading.Event()

    def sample():
        with (out / "memory.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["seconds", "stage", "held_MiB", "free_MiB"])
            while not stop.is_set():
                writer.writerow([round(time.monotonic() - start, 6), stage, pressure.held, pressure.free()])
                stop.wait(.005)

    with (out / "engine.log").open("w", encoding="utf-8", buffering=1) as err, \
            (out / "protocol.log").open("w", encoding="utf-8") as log, \
            (out / "stdin.txt").open("w") as sent, (out / "events.log").open("w", buffering=1) as events:
        proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, encoding="utf-8", errors="replace", bufsize=1, cwd=a.root)

        def note(msg):
            mem = f"held={pressure.held} free={pressure.free():.2f} " if pressure else ""
            print(f"{time.monotonic()-start:.6f} {stage} {mem}{msg}", file=events)

        def watch():
            for line in proc.stderr:
                err.write(line)
                if re.search(r"series |cache is whole|cache \d+ ->|ordinary verifier|VRAM reserve:", line):
                    note(line.strip())

        def send(msg):
            print(msg, file=sent, flush=True)
            print(msg, file=proc.stdin, flush=True)

        def read():
            line = proc.stdout.readline()
            if not line or line.startswith("ERR"):
                raise RuntimeError(line or f"Engine exited, see {out / 'engine.log'}")
            if not line.startswith(("T ", "BT ")):
                log.write(line)
            return line.split()

        threads = [threading.Thread(target=watch)]
        if pressure:
            threads.append(threading.Thread(target=sample))
        for th in threads:
            th.start()
        watchdog = threading.Timer(900, proc.kill)
        watchdog.start()
        try:
            note(f"parent={os.getpid()} engine={proc.pid}")
            while read()[0] != "READY":
                pass
            batch = a.case != "greedy"
            for i, stage in enumerate(tasks, 1):
                if pressure and stage == "struct1":
                    note("allocating")
                    pressure.add(amount)
                    time.sleep(.75)
                    note("allocated")
                if stage == "recovery":
                    note("releasing")
                    pressure.release()
                    note("released")
                    time.sleep(1.65)
                if stage == "final" and a.case == "reread":
                    send("CACHE CLEAR")
                    while read()[0] != "CACHE":
                        pass
                array = stage.startswith("struct")
                fixture = "struct" if array else "prose" if stage in ("prose", "separator") else "conv"
                ids = (a.root / f"data/bench/{fixture}.ids").read_text().strip()
                limit = 8192 if array else 2048 if stage == "grammar" else 1200
                if stage == "separator":
                    ids, limit = ids.split(",", 1)[1], 8
                if a.case == "fresh" and stage in ("short", "final"):
                    limit = 512
                constraint = " grammar=" + schema if stage == "grammar" else ""
                temp = .6 if (a.case == "mixed" or adaptive) and not array else 0
                verb = "BGEN 0" if batch else "GEN"
                note("sending")
                t0 = time.monotonic()
                send(f"{verb} {limit} temperature={temp:.17g} top_p=0.95 top_k=20 seed=1{constraint} {ids}")
                output = []
                while (line := read())[0] != ("BDONE" if batch else "DONE"):
                    if line[0] == "BT":
                        output.extend(map(int, line[2:]))
                    elif line[0] == "T":
                        output.append(int(line[1]))
                    if (pressure and amount == 64 and a.case != "steady" and pressure.held == 64
                            and array and len(output) >= 4800):
                        note("adding 80 MiB")
                        pressure.add(80)
                        note("added")
                elapsed = time.monotonic() - t0
                print("WALL", stage, elapsed, file=log, flush=True)
                (out / f"{stage}.ids").write_text(",".join(map(str, output)) + "\n")
                if not output or len(output) != int(line[2 if batch else 1]):
                    raise RuntimeError(f"{stage}: {len(output)} IDs vs {line}")
                note(f"finished {len(output)}")
                print(out.name, stage, len(output), round(elapsed, 3), flush=True)
                if pressure:
                    deadline = time.monotonic() + 30
                    while len(re.findall(r"series (?:idle|returned):", (out / "engine.log").read_text(encoding="utf-8"))) < i:
                        if time.monotonic() > deadline:
                            raise RuntimeError(f"No series boundary after {stage}")
                        time.sleep(.02)
                    time.sleep(1 if pressure.held else .25)
            send("QUIT")
            if proc.wait(timeout=120):
                raise RuntimeError("Nonzero engine exit")
        finally:
            watchdog.cancel()
            stop.set()
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            for th in threads:
                th.join()
            if pressure:
                pressure.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("case", choices="greedy mixed repeat default oom1 oom7 oom7-adaptive access steady staged heavy custom adaptive soak fresh reread".split())
    parser.add_argument("spec", type=int, choices=(8, 16, 24, 32))
    parser.add_argument("cache", nargs="?", default="auto")
    run(parser.parse_args())
