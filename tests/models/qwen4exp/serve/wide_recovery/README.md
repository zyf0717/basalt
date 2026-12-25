# Reproduce Qwen4 wide verification and cache recovery on Windows

Use this manual test with **one discrete Blackwell GPU** and the existing single-file `Qwen4-35B-A3B-NVFP4.basalt` pack with DFlash 2 and MTP. The comparison targets the previous Windows setup with an RTX 5060 Ti 16 GB and its existing 180 W limit. Record the actual card and limit. Leave drivers, power settings and the installed application unchanged.

## Run from PowerShell

Use Git, 64-bit Python 3.12–3.14, uv, CMake 3.30+, Visual Studio with Desktop development with C++ (MSVC 19.44+), and CUDA Toolkit 13.x with Visual Studio integration. Check that `nvidia-smi`, `cmake`, `ctest`, `uv` and the cuBLAS 13 DLLs are on PATH. See [Windows build notes](https://github.com/zyf0717/basalt/blob/9ee8dadd1cf8c83d2447327b2574dd8c9538d4f7/docs/platforms.md#building-on-windows). Use short paths with space for four Release worktrees. Use a full clone so all comparison commits are available.

```powershell
git clone -c core.autocrlf=false --single-branch --branch perf/qwen4-wide-recovery-prototype https://github.com/zyf0717/basalt.git basalt-wide
Set-Location .\basalt-wide
$Model = 'D:\models\Qwen4-35B-A3B-NVFP4.basalt'
$Run = "D:\qw-$(Get-Date -Format yyyyMMdd-HHmmss)"
$Tests = '.\tests\models\qwen4exp\serve\wide_recovery'
nvidia-smi --query-gpu=name,memory.free,power.limit --format=csv
py -3.12 "$Tests\matrix.py" "$Model" "$Run"
```

Adjust the model and output drive. Use a **new directory outside the checkout**. If using the portable kit, set `$Tests` to the extracted folder containing `matrix.py`. The current directory must still be the Git checkout. The script loads GPU 0, uses 23 pool workers and assumes the 6,400-slot fixed control fits. Confirm the device and available RAM before starting. Pause an idle inference service and close other GPU workloads for the run. Restore the service afterwards, including on failure. The tests never stop services or change their settings.

The script creates detached worktrees in `$Run`, builds with the same Release preset, records raw evidence and writes **`$Run\Qwen4-Windows-results.zip`**. No upload occurs. The ZIP contains commands, paths and local build logs. Review it before sharing publicly. It excludes the model, executables, virtual environments, source checkouts and service configuration.

## What runs

| Tree | Commit | Purpose |
|---|---|---|
| A | `e3263458` | Upstream base of this work |
| S | `528ccf90` | Previous implementation with static verifier storage and first-use graph capture |
| B | `9ee8dadd` | Clean recovery prototype, including rollback and reserve fixes |
| F | `9ee8dadd` plus [oom.patch](oom.patch) | Disposable build for simulated driver OOM responses only |

The pinned commits are in [matrix.py](matrix.py). F alone has a source diff. Keep F out of performance comparisons. The model and profile hashes and all run commands are recorded. The Linux reference model SHA-256 is `09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0`. Record any difference before comparing platforms.

1. **Build and plan.** Run CPU CTest on A, S and B and the GPU elastic-array test on B. Check that the GPU test actually ran. The CPU suite covers window limits, MTP/DMTP/DFlash selection, late allocation sizes, paged memory arithmetic and cache refill. Compare automatic plans at 8, 16, 24 and 32 on all three, plus explicit DFlash 2 and MTP plans on B. This pack has no DMTP weights. DMTP selection here is covered by the unit tests. Compare startup slots and bytes with observed placement. Record any estimates that disagree with runtime.
2. **Benchmark.** At each of 32, 16 and 24, run four fresh processes in A B B A order for each policy, built-in warm-up, seed 1, one repetition. Automatic placement requests the same width on A and B. The fixed control pins both at 6,400 experts with A requesting 8. It isolates verification at matched placement and bypasses automatic sizing. Use int8 KV, 66,661 context, one slot, adaptation off. Require zero SSD spill and save real placement. Run separate greedy replays of all four fixtures with the original grammar and token limits. Include an automatic eight-row control.
3. **Mixed requests.** Compare A B B A and S B B S at automatic 32. Each leg keeps one process alive for conversation at temperature 0.6, greedy repeated JSON and the same conversation. Include the wall time of all three requests to count capture and cleanup. The five-request `repeat` replay is greedy throughout, checks refill bytes on B and runs A at eight with B's measured starting slot count. `default` leaves adaptive swaps enabled.
4. **Failures.** F injects CUDA out-of-memory at the first allocation, the seventh allocation or access setup after all new pages were mapped. The seventh-allocation cases retry in the same process, once with adaptation enabled. The patch arms only inside the first wide grow and records how many bytes were actually unmapped. No debugger offsets are needed.
5. **Pressure.** A separate CUDA context in the Python parent allocates and touches VRAM after the baseline conversation. The context exists before engine sizing, so compare each run against its own baseline. Hold 64 MiB, step from 64 to 144 MiB at 4,800 JSON tokens or hold 256 MiB. Include a 768 MiB reserve, adaptive swaps and seven consecutive pairs at 256 MiB. After release wait 1.65 seconds and send follow-ups. `fresh` disables prompt caching and ends with two short requests. `reread` parks the prior conversation and clears the temporary engine's RAM fixture before rereading the prompt. These runs enable byte checks and are for correctness.

## Review the results

- **Path activation.** Use the second field of each `W` record in `draft.log`. The `R` header and ordinary `spec=8` alone do not identify wide use. Expect the repeated JSON array to generate 7,230 tokens and reach the requested width on B. Check that the other standard fixtures remain at eight or fewer. If no wide proposal runs, report missing coverage. Check the flags, DFlash selection, spill, memory and VMM support.
- **Recovery.** Look for `series before`, `series wide` and `series returned` in order. On the next ordinary conversation expect starting verifier backing, original capacity, zero outstanding evictions, `gpu_match=1`, no byte mismatches and the starting map with adaptation disabled. Require positive `series checked N/N` counts when slots were refilled. With adaptation, distinguish mapped capacity from temporarily unpublished swaps. Do not require a fixed map or a particular Linux slot count.
- **Rollback.** Require one `series test: inject`, one rollback and the ordinary-verifier warning. The failed JSON must finish at eight rows or fewer with no wide graph. Check zero, partial and full unmapping respectively. Linux observed 0, 48 and 102 MiB. Sizes can differ with allocation granularity. The retry must reach 32 and recover again. Check the state after subsequent KV growth as well as immediately after rollback.
- **Reserve.** Read the actual reserve from the log (normally 700 MiB here). Confirm a real free-memory change at allocation and release in `events.log` and `memory.csv`. WDDM can page unused allocations. Flag a run without measurable pressure as inconclusive. Compare physical NVML free memory against the reserve at wide backing and request boundaries. Report any dip, its duration, whether external allocation caused it and the minimum after rebalancing. The engine's free field can also reflect a smaller WDDM process budget. Review both readings. A release while idle need not trigger work. Check full capacity on the next admission and again on the final request. Separate later KV cuts from missing verifier refills.
- **Identity and timing.** Require exact greedy IDs at fixed placement. Report automatic differences with the first differing zero-based index, placement and prompt reuse. Compare `reread` with its own first conversation. Show A1/B1/B2/A2, means and percentage change for tokens/s, ms/window and passes/s, plus tokens, windows, accepted drafts, GPU limit and initial slots. Keep startup placement differences visible. Do not infer a speedup solely from different replies. No fixed speedup threshold applies.

## Return the evidence

Return the ZIP and its printed SHA-256, plus a short verdict for each group above. Include a table for conversation, JSON and return, and another for reserve, minimum free, slots before/during/after, outstanding evictions, checked blobs and refill latency. Mark failures, skipped tests, missing coverage and surprising values explicitly. Keep raw legs in order even when results differ.

```powershell
Get-FileHash "$Run\Qwen4-Windows-results.zip" -Algorithm SHA256
Get-ChildItem "$Run\evidence" -Filter '*.txt'
Import-Csv "$Run\evidence\identity.csv" | Format-Table
Import-Csv "$Run\evidence\requests.csv" | Where-Object leg -Match 'bench-auto-32|mixed-|oom7|soak' | Format-Table
```

`COMPLETE.txt` records collection completion only. Read `REVIEW.txt` if present and perform the manual checks above. `INCOMPLETE.txt` records an exception with partial evidence. Include that ZIP if blocked. The archive also contains `MANIFEST.sha256`, `order.jsonl`, `recovery.log`, per-leg engine and draft logs, model plans, raw IDs and GPU telemetry. The archive is checked for ZIP errors before the hash is printed.
