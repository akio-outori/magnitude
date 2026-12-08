# akio-outori/magnitude: Strix Halo fork

This fork runs Magnitude's inference engine on an AMD Strix Halo APU (Framework Desktop, Ryzen AI
Max+ 395, Radeon 8060S on RADV/Vulkan, 64 GiB BIOS carve-out of 128 GiB, models streamed from an
SN850X under LUKS + btrfs). Upstream's released engine does not load these models on this machine at
all; the stock baseline below is the minimum set of fixes that loads them (`8aacd2398`, fork PRs
#1-#3, plus the tuning-point fix and u32 graph ids).

Changes land here as PRs into `main`, merged with a merge commit. Nothing is sent upstream.

## Performance vs the stock baseline

Fork `main` at `07164565e` (PR #14), engine settings `MAGNITUDE_DECODE_PLAIN=1` and jemalloc
(`LD_PRELOAD`). Measured 2026-12-07 with `bench/tokbench.sh` (open-stack): a cold request after
load, then three short requests (30-60-token prompt, 512 tokens out; median), then one uncached
~6-7K-token prompt. The baseline is the 2026-11-29 stock-vs-ours comparison on the same machine.

| | GLM-5.3 Flash IQ3, stock | GLM, fork | DeepSeek V4.1 Flash IQ2_XXS, stock | DeepSeek, fork | Qwen3.8 Flash Next IQ3_S, fork |
|---|---|---|---|---|---|
| first request, includes load | 342 s | 44 s | 154 s | 68 s | 33 s |
| warm short TTFT | 18.9 s | 3.8 s | 14.9 s | 5.3 s | 0.6 s |
| steady decode, short | 176-398 ms/token | 92 ms/token (10.8 tok/s) | 91-113 ms/token | 93 ms/token (10.8 tok/s) | 35 ms/token (28.7 tok/s) |
| token gap p50 / p90 | 376 / 415 ms (20K) | 91 / 109 ms | n/a | 91 / 114 ms | 34 / 35 ms |
| prefill, ~6-7K prompt | n/a | 121 tok/s | n/a | 115 tok/s | 477 tok/s |
| decode at ~6-7K context | n/a | 10.2 tok/s | n/a | 8.6 tok/s | 27.6 tok/s |

- GLM: load 7.8x faster, steady decode 2-4x faster (stock degrades once its bank fills; the fork
  holds ~92 ms a token).
- DeepSeek: load 2.3x faster, warm pause 2.8x shorter, decode level with stock (its bank holds most
  of its experts, so stock never hits GLM's full-bank collapse).
- Qwen: not measured on the stock baseline.
- "n/a": the 11-29 baseline did not measure it. Its long request was ~20-24K tokens, not ~6-7K, so
  long-context figures are not compared.

### Agent workload: prefix reuse (PR #14)

A 10-turn agent session on GLM (each turn re-sends the growing history). Before PR #14 every turn
re-prefilled from zero; now each turn resumes from the previous turn's prompt.

| context | cached before | TTFT before (#13) | cached now | TTFT now |
|---|---|---|---|---|
| ~4.5K | 0 | 57 s | 939 | 34 s |
| ~16K | 0 | 154 s | 9.4K | 57 s |
| ~21K | 0 | 185 s | 15.8K | 47 s |
| ~44K (turn 10) | n/a | n/a | 40.8K | 36 s |

An identical 3K-token prompt repeated: 3030 of 3031 tokens cached, TTFT 0.14 s (28 s before).

### Known issues

- Fixed in #16: DeepSeek's worker hung on its first decode step on 7 of 8 cold loads on `07164565e`
  (device parked on a host scratch answer; watchdog abort, `worker lost`). The step's own seeds sat in
  records its lease waited to claim. See #16 for the cause; 5 of 5 cold loads serve after it.
- Six Vulkan unit tests (`owner::claim_tests` x5, `a_group_opens_with_one_place_where_nothing_yields`)
  fail on this host on `main` before and after #14, ~33 MB short of device memory.

## What the fork changes

| PR | change |
|---|---|
| #1 | step launch rows down until the workspace arena fits one allocation |
| #2 | count an amdgpu APU's BIOS carve-out on Linux |
| #3 | leave host RAM to other applications beside the expert bank |
| #4 | leave a lease's records to the drive where the host copies them slower |
| #5 | `MAGNITUDE_DECODE_PLAIN` holds decode passes plain |
| #6 | dequantize imported weights in row bands on every thread |
| #7 | (diagnostic) per-request read timeline under `MAGNITUDE_TIMELINE` |
| #8 | set a bank's words with one release fence |
| #9 | hold the longest tuning point to the objective's context |
| #10 | index graphed layouts with u32, not u16 (DeepSeek loads) |
| #11 | price the load inside one planning session |
| #12 | remove frequency read-ahead (carryover) from the drive path |
| #13 | unified-device memory reclaim, bank-pressure wrap, carve-out reserve |
| #14 | GLM prefix cache reuse: debt settle, prefix and bank valuation |
| #16 | seeds never take lent records their own step's lease may claim (DeepSeek first-decode hang) |
