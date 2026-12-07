# Four-T4 real-MoE 32-token comparison

The Qwen3.5-35B-A3B Q4_K_M fixture ran on four T4 GPUs via localhost RPC with one seeded fixed trajectory (222), prefix 8 and suffix 64. One recurrent layer `[12,13)` moved from the first to the second GPU. Each of two separate model loads used both graph cache switches, held checkpoint confirmation until 32 increment tokens were captured, then inserted a 100 ms artificial pause at position 40 in every mode including fixed. Each load had three rounds with rotating mode order. The first used the original callback capture; the second used packed GPU capture with a prepared source graph. Candidate and replica preparation occurred before the prefix. This is a controlled artificial window, not an actual tool call or Jetson Ethernet run.

Direct, replay and composition committed in every round in both loads. Replay and composition each caught 32 tokens and switched at position 40. Replay and direct reported zero logits difference from fixed; composition in both loads had 64/64 top-1 agreement, relative logits L2 `0.00806630085`, and 1,973,561 values outside the earlier strict elementwise diagnostic. The user permits some numerical and top-1 differences but has not specified a numerical threshold. Only 32 of the 64 output positions follow cutover, and the fixture uses teacher-forced tokens, not free generation.

## From artificial window start to cutover

| Capture configuration | Replay times (ms) | GPU composition times (ms) |
| --- | --- | --- |
| Original callbacks | 34.007, 33.166, 31.833 | 62.278, 5.968, 6.758 |
| Packed plus source prewarm | 31.907, 30.176, 30.137 | 57.951, 4.851, 4.843 |

Work may already have occurred before the window; all modes waited the full artificial 100 ms even after commit. The later two composition rounds reached the switch earlier within the window than replay, while the first was slower. This does not establish lower complete migration work, a user-visible gain, or the cause of the first-round difference.

Recorded replay incremental-function times were 55.122-57.278 ms in the original load and 54.678-54.992 ms in the packed load. GPU composition build plus apply were 110.414, 55.781 and 47.766 ms in the original load, and 109.218, 49.263 and 52.615 ms in the packed load. The timing scopes differ, include backend and synchronization work, and may overlap foreground execution; they are not kernel-only measurements or directly additive to catch-up wall times.

## Foreground steps before the window

Each entry is the median of 32 backend token-step durations for positions 8-39 in one round, in ms/token. The artificial pause at position 40 is excluded. These step durations include decode, scheduling and fixture work, not client network end-to-end latency.

| Capture configuration | Fixed | Replay | GPU composition |
| --- | --- | --- | --- |
| Original callbacks | 31.473, 31.096, 31.413 | 33.177, 33.252, 33.209 | 36.502, 36.599, 36.132 |
| Packed plus source prewarm | 31.466, 29.872, 30.718 | 33.341, 33.284, 32.891 | 35.024, 35.058, 35.826 |

For each round, the 32-step total for composition exceeded replay by 128.974, 130.700 and 110.812 ms with original capture, and by 96.565, 116.597 and 128.170 ms with packed prewarm. These mode runs occurred at different times and cannot attribute the differences entirely to capture or migration. They show no reduction in foreground interference versus replay in this experiment. Position 8 used a reused graph in every group, including packed prewarm.

Composition preparation took 327.841-341.468 ms and reported 22,744,384 bytes of graph buffers in the original load; it took 598.821-697.437 ms and reported 40,999,392 bytes with source prewarm. The difference in graph buffers is about 17.41 MiB, excluding temporary state snapshots and unobserved peaks. Do not infer Jetson memory safety from this T4 experiment.

The result supports a conditional research conclusion: with 32 held tokens and a 100 ms artificial window, the current composition path can leave less remaining work at the window start after its first round, but it consumed more foreground time than replay and has not established an end-to-end win. The two configurations used sequential model loads and one input; no causal claim about the small differences between capture configurations is warranted.

Raw logs and resource samples are in `long32-baseline-seed222-1794489615-1064922/` and `long32-prewarm-seed222-1794489755-1066267/`. Final samples reported 14,913 MiB free on each GPU after the servers were stopped.
