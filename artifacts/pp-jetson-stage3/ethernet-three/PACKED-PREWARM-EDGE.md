# Three-device Ethernet GPU packed capture check

The laptop coordinated CUDA RPC devices on nx1 `192.168.137.13`, nx2 `192.168.137.15` and the laptop `192.168.137.20`. The model was the existing 25 MiB random six-layer Qwen3.5 MoE fixture, with split `3,2,2`; one 140,288-byte recurrent layer `[2,3)` migrated from nx1 to nx2. All three servers exposed CUDA0, disabled TF32 and enabled RPC graph caching. The coordinator enabled callback graph reuse, GPU composition, packed capture, single-buffer writes and source-graph prewarming. This is a synthetic model and not a real 35B comparison.

The laptop coordinator and its two llama shared libraries were built for CUDA architecture 8.6 from the current worktree and placed in `/tmp/llama-pp-packed-v1`; GPU RPC servers used the previously deployed builds. The coordinator executable SHA-256 was `334a1ef15709c521df2b95e718b371e9b6c9088a976a7b4ae84f6af7ec61817d`, and `libllama.so.0.3.0` was `5312bc6c009b05e02bb45f34816203d5975bfcdd6e22b0813cb9bcd728b05134`. The different endpoint binaries are part of this specific experiment.

## Controlled state diagnostic

Seed 41, prefix 8, suffix 16, four held increment tokens and a 500 ms artificial pause, with per-component comparison and state-read instrumentation. Direct, replay and GPU composition committed. At positions 8-11 the packed K, V, gate, beta and convolution values matched the original reads byte for byte. The packed output passed the source-GPU location check and the source graph reused on the first migrating token. At cutover, replay's convolution and recurrent states were byte-equal; composition's convolution state was byte-equal and its recurrent state had relative L2 `1.70413678e-7`. The 16 fixed-trajectory top-1 tokens matched. These diagnostics synchronize and are not performance measurements; this fixture is insensitive to some incorrect states.

## Natural runs

Seeds 41 and 42 each had one model load and four rotating-order rounds, prefix 8 and suffix 64, without artificial hold, pause, or state comparison. Direct and replay committed in all eight rounds. Replay caught 2-4 tokens and its begin-to-commit wall time was 30.825-46.746 ms; this includes potentially overlapped work and is not the foreground pause. Direct `begin_us` was 8.058-9.047 ms; this fixture call includes more than a raw state copy and its 140,288-byte state differs from the independent 2,195,456-byte direct-copy probe.

GPU composition committed in zero of eight rounds. Each round recorded 64 captured tokens and 63 processed replay tokens. Its 64/64 top-1 agreement was therefore on the original placement and does not validate post-migration state. The table reports per-round medians of backend token-step `gap_us`, in milliseconds; these include decode and fixture scheduling, not client network latency.

| Seed | Fixed, four medians | Replay, four medians | GPU composition, four medians |
| ---: | --- | --- | --- |
| 41 | 8.518, 7.575, 7.617, 7.503 | 6.984, 7.247, 6.915, 7.092 | 14.420, 13.976, 13.939, 14.050 |
| 42 | 8.408, 7.921, 7.633, 7.857 | 6.935, 7.697, 7.861, 6.907 | 14.042, 13.703, 13.541, 12.747 |

For seed 41, the median within each round of same-position composition-minus-fixed gaps was 5.928, 6.220, 6.237 and 6.561 ms. The earlier separate original-callback run with both client cache switches enabled recorded 9.623, 12.216, 11.071 and 11.162 ms. The new coordinator binary, sequential execution and uncontrolled device/network activity mean these are not a randomized or fully isolated performance comparison. The lower observed differences are a useful indication, not proof that packing alone caused an improvement; neither configuration achieved natural composition cutover in these trials.

The temporary RPC listeners were stopped, both Jetson YOLO services remained active, and the temporary deployment archive was removed. Logs: `pp-edge-packed-state41.log`, `pp-edge-packed-natural-41.log`, `pp-edge-packed-natural-42.log`; previous callback control and its scope are in `CALLBACK-CACHE-CHECK.md`. The 35B model was not loaded on Jetsons; prior memory exhaustion and the unverified GPU allocation limit still make that a separate safety problem.
