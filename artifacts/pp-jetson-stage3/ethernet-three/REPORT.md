# Three-device GPU migration fixture check

## Scope

The coordinator ran on the laptop. RPC devices were nx1 `192.168.137.13`, nx2 `192.168.137.15`, and laptop `192.168.137.20`; each server used CUDA0 and `NVIDIA_TF32_OVERRIDE=0`. The laptop coordinator disabled its own CUDA device and used RPC for model devices. The first two RPC devices were the migration source and target; the laptop carried another model layer. Communication from the laptop to either Jetson used the local Ethernet addresses, not SSH forwarding.

The model was the 25 MiB synthetic six-layer Qwen3.5 MoE fixture, SHA-256 `f0f16bbccce62bb679ba13a72737df1e35aa84c4b4e88fea903db051c27b827d`. Split weights `3,2,2` produced layers 0-2 on nx1, 3-4 on nx2 and 5 on the laptop. The tested migration interval was the linear layer `[2,3)`. The model loader also assigned the output layer to the laptop. State size was 140,288 bytes and the migrated interval contained no KV cache. The random fixture is not a real model; its logits are known to miss some stale-state errors.

The existing test binary was extended with `--pp-rpc-list` and `--pp-split`, while retaining `--pp-rpc`. A three-T4 local run verified the same layer placement and all four modes, and a separate two-endpoint local run checked the old interface. Invalid duplicate, missing and nonpositive inputs were also rejected. These tests do not establish that a 35B model fits on the three devices.

A separate four-T4 local run and Ethernet runs with nx1, nx2, laptop and nano1 used split weights `3,1,1,2`: layers 0-2, 3, 4 and 5 respectively. Both Ethernet runs switched all three migration modes under the same four-token hold and 500 ms artificial window. Direct transfer and replay state matched byte for byte; GPU composition's recurrent state had relative L2 errors `1.70413678e-7` and `1.62929741e-7` for seeds 41 and 42. After adding a requirement that each RPC GPU carry at least one model layer, the seed 42 run verified the final fixture; an intentionally empty GPU assignment was rejected locally. The nano and both NX devices retained their existing YOLO services. Raw files include `local-four-state.log`, `local-empty-gpu-rejected.log`, `llama-pp-four-ethernet-state.log` and `llama-pp-four-ethernet-final.log`.

## Forced-window state check

Seed 41, prefix 8, suffix 16, four held increment tokens, a 500 ms artificial window, and state-read instrumentation. All three migration modes switched. Direct copy and replay each matched both source state tensors byte for byte at their respective comparison points. In GPU composition the 9,216-byte convolution state matched byte for byte; the 131,072-byte recurrent state had relative L2 error `1.70413678e-7` and maximum absolute error `3.55271368e-15`. GPU composition switched at position 12 after processing four tokens. These diagnostics do not prove real-model numerical correctness and are not performance runs.

## Natural runs

Seeds 41, 42 and 43 each ran once, with prefix 8, suffix 64, no artificial hold or pause, and no state-read instrumentation. Direct copy and replay switched in all three runs; replay switched at position 10 after two catch-up tokens. GPU composition did not switch in any of the three runs. The 64 `gap_us` token intervals in each mode have the following median / P95 in milliseconds:

| Seed | Fixed | Direct | Replay | GPU composition |
| --- | ---: | ---: | ---: | ---: |
| 41 | 8.593 / 9.247 | 8.692 / 13.691 | 7.862 / 8.516 | 22.020 / 25.270 |
| 42 | 7.963 / 8.756 | 7.611 / 13.107 | 6.954 / 7.352 | 22.824 / 25.196 |
| 43 | 7.236 / 8.156 | 8.197 / 13.491 | 8.179 / 9.120 | 22.515 / 24.792 |

All modes ran in fixed order, samples were not paired or randomized, clocks and competing workloads were not controlled, and this is a tiny synthetic model. Thus the observed gaps are end-to-end backend intervals in this fixture, not a precise attribution of migration overhead. The composition group did not switch, so its logits do not validate a post-migration state. `caught_us` for replay was 41.593-44.817 ms; it is elapsed background catch-up, not a foreground pause. Direct `begin_us` was 8.437-9.282 ms; its scope is different from catch-up and from the independent copy microbenchmark.

## Ethernet GPU copy probe

The existing probe copied 98,304 and 2,097,152 bytes between GPU buffers, synchronized the source, and read one byte from each target buffer as a fence. It used three warmups and 20 timed copies, then checked the final result byte for byte. The nx1 and laptop RPC builds were not identical; the directions were run at different times and background load was not controlled.

| Direction | Minimum | Median | P95 | Maximum |
| --- | ---: | ---: | ---: | ---: |
| nx1 to laptop | 22.244 ms | 22.4695 ms | 24.916 ms | 25.232 ms |
| laptop to nx1 | 24.489 ms | 24.9985 ms | 25.688 ms | 26.035 ms |

These are copy-and-fence measurements for synthetic bytes, excluding model execution, state creation, candidate preparation and migration cutover. Minimum is the lowest of 20 observations, not a theoretical lower bound.

## Resource boundary and cleanup

All three temporary RPC listeners were stopped; both Jetson YOLO services remained active. Laptop temporary files under `/tmp/llama-pp-laptop-sm86` contain the compatible build, synthetic model and approximately 829 MiB of CUDA libraries; the transfer archives were removed. The laptop filesystem had approximately 3.3 GiB free after cleanup. These files are temporary and may be cleared by the operating system.

For the real Q3 model, a proposed three-device split of `12.5,14.5,14` would place layers 0-12, 13-27 and 28-39 at approximately 4.925, 5.603 and 4.483 GiB. A proposed four-device split of `12.5,13.5,9,6` would instead assign layers 0-12, 13-26, 27-35 and 36-39 about 4.925, 5.232, 3.360 and 1.494 GiB respectively. These estimates use the loader's 42-position denominator: `n_layer_all=41` plus the output position, even though the fixture does not load the MTP layer. The earlier proposed ratios `13,15,13` and `13,14,9,5` incorrectly assumed a 41-position denominator. In a real Q4 four-T4 load, `13,14,9,5` actually put layers 0-13 on the first GPU and the fixture rejected boundary 14; no migration ran. The adjusted ratios still require direct Q3 verification.

The last device also receives the output layer. Target replicas of layers 11 and 12 add about 0.745 GiB, and all non-layer tensors together account for about 0.592 GiB before their allocation is known. These are proposals based on GGUF tensor sizes, not allocation measurements; they exclude runtime graphs, state, temporary buffers, context and other processes. Boundary 13 meets the current full/recurrent adjacency rule. The four-device proposal leaves more potential headroom on the laptop, but the nano had only about 4.4 GiB available after the small-model check. No real Q3 multi-device launch was performed.

An additional read of the Q3 file's metadata and tensor offsets on nx1 found non-layer entries `output.weight` 397.852 MiB, `output_norm.weight` 0.008 MiB, and `token_embd.weight` 208.398 MiB, including file alignment. With the proposed split, the output tensors are expected on the last device and token embedding on the coordinator CPU according to the model loader, but the loaded device buffers and runtime peak still require direct verification. Only metadata and offsets were read, not the model weights.

The 35B Q3 file is on nx1. The laptop coordinator has only about 3.3 GiB of filesystem space. A temporary, locally extracted Ubuntu `sshfs` package provided a read-only Ethernet mount of the nx1 directory without installing a system package. The laptop could stat the 17,165,606,720-byte file and read its `GGUF` header using both a regular read and a 4 KiB read-only memory mapping. The mount was then removed. This verifies only small-file-access operations; it does not validate complete model loading, access performance, or peak memory. The model loader's actual memory use and the RPC servers' peak allocations must be assessed before deciding whether a full run is safe.

The previous two-Jetson 35B launch caused global memory exhaustion and its repeat was rejected by automatic approval review. A safe multi-device real-model experiment still needs a concrete per-device memory and peak-allocation assessment; the results here do not override that rejection. Real-model precision and a fair comparison under natural performance changes remain outstanding.
