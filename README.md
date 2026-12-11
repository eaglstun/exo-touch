# ExoTouch: an iPad in the ring

**Can an iPad Pro join an MLX distributed ring with a Mac and run part of a model?**

Yes! It can. And it doesn't embarrass itself.

The trick is that mlx-swift 0.33.0 pins MLX v0.32.4, the same commit exo runs, so the
iPad and the Mac speak one ring protocol. After that, the iPad is just another rank
with a very nice screen.

![The ExoTouch stats panel on an iPad Pro M5: Nemotron-3-Nano-30B, 26 of its 52 layers on the iPad, decoding at 60 tok/s](docs/stage-panel.png)

_Behold! Half of Nemotron-3-Nano-30B (26 of 52 layers, 8.34 GB of weights) running on an
iPad Pro M5 as exo's remote stage, at 60 tok/s over USB-C. The other half is on the Mac.
The panel on the left is [the stats panel](#the-stats-panel)._

> ☞ **The short version.** Over a USB-C cable the iPad does a round trip in 0.29 ms at
> 858 MB/s. It runs half of Llama-3.2-1B and gives back the same greedy tokens as the
> Mac running the whole model alone. It also serves exo's remote stage protocol, and
> exo's own tests pass against it. It holds its own on a video DiT block too, for about
> 20 seconds, until it gets warm and slows down. (Relatable.)

## What's in the box

Each experiment is one `mac/*.sh` script and one `SPIKE_MODE` on the iPad.

| #                                        | Experiment                        | Run it                   | Verdict                                           |
| ---------------------------------------- | --------------------------------- | ------------------------ | ------------------------------------------------- |
| [1](#1-ring-check)                       | Ring check                        | `mac/run_spike.sh`       | 0.29 ms round trip, 858 MB/s over USB-C           |
| [2](#2-llama-32-1b-split-in-half)        | Llama-3.2-1B split in half        | `mac/run_llama.sh`       | Identical tokens; 168 tok/s split vs 400 alone    |
| [2b](#2b-exos-remote-stage)              | exo's remote stage                | `mac/run_stage.sh`       | exo's tests pass on 5 models; ~120 tok/s Llama-1B |
| [3](#3-a-synthetic-dit-block)            | Synthetic DiT block (LingBot)     | `mac/run_dit_bench.sh`   | M5 GEMMs at 10.7-13.6 TFLOPS, near an M4 Max      |
| [4](#4-the-real-dit-block)               | The real DiT block                | `mac/run_dit_block.sh`   | 92% of the Mac's speed, in a burst                |
| [5](#5-lingbots-dit-shared-with-the-mac) | LingBot's DiT shared with the Mac | `mac/run_split_stage.sh` | 1.26x faster chunks, capped by throttling         |

Scripts 1 and 2 take optional `[mac_ip ipad_ip]` arguments.

## Getting it onto the iPad

You'll need Xcode, [XcodeGen](https://github.com/yonaskolb/XcodeGen), an iPad Pro on a
USB-C cable, and your own Apple Developer team ID (Xcode > Settings > Accounts, or the
Membership page at developer.apple.com).

```sh
mac/vendor_mlx_swift.sh            # once per checkout: fetches the patched MLX (see below)
xcodegen generate

export SPIKE_DEVICE=<ipad udid>    # from `xcrun devicectl list devices`; every mac/*.sh reads it

xcodebuild -project ExoTouch.xcodeproj -scheme ExoTouch -configuration Release \
  -destination "id=$SPIKE_DEVICE" -derivedDataPath build -allowProvisioningUpdates build \
  DEVELOPMENT_TEAM=<your team id>

xcrun devicectl device install app --device "$SPIKE_DEVICE" \
  build/Build/Products/Release-iphoneos/ExoTouch.app
```

**Not on the original team?** A bundle ID belongs to one team, so pick your own. Add
`PRODUCT_BUNDLE_IDENTIFIER=<your.prefix>.ExoTouch` to the `xcodebuild` line, and
`export SPIKE_BUNDLE_ID=<your.prefix>.ExoTouch` for the `mac/*.sh` scripts.

**Tap Allow.** On the first run iOS asks for Local Network access. Until you tap Allow,
every ring attempt fails with `Couldn't connect (error: 60)`. That error is iOS being
cautious, not the code being broken.

**Benchmark Release builds only.** Debug compiles MLX at -O0, so it measures how patient
you are more than how fast the iPad is.

### The stats panel

In stage mode (2b) and split mode (5), a panel sits beside the log: the left third of the
screen in landscape, the bottom third in portrait (see the screenshot at the top). It
shows:

- the model and its layers
- decode tok/s (or pass time)
- link MB/s each way
- K/V cache size and how many tokens it holds
- the app's memory against its iPadOS limit

The servers write counters to `Stats` (`Sources/Stats.swift`). The panel
(`Sources/StatsPanel.swift`) copies them twice a second and works out rates and a minute
of history.

☞ If the name says "Llama" for a model that isn't Llama: exo sends `config.json`, which
names the architecture, not the checkpoint. The panel shows the real name only when the
config carries `exo_model_id`, `model_id` or `_name_or_path`.

---

## 1. Ring check

`mac/run_spike.sh [mac_ip ipad_ip]`

Join, allSum, an fp16 hop doubled on the iPad's GPU, decode round trips, and bandwidth.

| link  | round trip | bandwidth |
| ----- | ---------- | --------- |
| USB-C | 0.29 ms    | 858 MB/s  |
| Wi-Fi | 8.6 ms     | 48 MB/s   |

Use the cable.

## 2. Llama-3.2-1B, split in half

`mac/run_llama.sh [mac_ip ipad_ip]`

The Mac runs the embedding, layers 0-7 and sampling. The iPad runs layers 8-15
(`Sources/LlamaShard.swift`). First, cut the iPad's half and send it over:

```sh
../exo/.venv/bin/python mac/make_shard.py 8 build/ipad_shard.safetensors
xcrun devicectl device copy to --device "$SPIKE_DEVICE" --domain-type appDataContainer \
  --domain-identifier "${SPIKE_BUNDLE_ID:-com.eaglstun.ExoTouch}" \
  --source build/ipad_shard.safetensors --destination Documents/ipad_shard.safetensors
mac/run_llama.sh
```

- **Correctness:** greedy tokens are identical to the Mac running the whole model alone.
- **Speed:** 168 tok/s split vs 400 tok/s on the Mac alone. A 1B model is small enough
  that the Mac doesn't need help; this one is the proof that the pieces fit together.

## 2b. exo's remote stage

`mac/run_stage.sh`

`Sources/RemoteStageServer.swift` (`SPIKE_MODE=stage`, port 5560) speaks the remote
stage protocol of the exo fork (`src/exo/worker/engines/mlx/remote_stage/`). An exo node
hands a range of its layers to the iPad, which runs them with their caches
(`Sources/LlamaShard.swift`, `Sources/NemotronH.swift`, `Sources/LinearAttention.swift`).

**What it runs:** Llama, Qwen3, Qwen3 MoE, Qwen3.5 (linear attention, MoE) and Nemotron-H
layers, 4- and 8-bit affine-quantized or unquantized (bf16: plain matmuls where a layer
has no scales).

**Proof:** exo's own tests run against it.

```sh
mac/run_stage.sh
cd ../exo && EXO_REMOTE_STAGE=<ipad address>:5560 .venv/bin/python -m pytest \
  src/exo/worker/engines/mlx/remote_stage/tests/test_remote_stage.py -m ""
```

They pass for Llama-3.2-1B, Qwen3-0.6B, Qwen3.5-2B-8bit, Qwen3.5-0.8B-bf16 and
Nemotron-Nano-9B. That's 15 tests: generation token for token against the whole model, a
batch, and the stage's output against the model's own layers.

### Keeping the GPU warm

Between one decode forward and the next, the node runs its own layers for ~5-10 ms. An
idle iPad GPU takes that as a cue to nap and clocks down. So for 250 ms after each
forward the stage keeps it busy with throwaway matmuls until the next frame arrives,
then goes quiet. (`STAGE_KEEP_WARM=0` turns this off, if you like naps.)

Decode through exo's generator, stage on the USB link:

| model (layers on the iPad)           | warm       | idle      | gain  |
| ------------------------------------ | ---------- | --------- | ----- |
| Llama-3.2-1B-Instruct-4bit (8-16)    | ~120 tok/s | ~76 tok/s | 1.57x |
| Nemotron-3-Nano-30B-A3B-4bit (40-48) | ~80 tok/s  | ~55 tok/s | 1.43x |

A forward's GPU time on the iPad is 2.7 ms warm and ~7 ms idle. `STAGE_TIMING=1` logs
build, eval and copy every 100 decode forwards.

Decode is light enough not to throttle, unlike the DiT split in section 5: 96 s of
back-to-back requests held ~79 tok/s on Nemotron-30B.

## 3. A synthetic DiT block

`mac/run_dit_bench.sh`

`SPIKE_MODE=dit` times one Wan 2.1 1.3B DiT block at the shapes of a FastFrames-LingBot
demo chunk: 4 latent frames of queries against an 18-frame KV cache, BF16
(`Sources/DiTBench.swift`). The Mac runs the same shapes with
`scripts/bench_dit_block.py` in fastframes (branch `ipad-dit-bench`).

| per block                       | iPad Pro 11" M5, MLX | M4 Max, PyTorch MPS (the demo today) | M4 Max, MLX |
| ------------------------------- | -------------------- | ------------------------------------ | ----------- |
| 832x464 (6,032 x 27,144 tokens) | 160.4 ms             | 174.8 ms                             | 124.4 ms    |
| 576x320                         | 50.2 ms              | 39.5 ms                              | 39.2 ms     |
| 416x240                         | 22.9 ms              | 17.7 ms                              | 17.7 ms     |

- **Compute is close.** The M5's GEMMs run at 10.7-13.6 TFLOPS and its attention at
  9.9-11.1. The M4 Max does 12.7-14.8 and 10.5-12.5. Not bad for a tablet.
- **The link is the limit.** The iPad joins the Mac as a USB device at 10 Gb/s (858
  MB/s, 0.29 ms round trip), not over Thunderbolt networking, whatever the cable says
  on the box.
- **Grain of salt:** this synthetic block concatenates the KV cache every time, which
  the real DiT doesn't (it writes the chunk's rows in place), so these times run high on
  both devices. Section 4 has the real thing.

## 4. The real DiT block

`mac/run_dit_block.sh <capture>`

fastframes' `scripts/lingbot_block_capture.py` saves LingBot's real DiT block 0
(weights, inputs and PyTorch's output) during a full-cache chunk.
`Sources/DiTBlockCheck.swift` runs it here with the same dtype rules as
`scripts/lingbot_block_mlx.py` and compares. At 832x464:

|                                 | output vs PyTorch (relative L2) | per block |
| ------------------------------- | ------------------------------- | --------- |
| M4 Max, PyTorch MPS (the demo)  | reference                       | 144.1 ms  |
| M4 Max, MLX compiled            | 8.4e-4                          | 127.4 ms  |
| iPad Pro M5, MLX-Swift eager    | 1.2e-3                          | 209.7 ms  |
| iPad Pro M5, MLX-Swift compiled | 1.2e-3                          | 156.8 ms  |

Compiled, the iPad runs the real block at 92% of the Mac's speed (`compile` is worth
1.34x here). **In a burst.** After ~20-27 s of continuous GPU load it drops to ~0.5-0.6x
and stays there. Section 5 is mostly about living with that.

## 5. LingBot's DiT, shared with the Mac

`mac/run_split_stage.sh`

### How it works

`Sources/SplitStage.swift` (`SPIKE_MODE=split`, port 5570) is the iPad side of
fastframes' `apps/lingbot/ipad.py` (IPadAssist).

1. Every denoising pass, the chunk's tokens are split between the two devices.
2. The iPad runs its share through all 30 blocks.
3. In each block, both sides swap their tokens' canonical (pre-RoPE) keys and values,
   rotate the other side's, and attend over the whole cache.
4. Between chunks the Mac moves the split to where both finish a pass together. The iPad
   reports its thermal state with each pass.

A session mirrors the Mac's cache: the weights once (2.6 GB in ~3.7 s; footprint 8.2 GB
at 832x464), the prompt's text K/V, resets, the Mac's eviction copies, each chunk's RoPE
table and camera tokens (the iPad computes its own camera rows), and the refined rows the
Mac commits after a chunk.

### Results

fastframes' `scripts/lingbot_ipad_split.py` generates a 10-chunk world on the Mac alone,
then split, then alone again:

- **Full-cache chunks:** 21.6 s split vs 27.3 s alone in the same session (1.26x; ~1.2x
  against the Mac's quieter chunks).
- **Frames:** clean and the same scene, drifting in detail the way an autoregressive
  model does (PSNR 43 dB at chunk 0, ~20 dB by chunk 9).
- **The browser demo:** `demo.py --ipad <address>` runs it this way at 832x464.

### The catch: throttling

The gain is capped by the iPad's GPU throttling under sustained load. `thermalState`
doesn't report it: it stays nominal, thermal pressure 0, while the GPU quietly slows to a
crawl. (The iPad is fine! Everything is fine!)

`mac/split_fake_mac.py` speaks this protocol with random weights and no Mac model. With
`--solo` (no traffic at all), a 2960-token pass over 27144 cache rows takes 2.5 s for
~20 s, then 4.0-4.4 s. The K/V exchange adds ~20% only once throttled.

- About 30 s idle buys back ~10 s at full speed.
- Zero-copy sockets changed nothing.
- Idling the GPU between passes (`SPIKE_NO_WARM=1`) changed nothing.

### Hiding the K/V exchange (a good idea that didn't help)

When the Mac asks (pass meta `"overlap"`), each block queues attention over the cache's
older rows (`asyncEval`) _before_ sending its K/V, so it runs while the Mac's K/V is in
flight. Then it attends over this chunk's rows and merges the two by their log-sum-exp.
That merge needs the patched MLX below.

- **Accuracy:** on the real block 0, the merged attention is 1.34e-3 from PyTorch
  (1.24e-3 in one call), at 213.6 vs 210.1 ms eager. `SPIKE_MODE=lsecheck` checks the
  merge on random data at the split's shapes.
- **Speed:** no gain (19.62 vs 19.77 s per full-cache chunk). The critical path is the
  transfer both ways plus the rest of each block, not attention, so the iPad's waiting
  just turned into attention.
- **Where the time goes:** the exchange is ~60-70 ms per block both ways, mostly bytes
  (the Mac's ~24 MB K/V frame at the link's 858 MB/s).
- **Things tried:** frames now go out without copying the arrays (no change). With
  `"kv_bits": 8`, both sides send int8 K/V with an FP32 scale per token and head: 51.6% of
  the bytes and frames as good as 16-bit, but no gain measured under throttling, so the
  Mac leaves it off.
- **Measuring:** each pass reports `turn_ms`, from each Mac K/V's arrival to the next
  send here, so the Mac can measure the exchange's latency.

Details in fastframes' MAC.md.

---

## Under the hood: the patched MLX in `Vendor/`

The app builds against a local copy of mlx-swift, not the package from GitHub:
`project.yml` points `MLXSwift` at `Vendor/mlx-swift`, which git ignores.

Run `mac/vendor_mlx_swift.sh` once per checkout (it does nothing if `Vendor/mlx-swift`
already exists). It clones mlx-swift **0.33.0** with its submodules (MLX 36969c0, v0.32.4,
the commit exo runs; mlx-c v0.8.0) and applies `patches/mlx-swift-0.33.0-sdpa-lse.patch`.

- Skip it, and `xcodegen`/`xcodebuild` can't find the package.
- Use an unpatched copy, and the build fails on `scaledDotProductAttentionWithLSE`.

### What the patch adds

MLX's fused attention kernels (including the M5's NAX path) already compute each query
row's log-sum-exp, but only hand it over while differentiating. The patch lets inference
have it too, so SplitStage can attend over two sets of keys separately and merge them
(section 5).

| layer   | file                                                                                        | change                                                                                                                                                                                                                                                                                                                        |
| ------- | ------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| MLX C++ | `Source/Cmlx/mlx/mlx/fast.{h,cpp}`                                                          | `fast::scaled_dot_product_attention_lse(q, k, v, scale)` returns `{output, lse}`; lse is `[B, heads, L_q, 1]` float32, natural log. The existing function becomes a thin wrapper over a shared implementation with a `want_lse` flag, so its behaviour is unchanged. Throws if no fused kernel fits the inputs (no fallback). |
| mlx-c   | `Source/Cmlx/mlx-c/mlx/c/fast.{h,cpp}` and the two header copies in `Source/Cmlx/include*/` | `mlx_fast_scaled_dot_product_attention_lse(&res, &lse, q, k, v, scale, stream)`                                                                                                                                                                                                                                               |
| Swift   | `Source/MLX/MLXFast.swift`                                                                  | `MLXFast.scaledDotProductAttentionWithLSE(queries:keys:values:scale:stream:) -> (output, lse)`                                                                                                                                                                                                                                |

Unmasked attention only, which is all the split needs. `SPIKE_MODE=lsecheck` checks it on
the device: attention merged from two parts against one call, eager, compiled and
async-evaluated.

### Changing the patch

`Vendor/mlx-swift` is three git repos in a trench coat: mlx-swift plus its
`Source/Cmlx/mlx` and `Source/Cmlx/mlx-c` submodules. Edit the files there, rebuild, then
regenerate the patch from all three:

```sh
V=Vendor/mlx-swift
{ git -C $V diff --ignore-submodules=all
  git -C $V/Source/Cmlx/mlx diff --src-prefix=a/Source/Cmlx/mlx/ --dst-prefix=b/Source/Cmlx/mlx/
  git -C $V/Source/Cmlx/mlx-c diff --src-prefix=a/Source/Cmlx/mlx-c/ --dst-prefix=b/Source/Cmlx/mlx-c/
} > patches/mlx-swift-0.33.0-sdpa-lse.patch
```

Check that it applies to a fresh copy: `rm -rf Vendor/mlx-swift && mac/vendor_mlx_swift.sh`.
(That `rm -rf` throws away your edits in `Vendor/`, so regenerate the patch first.)

### Moving to a newer mlx-swift

**Keep MLX on the commit exo runs.** The ring needs one protocol on every rank, and an
iPad on a different MLX can't talk to the rest of the ring.

1. Change the tag in `mac/vendor_mlx_swift.sh`.
2. Apply the patch to the new copy and fix any rejects by hand.
3. Save it as `patches/mlx-swift-<version>-sdpa-lse.patch` and update the script.

☞ **0.33.1 is ready and waiting.** `patches/mlx-swift-0.33.1-sdpa-lse.patch` is already
ported (MLX v0.32.5 added a `window_size` argument, so two hunks were redone by hand), and
`SPIKE_MODE=lsecheck` passes on it. Switch the script to it once exo moves to MLX v0.32.5.
That release also fixes the M5's `attention_nax_dsplit` compile failure (MLX #4903):
`mac/run_nax_check.sh` fails 4 of 6 cases on 0.33.0 and passes all 6 on 0.33.1. Once
you've moved, the head_dim-256 workaround in `LlamaShard.attend` can go.

If upstream MLX ever exposes the log-sum-exp itself, drop the patch and point
`project.yml` back at the GitHub package (`url:` and `exactVersion:`). A happy day.
