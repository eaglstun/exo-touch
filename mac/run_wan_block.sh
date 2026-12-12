#!/usr/bin/env bash
# Runs WanBlockBench on the iPad (ComfyUI's Wan 2.1 1.3B block shapes, then a sustained run) and
# streams its log here. Compare with ComfyUI's scripts/time_wan_blocks.py on the Mac.
# Usage: mac/run_wan_block.sh [sustain seconds, default 120]
set -euo pipefail
DEVICE="${SPIKE_DEVICE:?set SPIKE_DEVICE to the iPad UDID from xcrun devicectl list devices}"
xcrun devicectl device process launch --device "$DEVICE" --terminate-existing --console \
  --environment-variables "{\"SPIKE_MODE\":\"wanblock\",\"SPIKE_SUSTAIN\":\"${1:-120}\"}" \
  "${SPIKE_BUNDLE_ID:-com.eaglstun.ExoTouch}"
