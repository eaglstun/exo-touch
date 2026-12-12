#!/usr/bin/env bash
# Starts the iPad's share of ComfyUI's Wan 2.1 DiT (WanSplit, port 5571) and streams its log here; then
# run a workflow in ComfyUI with the "Wan iPad Split" node (comfyui/) pointed at the iPad's address.
# Usage: mac/run_wan_split.sh
set -euo pipefail
DEVICE="${SPIKE_DEVICE:?set SPIKE_DEVICE to the iPad UDID from xcrun devicectl list devices}"
xcrun devicectl device process launch --device "$DEVICE" --terminate-existing --console \
  --environment-variables '{"SPIKE_MODE":"wansplit"}' "${SPIKE_BUNDLE_ID:-com.eaglstun.ExoTouch}"
