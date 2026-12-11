#!/usr/bin/env bash
# Runs NAXCheck on the iPad: MLX's fused attention at head_dim 256 (attention_nax_dsplit on an M5)
# against a float32 reference, and streams its log here. A crash ends the log at the case that caused it.
# Usage: mac/run_nax_check.sh [case]   (a case number runs that case only)
set -euo pipefail
DEVICE="${SPIKE_DEVICE:?set SPIKE_DEVICE to the iPad UDID from xcrun devicectl list devices}"
xcrun devicectl device process launch --device "$DEVICE" --terminate-existing --console \
  --environment-variables "{\"SPIKE_MODE\":\"naxcheck\",\"NAX_CASE\":\"${1:-}\"}" \
  "${SPIKE_BUNDLE_ID:-com.eaglstun.ExoTouch}"
