#!/usr/bin/env bash
# Run the MoE bank checks of one tier.
#
#   run_tier.sh --tier fast
#   run_tier.sh --tier slow [--sanitizer]
#
# Fast runs only synthetic fixtures and needs QUANTIZE_BIN and WORK_DIR on a
# filesystem with O_DIRECT. Slow runs the real gpt-oss-20b MXFP4 oracle against
# the cached flag-off references, the timings, the Phase 06 expert index and the
# sanitizer build; see verify_moe_bank_slow.sh for the environment.
set -u

if [ "${1:-}" != "--tier" ] || [ -z "${2:-}" ]; then
    echo "usage: $0 --tier fast|slow [extra args]" >&2
    exit 2
fi
TIER="$2"
shift 2

D="$(cd "$(dirname "$0")" && pwd)"

case "$TIER" in
    fast)
        FAIL=0
        for s in verify_moe_bank_layouts.sh verify_moe_bank_mxfp4.sh verify_moe_bank_q5k.sh \
                 verify_moe_bank_init.sh verify_moe_bank_staging.sh verify_moe_bank.sh \
                 test_moe_bank_lru_oracle.sh; do
            echo "### $s"
            bash "$D/$s" --tier fast || FAIL=1
        done
        exit "$FAIL"
        ;;
    slow)
        exec bash "$D/verify_moe_bank_slow.sh" --tier slow "$@"
        ;;
    *)
        echo "unknown tier '$TIER' (want fast or slow)" >&2
        exit 2
        ;;
esac
