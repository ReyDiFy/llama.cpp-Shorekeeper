#!/usr/bin/env bash
# Flag-off logits reference cache for the slow tier.
#
# Source this file after setting GPTOSS_MODEL, PROMPTS_DIR, TRACE_BIN and
# REFS_DIR. The cache is keyed by the model SHA-256, the prompt id, the prompt
# file SHA-256, the prompt and generation token counts, and the repack setting.
# A missing entry is computed once with the harness, then reused byte for byte.
#
#   ref_model_sha
#   ref_ensure <prompt-id> <max-prompt-tokens> <n-predict> <repack on|off> <out-prefix>
#
# ref_ensure leaves the reference logits in <out-prefix>.final.bin.

: "${REFS_DIR:=${HOME}/moe-ssd-bench/refs}"
: "${TRACE_BIN:?set TRACE_BIN to the moe_bank_trace binary}"
: "${GPTOSS_MODEL:?set GPTOSS_MODEL to the gpt-oss GGUF}"
: "${PROMPTS_DIR:?set PROMPTS_DIR to the prompt manifest directory}"

ref_model_sha() {
    local meta="$REFS_DIR/model.sha256"
    local size sha meta_size
    size=$(stat -c %s "$GPTOSS_MODEL") || return 1
    if [ -s "$meta" ]; then
        read -r sha meta_size < "$meta"
        if [ "$meta_size" = "$size" ] && [ -n "$sha" ]; then
            printf '%s\n' "$sha"
            return 0
        fi
    fi
    echo "ref: hashing $GPTOSS_MODEL ..." >&2
    sha=$(sha256sum "$GPTOSS_MODEL" | cut -d' ' -f1) || return 1
    mkdir -p "$REFS_DIR" || return 1
    printf '%s %s\n' "$sha" "$size" > "$meta"
    printf '%s\n' "$sha"
}

ref_prompt_file() { # prompt-id -> prompt file path
    local f
    f=$(awk -F'\t' -v id="$1" '$2 == id { print $3; exit }' "$PROMPTS_DIR/manifest.tsv") || return 1
    [ -n "$f" ] || { echo "ref: no manifest entry for prompt $1" >&2; return 1; }
    case "$f" in
        /*) ;;
        *) f="$PROMPTS_DIR/$f" ;;
    esac
    [ -f "$f" ] || { echo "ref: prompt file missing: $f" >&2; return 1; }
    printf '%s\n' "$f"
}

ref_key() { # prompt-id, max-prompt-tokens, n-predict, repack
    local file psha
    file=$(ref_prompt_file "$1") || return 1
    psha=$(sha256sum "$file" | cut -d' ' -f1) || return 1
    printf 'p%s_sha%s_t%s_g%s_repack-%s' "$1" "$psha" "$2" "$3" "$4"
}

ref_ensure() { # prompt-id, max-prompt-tokens, n-predict, repack, out-prefix
    local id=$1 max_tokens=$2 n_predict=$3 repack=$4 out=$5
    local sha key cache tmp log
    sha=$(ref_model_sha) || return 1
    key=$(ref_key "$id" "$max_tokens" "$n_predict" "$repack") || return 1
    cache="$REFS_DIR/$sha/$key.bin"
    if [ -s "$cache" ]; then
        cp "$cache" "$out.final.bin" || return 1
        echo "REF cache hit  $key"
        return 0
    fi
    tmp="$out.ref"
    log="$out.ref.log"
    "$TRACE_BIN" --model "$GPTOSS_MODEL" --prompts "$PROMPTS_DIR" --prompt-id "$id" \
        --mode logits --hook off --limit 1 --n-predict "$n_predict" \
        --max-prompt-tokens "$max_tokens" --n-ctx "${N_CTX:-256}" \
        --threads "${THREADS:-4}" --moe-experts-ondisk off --moe-bank-slots 0 \
        --moe-bank-budget-mib 0 --repack "$repack" --out "$tmp" > "$log" 2>&1 || return 1
    mkdir -p "$(dirname "$cache")" || return 1
    cp "$tmp.final.bin" "$cache" || return 1
    cp "$cache" "$out.final.bin" || return 1
    echo "REF computed   $key"
}
