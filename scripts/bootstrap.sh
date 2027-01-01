#!/usr/bin/env bash
# Install a pinned CPU llama.cpp and the two GGUF files needed for vision.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CACHE_DIR="${CACHE_DIR:-$ROOT_DIR/.cache}"
LLAMA_DIR="$CACHE_DIR/llama.cpp"
DOWNLOAD_DIR="$CACHE_DIR/downloads"
MODEL_DIR="${MODEL_DIR:-$CACHE_DIR/models}"
LLAMA_CPP_BUILD="${LLAMA_CPP_BUILD:-b13880}"
LLAMA_CPP_ARCHIVE="llama-${LLAMA_CPP_BUILD}-bin-ubuntu-x64.tar.gz"
LLAMA_CPP_URL="${LLAMA_CPP_URL:-https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_CPP_BUILD}/${LLAMA_CPP_ARCHIVE}}"
# Pin the official model revision so a cache and a fresh runner use the same files.
MODEL_REVISION="${MODEL_REVISION:-f982a07559d4a2f6c8744d840bf6fccab30eea96}"
MODEL_URL="${MODEL_URL:-https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/${MODEL_REVISION}/Qwen3VL-8B-Instruct-Q4_K_M.gguf}"
MMPROJ_URL="${MMPROJ_URL:-https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/${MODEL_REVISION}/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf}"
MODEL_FILE="$MODEL_DIR/Qwen3VL-8B-Instruct-Q4_K_M.gguf"
MMPROJ_FILE="$MODEL_DIR/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf"

mkdir -p "$DOWNLOAD_DIR" "$MODEL_DIR"

file_size() {
    stat -c '%s' "$1" 2>/dev/null || echo 0
}

download() {
    local url="$1"
    local destination="$2"
    local minimum_size="$3"
    local partial="${destination}.part"

    if [[ -s "$destination" ]] && [[ "$(file_size "$destination")" -ge "$minimum_size" ]]; then
        echo "Already present: $destination"
        return
    fi
    rm -f "$destination"
    mkdir -p "$(dirname "$destination")"
    echo "Downloading: $url"
    if [[ -f "$partial" ]]; then
        if ! curl -fLsS --retry 5 --retry-all-errors --connect-timeout 30 -C - -o "$partial" "$url"; then
            echo "Resume failed; restarting this download"
            rm -f "$partial"
        fi
    fi
    if [[ ! -f "$partial" ]]; then
        curl -fLsS --retry 5 --retry-all-errors --connect-timeout 30 -o "$partial" "$url"
    elif [[ ! -s "$partial" ]]; then
        curl -fLsS --retry 5 --retry-all-errors --connect-timeout 30 -o "$partial" "$url"
    fi
    if [[ ! -s "$partial" ]] || [[ "$(file_size "$partial")" -lt "$minimum_size" ]]; then
        echo "Downloaded file is incomplete: $partial" >&2
        exit 1
    fi
    mv "$partial" "$destination"
    echo "Saved: $destination"
}

server_present() {
    [[ -x "$LLAMA_DIR/llama-server" ]] || \
    [[ -x "$LLAMA_DIR/build/bin/llama-server" ]] || \
    [[ -x "$LLAMA_DIR/bin/llama-server" ]]
}

if ! server_present; then
    download "$LLAMA_CPP_URL" "$DOWNLOAD_DIR/$LLAMA_CPP_ARCHIVE" 1000000
    rm -rf "$LLAMA_DIR.tmp"
    mkdir -p "$LLAMA_DIR.tmp"
    # Official release archives contain one top-level directory.
    tar -xzf "$DOWNLOAD_DIR/$LLAMA_CPP_ARCHIVE" \
        -C "$LLAMA_DIR.tmp" --strip-components=1 --no-same-owner
    rm -rf "$LLAMA_DIR"
    mv "$LLAMA_DIR.tmp" "$LLAMA_DIR"
fi

if ! server_present; then
    echo "The llama.cpp archive did not contain llama-server" >&2
    exit 1
fi

# Keep the Q4 language model and Q8 projector: together they are much smaller
# than F16 while retaining the vision encoder's quality.
download "$MODEL_URL" "$MODEL_FILE" 4000000000
download "$MMPROJ_URL" "$MMPROJ_FILE" 700000000

echo "Bootstrap complete."
echo "llama-server: $LLAMA_DIR"
echo "model: $MODEL_FILE"
echo "mmproj: $MMPROJ_FILE"
