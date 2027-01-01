#!/usr/bin/env bash
# 一鍵打包 Linux GTK4 發行版，並自動將 libsherpa-onnx*.so* 與 libonnxruntime*.so*
# 隨附於 LiveCaption 執行檔同層目錄及 LiveCaption.tar.gz 內（搭配 .cargo/config.toml 的 $ORIGIN RUNPATH）。
#
# 用法：
#   ./scripts/package-linux.sh
#   ./scripts/package-linux.sh -o dist/linux --app-version 1.0.2

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

OUT_DIR=".nsh/out"
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -o|--out)
      OUT_DIR="$2"
      EXTRA_ARGS+=("$1" "$2")
      shift 2
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

echo "==> Running: nsh package --target linux ${EXTRA_ARGS[*]:-}"
nsh package --target linux "${EXTRA_ARGS[@]}"

# 尋找可用的 sherpa-onnx + onnxruntime 共享函式庫目錄
find_sherpa_lib_dir() {
  if [[ -n "${SHERPA_ONNX_LIB_DIR:-}" ]] && [[ -f "${SHERPA_ONNX_LIB_DIR}/libsherpa-onnx-c-api.so" ]]; then
    echo "$SHERPA_ONNX_LIB_DIR"
    return 0
  fi

  local candidates=(
    "$REPO_ROOT/target/release"
    "$REPO_ROOT/target/runner/release"
    "$REPO_ROOT/target/describe"
    "$REPO_ROOT/ext/livecaption-native/target/release"
  )
  for dir in "${candidates[@]}"; do
    if [[ -f "$dir/libsherpa-onnx-c-api.so" ]]; then
      echo "$dir"
      return 0
    fi
  done

  local prebuilt
  prebuilt="$(find "$REPO_ROOT/target" "$REPO_ROOT/ext/livecaption-native/target" -maxdepth 4 -name 'libsherpa-onnx-c-api.so' 2>/dev/null | head -n 1 || true)"
  if [[ -n "$prebuilt" ]]; then
    dirname "$prebuilt"
    return 0
  fi

  return 1
}

LIB_DIR="$(find_sherpa_lib_dir || true)"
if [[ -z "$LIB_DIR" ]]; then
  echo "錯誤：找不到 libsherpa-onnx-c-api.so，請先設定 SHERPA_ONNX_LIB_DIR 或確認建置快取存在。" >&2
  exit 1
fi

APP_DIR="$(find "$OUT_DIR" -mindepth 1 -maxdepth 1 -type d | head -n 1 || true)"
if [[ -z "$APP_DIR" ]]; then
  echo "錯誤：在 $OUT_DIR 內找不到打包後的應用程式目錄。" >&2
  exit 1
fi

echo "==> Bundling sherpa-onnx & onnxruntime .so from: $LIB_DIR -> $APP_DIR"
cp -av "$LIB_DIR"/libsherpa-onnx*.so* "$LIB_DIR"/libonnxruntime*.so* "$APP_DIR"/ 2>/dev/null || true

# 確認關鍵 .so 已複製到位
if [[ ! -f "$APP_DIR/libsherpa-onnx-c-api.so" ]]; then
  echo "錯誤：未能複製 libsherpa-onnx-c-api.so 到 $APP_DIR" >&2
  exit 1
fi

TAR_FILE="$(find "$OUT_DIR" -maxdepth 1 -type f -name '*.tar.gz' | head -n 1 || true)"
if [[ -z "$TAR_FILE" ]]; then
  TAR_FILE="$OUT_DIR/$(basename "$APP_DIR").tar.gz"
fi

echo "==> Rebuilding archive with bundled .so libraries: $TAR_FILE"
tar -C "$OUT_DIR" -czf "$TAR_FILE" "$(basename "$APP_DIR")"

echo "==> Verifying bundled .so files inside $TAR_FILE:"
tar -tzf "$TAR_FILE" | grep -E 'lib(sherpa-onnx|onnxruntime).*\.so' || {
  echo "錯誤：壓縮檔內缺少 sherpa-onnx / onnxruntime 共享函式庫！" >&2
  exit 1
}

ls -lh "$TAR_FILE"
echo "✓ Linux 打包完成：$TAR_FILE（解壓即可直接執行，無需設定 LD_LIBRARY_PATH）"
