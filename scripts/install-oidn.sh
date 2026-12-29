#!/usr/bin/env bash
# Install the pinned GPU-enabled Open Image Denoise (OIDN) release directly from
# RenderKit/oidn GitHub Releases (macOS arm64 Metal or Linux x86_64 CUDA).
set -euo pipefail

VER="2.5.1"
TAG="v${VER}"
REPO="RenderKit/oidn"

case "$*" in
  "") ;;
  -h|--help)
    echo "usage: $0"
    echo "Install the pinned GPU-enabled OIDN ${VER} runtime into ~/.local/opt/oidn-${VER}"
    echo "(symlinked at ~/.local/opt/oidn) on macOS arm64 (Metal) or Linux x86_64 (CUDA)."
    echo "Set BLOODSHOT_SKIP_OIDN=1 to skip, or BLOODSHOT_OIDN_PREFIX to override the parent directory."
    exit 0
    ;;
  *) echo "usage: $0" >&2; exit 2 ;;
esac

if [[ "${BLOODSHOT_SKIP_OIDN:-0}" == "1" ]]; then
  echo "install-oidn.sh: skipping OIDN (BLOODSHOT_SKIP_OIDN=1)." >&2
  exit 0
fi

case "$(uname -sm)" in
  "Darwin arm64")
    PLATFORM="macos-arm64"
    BACKEND="Metal"
    ARCHIVE="oidn-${VER}.arm64.macos.tar.gz"
    EXTRACTED="oidn-${VER}.arm64.macos"
    EXPECTED_SHA256="98e0aca8e7ab69e9f4f0191582a500fd8b0d9085d68662f18ab6469e934a6efd"
    MAIN_LIB="lib/libOpenImageDenoise.dylib"
    DEV_LIB="lib/libOpenImageDenoise_device_metal.${VER}.dylib"
    ;;
  "Linux x86_64")
    PLATFORM="linux-x86_64"
    BACKEND="CUDA"
    ARCHIVE="oidn-${VER}.x86_64.linux.tar.gz"
    EXTRACTED="oidn-${VER}.x86_64.linux"
    EXPECTED_SHA256="743c3e2aff8c220d5d70fe6cb970fb3d36f2702d2693c61d1d148e404cf37cd6"
    MAIN_LIB="lib/libOpenImageDenoise.so"
    DEV_LIB="lib/libOpenImageDenoise_device_cuda.so.${VER}"
    ;;
  *)
    exit 0
    ;;
esac

URL="https://github.com/${REPO}/releases/download/${TAG}/${ARCHIVE}"

if [[ -z "${BLOODSHOT_OIDN_PREFIX:-}" && -z "${HOME:-}" ]]; then
  echo "install-oidn.sh: HOME is unset; set BLOODSHOT_OIDN_PREFIX or BLOODSHOT_SKIP_OIDN=1" >&2
  exit 1
fi

PREFIX="${BLOODSHOT_OIDN_PREFIX:-$HOME/.local/opt}"
DEST="$PREFIX/oidn-${VER}"
LINK="$PREFIX/oidn"

is_ready() {
  [[ -e "$1/$MAIN_LIB" &&
     -s "$1/$DEV_LIB" &&
     -f "$1/.sha256" &&
     "$(tr -d '\r' < "$1/.sha256")" == "$EXPECTED_SHA256" ]]
}

update_link() {
  if [[ -e "$LINK" && ! -L "$LINK" ]]; then
    printf 'install-oidn.sh: leaving non-symlink %s untouched; OIDN installed at %s\n' "$LINK" "$DEST" >&2
    return 0
  fi
  ln -sfn "oidn-${VER}" "$LINK"
}

if is_ready "$DEST"; then
  update_link
  printf 'OIDN %s ready (%s, %s).\n' "$VER" "$PLATFORM" "$BACKEND" >&2
  exit 0
fi

mkdir -p "$PREFIX"
STAGE="$PREFIX/.install-oidn-${VER}"
if ! mkdir -m 700 "$STAGE"; then
  echo "install-oidn.sh: check for another setup before removing $STAGE" >&2
  exit 1
fi
TMP_DL=""
trap 'rm -rf "$STAGE" ${TMP_DL:+"$TMP_DL"}' EXIT

tmp_base="${RUNNER_TEMP:-${TMPDIR:-/tmp}}"
mkdir -p "$tmp_base"
TMP_DL="$(mktemp -d "${tmp_base%/}/bloodshot-oidn.XXXXXX")"
archive="$TMP_DL/$ARCHIVE"

printf 'Downloading %s from %s (%s)...\n' "$ARCHIVE" "$REPO" "$TAG" >&2
if ! command -v curl >/dev/null || ! curl -fsSL --proto '=https' --tlsv1.2 -o "$archive" "$URL"; then
  rm -f "$archive"
  if ! command -v gh >/dev/null || ! gh release download "$TAG" -R "$REPO" -p "$ARCHIVE" -D "$TMP_DL"; then
    printf 'install-oidn.sh: failed to download %s\n' "$URL" >&2
    exit 1
  fi
fi

sha=(shasum -a 256)
if command -v sha256sum >/dev/null; then sha=(sha256sum); fi
if ! printf '%s  %s\n' "$EXPECTED_SHA256" "$archive" | "${sha[@]}" -c - >/dev/null; then
  echo "install-oidn.sh: SHA-256 checksum verification failed for $ARCHIVE" >&2
  exit 1
fi

tar -xzf "$archive" -C "$STAGE"
if [[ ! -e "$STAGE/$EXTRACTED/$MAIN_LIB" ||
      ! -s "$STAGE/$EXTRACTED/$DEV_LIB" ]]; then
  echo "install-oidn.sh: archive missing ${BACKEND}-enabled OIDN libraries" >&2
  exit 1
fi

printf '%s\n' "$EXPECTED_SHA256" > "$STAGE/$EXTRACTED/.sha256"
rm -rf "$DEST"
mv "$STAGE/$EXTRACTED" "$DEST"
update_link
printf 'OIDN %s ready (%s, %s).\n' "$VER" "$PLATFORM" "$BACKEND" >&2
