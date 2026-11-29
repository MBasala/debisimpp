#!/usr/bin/env bash
# Build the native Gpufit library (libGpufit.so) for this machine's GPU and
# install it into the venv's pygpufit package.
#
# `uv sync` installs only the pure-Python pygpufit wrapper; it contains no
# native library, so `import pygpufit` fails until this script has been run.
# The library is built from the same Gpufit commit that pyproject.toml pins
# for the wrapper, for one explicit CUDA compute capability.
#
# This is the Linux counterpart of build_gpufit.ps1 and behaves the same:
#   1. Clones the Gpufit fork at the commit pinned in pyproject.toml into
#      deps/Gpufit_build when that directory does not exist.  An existing
#      directory is used as it is (with a warning if its HEAD is not the
#      pinned commit).
#   2. Patches Gpufit/CMakeLists.txt to add an EXPLICIT_CUDA_ARCH_FLAGS
#      escape hatch (the bundled CUDA_SELECT_NVCC_ARCH_FLAGS knows nothing
#      about Hopper sm_90 / Blackwell sm_120) and verifies the patch.
#   3. Configures and builds the Gpufit target with the requested arch.
#   4. Copies the built library into the venv's pygpufit package under the
#      name pygpufit/gpufit.py loads (libGpufit.so; Gpufit.dll on Windows).
#
# Requires git, CMake, a C++ compiler and the CUDA toolkit.
#
# Usage (run from the repo root, after `uv sync`):
#     # Auto-detect this machine's GPU arch
#     bash deps/gpufit/build_gpufit.sh
#
#     # Override (e.g. 120 = Blackwell, 90 = Hopper, 89 = Ada, 86 = Ampere)
#     bash deps/gpufit/build_gpufit.sh 120
#
#     # Install into a different venv
#     VENV=/opt/venv bash deps/gpufit/build_gpufit.sh 120
#
#     # Build from a different Gpufit source tree / read the pin elsewhere
#     BUILD_DIR=/src/Gpufit PYPROJECT=/app/pyproject.toml bash deps/gpufit/build_gpufit.sh
set -euo pipefail

COMPUTE_CAP="${1:-}"
BUILD_DIR="${BUILD_DIR:-deps/Gpufit_build}"
VENV="${VENV:-.venv}"
PYPROJECT="${PYPROJECT:-pyproject.toml}"

GPUFIT_URL="https://github.com/MBasala/Gpufit.git"

die() { echo "ERROR: $*" >&2; exit 1; }
warn() { echo "WARNING: $*" >&2; }

# ---------------------------------------------------------------------------
# 1. Sanity checks
# ---------------------------------------------------------------------------
[[ -d "$VENV" ]] || die "Venv not found: $VENV.  Run 'uv sync' first."

# Locate pygpufit and the venv's interpreter (lib/ + bin/ on Linux,
# Lib/ + Scripts/ when run from Git Bash on Windows)
PYGPUFIT_DIR=""
for cand in "$VENV/lib/python"*"/site-packages/pygpufit" \
            "$VENV/Lib/site-packages/pygpufit"; do
    if [[ -d "$cand" ]]; then PYGPUFIT_DIR="$cand"; break; fi
done
[[ -n "$PYGPUFIT_DIR" ]] || die "pygpufit not installed in venv: $VENV.  Run 'uv sync' first."

PYTHON=""
for cand in "$VENV/bin/python" "$VENV/Scripts/python.exe"; do
    if [[ -x "$cand" ]]; then PYTHON="$cand"; break; fi
done
[[ -n "$PYTHON" ]] || die "No Python interpreter found in venv: $VENV"

# pyproject.toml is the single source of the pinned Gpufit commit.
[[ -f "$PYPROJECT" ]] || die "Cannot find $PYPROJECT.  Run this script from the repo root or set PYPROJECT."
PINNED_COMMIT=$(grep -oE 'Gpufit\.git@[0-9a-fA-F]{40}' "$PYPROJECT" | head -n 1 || true)
PINNED_COMMIT="${PINNED_COMMIT#Gpufit.git@}"
PINNED_COMMIT="${PINNED_COMMIT,,}"
[[ -n "$PINNED_COMMIT" ]] || die "Cannot parse the pinned Gpufit commit from $PYPROJECT (expected 'Gpufit.git@<40 hex characters>' in the pygpufit dependency)."

# ---------------------------------------------------------------------------
# 2. Gpufit source tree: clone the pinned commit, or use what is there
# ---------------------------------------------------------------------------
HAVE_GIT=0
if command -v git >/dev/null 2>&1; then HAVE_GIT=1; fi
if [[ ! -e "$BUILD_DIR" ]]; then
    [[ "$HAVE_GIT" == 1 ]] || die "git not found on PATH; it is needed to clone $GPUFIT_URL into $BUILD_DIR."
    echo "Cloning $GPUFIT_URL at $PINNED_COMMIT into $BUILD_DIR ..."
    git clone "$GPUFIT_URL" "$BUILD_DIR" || die "git clone of $GPUFIT_URL failed"
    if ! git -C "$BUILD_DIR" checkout --detach "$PINNED_COMMIT"; then
        rm -rf "$BUILD_DIR"
        die "Could not check out pinned commit $PINNED_COMMIT of $GPUFIT_URL"
    fi
elif [[ "$HAVE_GIT" == 1 && -e "$BUILD_DIR/.git" ]]; then
    if HEAD_COMMIT=$(git -C "$BUILD_DIR" rev-parse HEAD); then
        HEAD_COMMIT="${HEAD_COMMIT,,}"
        if [[ "$HEAD_COMMIT" != "$PINNED_COMMIT" ]]; then
            warn "$BUILD_DIR is at $HEAD_COMMIT, but $PYPROJECT pins $PINNED_COMMIT.  Building the existing tree as it is."
        fi
    else
        warn "Could not read HEAD of $BUILD_DIR; cannot check it against pinned commit $PINNED_COMMIT."
    fi
else
    warn "$BUILD_DIR is not a git checkout (or git is missing); cannot check it against pinned commit $PINNED_COMMIT."
fi

# ---------------------------------------------------------------------------
# 3. Auto-detect GPU compute capability if not given
# ---------------------------------------------------------------------------
if [[ -z "$COMPUTE_CAP" ]]; then
    command -v nvidia-smi >/dev/null 2>&1 \
        || die "nvidia-smi not found on PATH; cannot detect the GPU compute capability.  Pass it explicitly (e.g. 120)."
    RAW=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null \
          | head -n 1 | tr -d '[:space:]' || true)
    [[ "$RAW" =~ ^[0-9]+\.[0-9]$ ]] \
        || die "nvidia-smi did not return a compute capability (got '$RAW').  Pass it explicitly (e.g. 120)."
    # nvidia-smi returns e.g. "12.0"; nvcc wants "120"
    COMPUTE_CAP="${RAW//./}"
    echo "Auto-detected GPU compute capability: $RAW -> sm_$COMPUTE_CAP"
elif [[ ! "$COMPUTE_CAP" =~ ^[0-9]+$ ]]; then
    die "Invalid compute capability '$COMPUTE_CAP': expected digits only, e.g. 120 for sm_120."
fi

ARCH_FLAGS="-gencode=arch=compute_${COMPUTE_CAP},code=sm_${COMPUTE_CAP} -gencode=arch=compute_${COMPUTE_CAP},code=compute_${COMPUTE_CAP}"
echo "Will build with: $ARCH_FLAGS"

# ---------------------------------------------------------------------------
# 4. Patch CMakeLists.txt to add the EXPLICIT_CUDA_ARCH_FLAGS escape hatch
# ---------------------------------------------------------------------------
CMAKE_FILE="$BUILD_DIR/Gpufit/CMakeLists.txt"
[[ -f "$CMAKE_FILE" ]] || die "Cannot find $CMAKE_FILE; $BUILD_DIR is not a Gpufit source tree.  Delete it to have this script clone the pinned commit."

# The patch is two independent replacements.  Each one is skipped when its
# own marker is already present, applied when its anchor is found, and a
# hard error otherwise, so a half-patched file can never build silently with
# the legacy arch selection.  Text is matched with LF line endings and the
# file's own line endings are restored on write.
"$PYTHON" - "$CMAKE_FILE" <<'PYEOF'
import sys

path = sys.argv[1]
with open(path, encoding="utf-8", newline="") as f:
    original = f.read()
newline = "\r\n" if "\r\n" in original else "\n"
content = original.replace("\r\n", "\n")

cache_marker = 'set( EXPLICIT_CUDA_ARCH_FLAGS "" CACHE STRING'
cache_anchor = 'set( CUDA_ARCHITECTURES ${DEFAULT_CUDA_ARCH} CACHE STRING'
cache_new = '''# Escape hatch for modern GPUs (Hopper sm_90, Ada sm_89, Blackwell sm_120, ...)
# that the legacy CUDA_SELECT_NVCC_ARCH_FLAGS does not understand.
set( EXPLICIT_CUDA_ARCH_FLAGS "" CACHE STRING
  "Explicit nvcc -gencode flags; overrides CUDA_ARCHITECTURES when non-empty" )

set( CUDA_ARCHITECTURES ${DEFAULT_CUDA_ARCH} CACHE STRING'''
select_marker = 'if( EXPLICIT_CUDA_ARCH_FLAGS )'
select_anchor = '''CUDA_SELECT_NVCC_ARCH_FLAGS( code_generation_flags "${CUDA_ARCHITECTURES}" )
list( APPEND CUDA_NVCC_FLAGS ${code_generation_flags} )'''
select_new = '''if( EXPLICIT_CUDA_ARCH_FLAGS )
  separate_arguments( _explicit_arch_list NATIVE_COMMAND
                      "${EXPLICIT_CUDA_ARCH_FLAGS}" )
  list( APPEND CUDA_NVCC_FLAGS ${_explicit_arch_list} )
  set( code_generation_flags ${_explicit_arch_list} )
  message( STATUS "Using EXPLICIT_CUDA_ARCH_FLAGS, bypassing arch select" )
else()
  CUDA_SELECT_NVCC_ARCH_FLAGS( code_generation_flags "${CUDA_ARCHITECTURES}" )
  list( APPEND CUDA_NVCC_FLAGS ${code_generation_flags} )
endif()'''
replacements = [
    ("EXPLICIT_CUDA_ARCH_FLAGS cache variable", cache_marker, cache_anchor, cache_new),
    ("CUDA_SELECT_NVCC_ARCH_FLAGS bypass", select_marker, select_anchor, select_new),
]

applied = 0
for what, marker, anchor, new in replacements:
    if marker in content:
        continue
    if anchor not in content:
        sys.exit(
            f"ERROR: Cannot patch {path} ({what}): the expected text was not found.  "
            "The Gpufit source tree does not match the layout this script patches; "
            "nothing was written."
        )
    content = content.replace(anchor, new, 1)
    applied += 1
for what, marker, _, _ in replacements:
    if marker not in content:
        sys.exit(f"ERROR: Patch verification failed for {path} ({what}); nothing was written.")
if applied:
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(content.replace("\n", newline))
    print(f"Patched {path} ({applied} of {len(replacements)} replacements applied).")
else:
    print("CMakeLists.txt already patched, skipping.")
PYEOF

# ---------------------------------------------------------------------------
# 5. Configure (clean build dir)
# ---------------------------------------------------------------------------
BUILD_OUT="$BUILD_DIR/build_local"
rm -rf "$BUILD_OUT"
mkdir -p "$BUILD_OUT"

echo "Configuring Gpufit ..."
cmake -S "$BUILD_DIR" -B "$BUILD_OUT" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_POLICY_DEFAULT_CMP0146=OLD \
    -DCMAKE_POLICY_DEFAULT_CMP0148=OLD \
    -DEXPLICIT_CUDA_ARCH_FLAGS="$ARCH_FLAGS" \
    -DUSE_CUBLAS=OFF

# ---------------------------------------------------------------------------
# 6. Build (Gpufit target only: skip examples/tests/bindings)
# ---------------------------------------------------------------------------
echo "Building Gpufit ..."
cmake --build "$BUILD_OUT" --target Gpufit --config Release --parallel

# ---------------------------------------------------------------------------
# 7. Install into the venv under the name pygpufit loads (libGpufit.so on
#    Linux, Gpufit.dll on Windows), keeping any library that was there
#    before as .bak
# ---------------------------------------------------------------------------
NEW_LIB=""
for cand in "$BUILD_OUT/Gpufit/libGpufit.so" "$BUILD_OUT/Release/Gpufit.dll"; do
    if [[ -f "$cand" ]]; then NEW_LIB="$cand"; break; fi
done
[[ -n "$NEW_LIB" ]] || die "Built library not found under $BUILD_OUT"

LIB_NAME="$(basename "$NEW_LIB")"
TARGET="$PYGPUFIT_DIR/$LIB_NAME"
BACKUP="$TARGET.bak"
if [[ -f "$TARGET" && ! -f "$BACKUP" ]]; then
    cp "$TARGET" "$BACKUP"
    echo "Backed up previous library -> $BACKUP"
fi
cp "$NEW_LIB" "$TARGET"
echo "Installed $NEW_LIB -> $TARGET"
echo "Done.  sm_$COMPUTE_CAP $LIB_NAME active in $VENV."
