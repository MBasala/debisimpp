# Build the native Gpufit library (Gpufit.dll) for this machine's GPU and
# install it into the venv's pygpufit package.
#
# `uv sync` installs only the pure-Python pygpufit wrapper; it contains no
# native library, so `import pygpufit` fails until this script has been run.
# The library is built from the same Gpufit commit that pyproject.toml pins
# for the wrapper, for one explicit CUDA compute capability.
#
# This script:
#   1. Clones the Gpufit fork at the commit pinned in pyproject.toml into
#      deps\Gpufit_build when that directory does not exist.  An existing
#      directory is used as it is (with a warning if its HEAD is not the
#      pinned commit).
#   2. Patches Gpufit\CMakeLists.txt to add an EXPLICIT_CUDA_ARCH_FLAGS
#      escape hatch (the bundled CUDA_SELECT_NVCC_ARCH_FLAGS knows nothing
#      about Hopper sm_90 / Blackwell sm_120) and verifies the patch.
#   3. Configures and builds the Gpufit target with the requested arch.
#   4. Copies the built Gpufit.dll into the venv's pygpufit package, the
#      name pygpufit\gpufit.py loads on Windows.
#
# Requires git, CMake, Visual Studio 2022 (C++ workload) and the CUDA toolkit.
#
# Usage (run from the repo root, after `uv sync`):
#     # Detect this machine's GPU arch automatically
#     deps\gpufit\build_gpufit.ps1
#
#     # Or specify it explicitly (e.g. 120 = Blackwell, 90 = Hopper, 89 = Ada,
#     #                                86 = Ampere consumer, 80 = A100)
#     deps\gpufit\build_gpufit.ps1 -ComputeCap 120
#
#     # Install into a different venv
#     deps\gpufit\build_gpufit.ps1 -VenvPath C:\path\to\.venv
#
#     # Build from a different Gpufit source tree
#     deps\gpufit\build_gpufit.ps1 -BuildDir C:\path\to\Gpufit
[CmdletBinding()]
param(
    [string]$ComputeCap = "",
    [string]$BuildDir = "deps\Gpufit_build",
    [string]$VenvPath = ".venv",
    [string]$PyProject = "pyproject.toml",
    [string]$Generator = "Visual Studio 17 2022",
    [string]$Arch = "x64"
)

$ErrorActionPreference = "Stop"

$GpufitUrl = "https://github.com/MBasala/Gpufit.git"

# ---------------------------------------------------------------------------
# 1. Sanity checks
# ---------------------------------------------------------------------------
if (-not (Test-Path $VenvPath)) {
    throw "Venv not found: $VenvPath.  Run 'uv sync' first."
}
$pygpufitDir = Join-Path $VenvPath "Lib\site-packages\pygpufit"
if (-not (Test-Path $pygpufitDir)) {
    throw "pygpufit not installed in venv: $pygpufitDir.  Run 'uv sync' first."
}

# pyproject.toml is the single source of the pinned Gpufit commit.
if (-not (Test-Path $PyProject -PathType Leaf)) {
    throw "Cannot find $PyProject.  Run this script from the repo root or pass -PyProject."
}
$pinMatch = [regex]::Match((Get-Content $PyProject -Raw), 'Gpufit\.git@([0-9a-fA-F]{40})')
if (-not $pinMatch.Success) {
    throw "Cannot parse the pinned Gpufit commit from $PyProject (expected 'Gpufit.git@<40 hex characters>' in the pygpufit dependency)."
}
$pinnedCommit = $pinMatch.Groups[1].Value.ToLowerInvariant()

# ---------------------------------------------------------------------------
# 2. Gpufit source tree: clone the pinned commit, or use what is there
# ---------------------------------------------------------------------------
$haveGit = [bool](Get-Command git -ErrorAction SilentlyContinue)
if (-not (Test-Path $BuildDir)) {
    if (-not $haveGit) {
        throw "git not found on PATH; it is needed to clone $GpufitUrl into $BuildDir."
    }
    Write-Output "Cloning $GpufitUrl at $pinnedCommit into $BuildDir ..."
    & git clone $GpufitUrl $BuildDir
    if ($LASTEXITCODE -ne 0) { throw "git clone of $GpufitUrl failed" }
    & git -C $BuildDir checkout --detach $pinnedCommit
    if ($LASTEXITCODE -ne 0) {
        Remove-Item -Recurse -Force $BuildDir
        throw "Could not check out pinned commit $pinnedCommit of $GpufitUrl"
    }
} elseif ($haveGit -and (Test-Path (Join-Path $BuildDir ".git"))) {
    $headCommit = "$(& git -C $BuildDir rev-parse HEAD)".Trim().ToLowerInvariant()
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Could not read HEAD of $BuildDir; cannot check it against pinned commit $pinnedCommit."
    } elseif ($headCommit -ne $pinnedCommit) {
        Write-Warning "$BuildDir is at $headCommit, but $PyProject pins $pinnedCommit.  Building the existing tree as it is."
    }
} else {
    Write-Warning "$BuildDir is not a git checkout (or git is missing); cannot check it against pinned commit $pinnedCommit."
}

# ---------------------------------------------------------------------------
# 3. Auto-detect GPU compute capability if not specified
# ---------------------------------------------------------------------------
if (-not $ComputeCap) {
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
        throw "nvidia-smi not found on PATH; cannot detect the GPU compute capability.  Pass -ComputeCap explicitly (e.g. -ComputeCap 120)."
    }
    # Windows PowerShell turns redirected native stderr into terminating
    # errors under ErrorActionPreference=Stop, so relax it for this one call.
    $ErrorActionPreference = "Continue"
    try {
        $smiOut = & nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>$null
    } finally {
        $ErrorActionPreference = "Stop"
    }
    $rawCap = "$($smiOut | Select-Object -First 1)".Trim()
    if ($rawCap -notmatch '^[0-9]+\.[0-9]$') {
        throw "nvidia-smi did not return a compute capability (got '$rawCap').  Pass -ComputeCap explicitly (e.g. -ComputeCap 120)."
    }
    # nvidia-smi returns e.g. "12.0"; nvcc wants "120"
    $ComputeCap = $rawCap.Replace(".", "")
    Write-Output "Auto-detected GPU compute capability: $rawCap -> sm_$ComputeCap"
} elseif ($ComputeCap -notmatch '^[0-9]+$') {
    throw "Invalid compute capability '$ComputeCap': expected digits only, e.g. 120 for sm_120."
}

$archFlags = "-gencode=arch=compute_${ComputeCap},code=sm_${ComputeCap} -gencode=arch=compute_${ComputeCap},code=compute_${ComputeCap}"
Write-Output "Will build with: $archFlags"

# ---------------------------------------------------------------------------
# 4. Patch CMakeLists.txt to add the EXPLICIT_CUDA_ARCH_FLAGS escape hatch
# ---------------------------------------------------------------------------
$cmakeFile = Join-Path $BuildDir "Gpufit\CMakeLists.txt"
if (-not (Test-Path $cmakeFile -PathType Leaf)) {
    throw "Cannot find $cmakeFile; $BuildDir is not a Gpufit source tree.  Delete it to have this script clone the pinned commit."
}
$cmakeFileAbs = (Resolve-Path $cmakeFile).Path

# The patch is two independent replacements.  Each one is skipped when its
# own marker is already present, applied when its anchor is found, and a
# hard error otherwise, so a half-patched file can never build silently with
# the legacy arch selection.  Text is matched with LF line endings and the
# file's own line endings are restored on write.
$cacheMarker = 'set( EXPLICIT_CUDA_ARCH_FLAGS "" CACHE STRING'
$cacheAnchor = 'set( CUDA_ARCHITECTURES ${DEFAULT_CUDA_ARCH} CACHE STRING'
$cacheNew = @'
# Escape hatch for modern GPUs (Hopper sm_90, Ada sm_89, Blackwell sm_120, ...)
# that the legacy CUDA_SELECT_NVCC_ARCH_FLAGS does not understand.
set( EXPLICIT_CUDA_ARCH_FLAGS "" CACHE STRING
  "Explicit nvcc -gencode flags; overrides CUDA_ARCHITECTURES when non-empty" )

set( CUDA_ARCHITECTURES ${DEFAULT_CUDA_ARCH} CACHE STRING
'@
$selectMarker = 'if( EXPLICIT_CUDA_ARCH_FLAGS )'
$selectAnchor = @'
CUDA_SELECT_NVCC_ARCH_FLAGS( code_generation_flags "${CUDA_ARCHITECTURES}" )
list( APPEND CUDA_NVCC_FLAGS ${code_generation_flags} )
'@
$selectNew = @'
if( EXPLICIT_CUDA_ARCH_FLAGS )
  separate_arguments( _explicit_arch_list NATIVE_COMMAND
                      "${EXPLICIT_CUDA_ARCH_FLAGS}" )
  list( APPEND CUDA_NVCC_FLAGS ${_explicit_arch_list} )
  set( code_generation_flags ${_explicit_arch_list} )
  message( STATUS "Using EXPLICIT_CUDA_ARCH_FLAGS, bypassing arch select" )
else()
  CUDA_SELECT_NVCC_ARCH_FLAGS( code_generation_flags "${CUDA_ARCHITECTURES}" )
  list( APPEND CUDA_NVCC_FLAGS ${code_generation_flags} )
endif()
'@
$replacements = @(
    @{ What = "EXPLICIT_CUDA_ARCH_FLAGS cache variable"; Marker = $cacheMarker; Anchor = $cacheAnchor; New = $cacheNew },
    @{ What = "CUDA_SELECT_NVCC_ARCH_FLAGS bypass"; Marker = $selectMarker; Anchor = $selectAnchor; New = $selectNew }
)

$original = [System.IO.File]::ReadAllText($cmakeFileAbs)
$newline = if ($original.Contains("`r`n")) { "`r`n" } else { "`n" }
$content = $original.Replace("`r`n", "`n")
$applied = 0
foreach ($r in $replacements) {
    if ($content.Contains($r.Marker)) { continue }
    $anchor = $r.Anchor.Replace("`r`n", "`n")
    $at = $content.IndexOf($anchor, [System.StringComparison]::Ordinal)
    if ($at -lt 0) {
        throw "Cannot patch $cmakeFile ($($r.What)): the expected text was not found.  The Gpufit source tree does not match the layout this script patches; nothing was written."
    }
    $content = $content.Substring(0, $at) + $r.New.Replace("`r`n", "`n") + $content.Substring($at + $anchor.Length)
    $applied++
}
foreach ($r in $replacements) {
    if (-not $content.Contains($r.Marker)) {
        throw "Patch verification failed for $cmakeFile ($($r.What)); nothing was written."
    }
}
if ($applied -gt 0) {
    [System.IO.File]::WriteAllText($cmakeFileAbs, $content.Replace("`n", $newline))
    Write-Output "Patched $cmakeFile ($applied of $($replacements.Count) replacements applied)."
} else {
    Write-Output "CMakeLists.txt already patched, skipping."
}

# ---------------------------------------------------------------------------
# 5. Configure (clean build dir)
# ---------------------------------------------------------------------------
$buildOut = Join-Path $BuildDir "build_local"
if (Test-Path $buildOut) {
    Remove-Item -Recurse -Force $buildOut
}
New-Item -ItemType Directory -Path $buildOut -Force | Out-Null

$buildOutAbs = (Resolve-Path $buildOut).Path
$buildSrcAbs = (Resolve-Path $BuildDir).Path

Write-Output "Configuring Gpufit ..."
& cmake -S $buildSrcAbs -B $buildOutAbs `
    -G $Generator -A $Arch `
    -DCMAKE_BUILD_TYPE=Release `
    -DCMAKE_POLICY_DEFAULT_CMP0146=OLD `
    -DCMAKE_POLICY_DEFAULT_CMP0148=OLD `
    -DEXPLICIT_CUDA_ARCH_FLAGS="$archFlags" `
    -DUSE_CUBLAS=OFF
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }

# ---------------------------------------------------------------------------
# 6. Build (Gpufit target only: skip examples/tests/bindings)
# ---------------------------------------------------------------------------
Write-Output "Building Gpufit ..."
& cmake --build $buildOutAbs --target Gpufit --config Release --parallel
if ($LASTEXITCODE -ne 0) { throw "Build failed" }

# ---------------------------------------------------------------------------
# 7. Install into the venv under the name pygpufit loads (Gpufit.dll),
#    keeping any library that was there before as .bak
# ---------------------------------------------------------------------------
$newDll = Join-Path $buildOut "Release\Gpufit.dll"
if (-not (Test-Path $newDll -PathType Leaf)) {
    throw "Built library not found: $newDll"
}
$targetDll = Join-Path $pygpufitDir "Gpufit.dll"
$backupDll = "$targetDll.bak"

if ((Test-Path $targetDll) -and -not (Test-Path $backupDll)) {
    Copy-Item $targetDll $backupDll
    Write-Output "Backed up previous library -> $backupDll"
}
Copy-Item $newDll $targetDll -Force
Write-Output "Installed $newDll -> $targetDll"
Write-Output "Done.  sm_$ComputeCap Gpufit.dll active in $VenvPath."
