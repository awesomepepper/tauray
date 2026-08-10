param(
    [Parameter(Mandatory = $true)]
    [string]$Model,
    [string]$OutputDirectory = "result/strict-irradiance-pt",
    [ValidateSet("on", "off")]
    [string]$Temporal = "on",
    [int]$Frames = 60,
    [int]$SkipFrames = 0,
    [int]$Width = 1280,
    [int]$Height = 720,
    [int]$RngSeed = 20260804,
    [string]$CameraReplay = "data/camera/living-room-current-60.json",
    [string]$Scene = "C:/code/scene/living-room-tauray/scene-v4.pbrt",
    [string]$Executable = "build/Release/tauray.exe"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$root = $PSScriptRoot
function Resolve-InputPath([string]$Path) {
    if ([IO.Path]::IsPathRooted($Path)) {
        return [IO.Path]::GetFullPath($Path)
    }
    return [IO.Path]::GetFullPath((Join-Path $root $Path))
}

$executablePath = Resolve-InputPath $Executable
$modelPath = Resolve-InputPath $Model
$cameraPath = Resolve-InputPath $CameraReplay
$scenePath = [IO.Path]::GetFullPath($Scene)
$outputRoot = Resolve-InputPath $OutputDirectory
foreach ($required in @($executablePath, $modelPath, $cameraPath, $scenePath)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Required file does not exist: $required"
    }
}
New-Item -ItemType Directory -Path $outputRoot -Force | Out-Null

$common = @(
    "--samples-per-pixel=1"
    "--samples-per-pass=1"
    "--accumulation=off"
    "--film=point"
    "--sampler=uniform-random"
    "--max-ray-depth=8"
    "--multiple-importance-sampling=power"
    "--sample-point-lights=1"
    "--sample-directional-lights=1"
    "--sample-emissive-triangles=1"
    "--sample-envmap=1"
    "--indirect-clamping=0"
    "--regularization=0"
    "--tonemap=linear"
    "--filetype=exr"
    "--format=rgb32"
    "--compression=zip"
    "--frames=$Frames"
    "--skip-frames=$SkipFrames"
    "--rng-seed=$RngSeed"
    "--rng-frame-period=0"
    "--width=$Width"
    "--height=$Height"
    "--camera-replay=$cameraPath"
    "--force-double-sided=on"
)

function Invoke-TaurayRender {
    param(
        [string]$Name,
        [string[]]$Arguments
    )
    $directory = Join-Path $outputRoot $Name
    New-Item -ItemType Directory -Path $directory -Force | Out-Null
    $prefix = Join-Path $directory "frame"
    $timing = Join-Path $directory "timing.log"
    Write-Host "Rendering $Name ..."
    & $executablePath @common @Arguments `
        "--headless=$prefix" "--timing=on" "--timing-output=$timing" $scenePath
    if ($LASTEXITCODE -ne 0) {
        throw "$Name failed with exit code $LASTEXITCODE"
    }
}

Invoke-TaurayRender "native-beauty" @("--renderer=path-tracer")
Invoke-TaurayRender "noisy-irradiance" @("--renderer=strict-irradiance")

$wskp = @(
    "--renderer=path-tracer"
    "--denoiser=wskp"
    "--wskp-model=$modelPath"
    "--wskp-input=strict-irradiance"
    "--wskp-temporal=$Temporal"
    "--wskp=0.0009,0.04,0.2"
)
Invoke-TaurayRender "filtered-irradiance-temporal-$Temporal" (
    $wskp + "--wskp-output=filtered-irradiance"
)
Invoke-TaurayRender "experimental-beauty-temporal-$Temporal" (
    $wskp + "--wskp-output=full"
)

Write-Host "Strict-irradiance PT outputs: $outputRoot"
