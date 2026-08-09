[CmdletBinding()]
param(
    [ValidateSet("Debug", "Release")]
    [string]$Configuration = "Release",

    [ValidateRange(1, 16384)]
    [int]$Width = 640,

    [ValidateRange(1, 16384)]
    [int]$Height = 360,

    [ValidateRange(0, 100000)]
    [int]$WarmupFrames = 16,

    [ValidateRange(1, 1048576)]
    [int]$ReferenceSpp = 2048,

    [ValidateRange(1, 128)]
    [int]$ReferenceSamplesPerPass = 32,

    [ValidateRange(0, 2147483647)]
    [int]$RngSeed = 20260804,

    [ValidateRange(0, 2147483647)]
    [int]$ReferenceSeed = 900001
)

$ErrorActionPreference = "Stop"

$repoRoot = $PSScriptRoot
$executable = Join-Path $repoRoot "build/$Configuration/tauray.exe"
$scenePath = "C:\code\scene\living-room-tauray\scene-v4.pbrt"
$modelPath = Join-Path $repoRoot "data/wskp/livingroom.wskp"
$modelParameters = "0.0009,0.04,0.2,0.001"
$outputRoot = Join-Path $repoRoot (
    "result/wskp-residual-validation/living-room/{0}x{1}" -f $Width, $Height
)
$viewCount = 2

foreach ($requiredFile in @($executable, $scenePath, $modelPath)) {
    if (-not (Test-Path -LiteralPath $requiredFile -PathType Leaf)) {
        throw "Required file not found: $requiredFile"
    }
}

if ($ReferenceSpp % $ReferenceSamplesPerPass -ne 0) {
    throw "ReferenceSpp must be divisible by ReferenceSamplesPerPass."
}

New-Item -ItemType Directory -Path $outputRoot -Force | Out-Null

$commonArguments = @(
    "--renderer=path-tracer"
    "--display=headless"
    "--filetype=png"
    "--frames=1"
    "--width=$Width"
    "--height=$Height"
    "--camera-grid=2,1,0.064,0"
    "--camera-recentering-distance=1"
    "--force-double-sided=on"
    "--film=point"
    "--tonemap=filmic"
    "--max-ray-depth=8"
    "--sample-point-lights=1"
    "--sample-directional-lights=1"
    "--sample-emissive-triangles=1"
    "--sample-envmap=1"
    "--multiple-importance-sampling=power"
    "--indirect-clamping=0"
    "--regularization=0"
)

function Invoke-TaurayCapture {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Name,

        [Parameter(Mandatory = $true)]
        [string[]]$Arguments
    )

    $outputDirectory = Join-Path $outputRoot $Name
    $stagingDirectory = Join-Path $outputDirectory (
        ".render-" + [guid]::NewGuid().ToString("N")
    )
    New-Item -ItemType Directory -Path $outputDirectory -Force | Out-Null
    New-Item -ItemType Directory -Path $stagingDirectory -Force | Out-Null

    try {
        $headlessPrefix = Join-Path $stagingDirectory "eye_"
        Write-Host "Rendering $Name ..."
        & $executable @Arguments "--headless=$headlessPrefix" $scenePath
        if ($LASTEXITCODE -ne 0) {
            throw "Rendering $Name failed with exit code $LASTEXITCODE."
        }

        for ($view = 0; $view -lt $viewCount; $view++) {
            $source = Join-Path $stagingDirectory ("eye_{0}_0.png" -f $view)
            $destination = Join-Path $outputDirectory ("eye_{0}.png" -f $view)
            if (-not (Test-Path -LiteralPath $source -PathType Leaf) -or
                (Get-Item -LiteralPath $source).Length -eq 0) {
                throw "Rendering $Name did not produce: $source"
            }
            Move-Item -LiteralPath $source -Destination $destination -Force
        }
    }
    finally {
        Get-ChildItem -LiteralPath $stagingDirectory -File `
            -ErrorAction SilentlyContinue |
            Remove-Item -Force -ErrorAction SilentlyContinue
        Remove-Item -LiteralPath $stagingDirectory -Force `
            -ErrorAction SilentlyContinue
    }
}

$wskpCommon = $commonArguments + @(
    "--denoiser=wskp"
    "--wskp-model=$modelPath"
    "--wskp=$modelParameters"
    "--samples-per-pixel=1"
    "--samples-per-pass=1"
    "--accumulation=off"
    "--warmup-frames=$WarmupFrames"
    "--rng-seed=$RngSeed"
    "--sampler=sobol-z3"
)

$conditions = @(
    [pscustomobject]@{
        Directory = "a-filtered-diffuse"
        OutputMode = "filtered-diffuse"
        Formula = "filtered_irradiance * albedo"
    },
    [pscustomobject]@{
        Directory = "b-residual"
        OutputMode = "residual"
        Formula = "original_color - noisy_irradiance * albedo"
    },
    [pscustomobject]@{
        Directory = "c-full"
        OutputMode = "full"
        Formula = "filtered_diffuse + residual"
    }
)

foreach ($condition in $conditions) {
    Invoke-TaurayCapture -Name $condition.Directory -Arguments (
        $wskpCommon + "--wskp-output=$($condition.OutputMode)"
    )
}

# This reference estimates the expectation of the same finite-depth path tracer
# used by the 1 spp conditions. With clamping and regularization disabled, the
# estimator is unbiased for the configured eight-bounce transport integral;
# finite SPP still leaves a small amount of Monte Carlo error.
$referenceArguments = $commonArguments + @(
    "--denoiser=none"
    "--samples-per-pixel=$ReferenceSpp"
    "--samples-per-pass=$ReferenceSamplesPerPass"
    "--accumulation=off"
    "--warmup-frames=0"
    "--rng-seed=$ReferenceSeed"
    "--sampler=uniform-random"
    "--progress=on"
)
Invoke-TaurayCapture -Name "reference-${ReferenceSpp}spp" `
    -Arguments $referenceArguments

[ordered]@{
    experiment = "wskp-residual-validation"
    scene = "living-room"
    scene_path = $scenePath
    model = "livingroom"
    model_path = $modelPath
    model_parameters = $modelParameters
    width = $Width
    height = $Height
    views = $viewCount
    camera_grid = "2,1,0.064,0"
    camera_recentering_distance = 1
    input_samples_per_pixel = 1
    wskp_temporal_accumulation = $true
    wskp_warmup_frames = $WarmupFrames
    input_rng_seed = $RngSeed
    conditions = $conditions
    reference = [ordered]@{
        directory = "reference-${ReferenceSpp}spp"
        renderer = "path-tracer"
        samples_per_pixel = $ReferenceSpp
        samples_per_pass = $ReferenceSamplesPerPass
        rng_seed = $ReferenceSeed
        sampler = "uniform-random"
        max_ray_depth = 8
        indirect_clamping = 0
        regularization = 0
        interpretation = (
            "High-SPP estimate of the same finite-depth path-tracer expectation; " +
            "not an infinite-SPP or infinite-bounce mathematical ground truth."
        )
    }
    common = [ordered]@{
        film = "point"
        tonemap = "filmic"
        max_ray_depth = 8
        light_samples_per_type = 1
        multiple_importance_sampling = "power"
        indirect_clamping = 0
        regularization = 0
    }
} | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (
    Join-Path $outputRoot "metadata.json"
) -Encoding utf8

Write-Host "Saved WSKP residual validation experiment to $outputRoot"
