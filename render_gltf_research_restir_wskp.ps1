[CmdletBinding()]
param(
    [ValidateSet("living-room", "kitchen")]
    [string[]]$SceneName = @("living-room", "kitchen"),

    [ValidateSet("Debug", "Release")]
    [string]$Configuration = "Release",

    [ValidateRange(1, 16384)]
    [int]$Width = 1280,

    [ValidateRange(1, 16384)]
    [int]$Height = 720,

    [ValidateRange(1, 10000)]
    [int]$FrameCount = 4,

    [ValidateRange(0, 10000)]
    [int]$WarmupFrames = 16,

    [ValidateRange(1, 1048576)]
    [int]$ReferenceSpp = 4096,

    [ValidateRange(1, 1024)]
    [int]$ReferenceSamplesPerPass = 8,

    [ValidateRange(0, 2147483647)]
    [int]$RngSeed = 20260812,

    [ValidateRange(0, 2147483647)]
    [int]$ReferenceSeed = 900001,

    [string]$WskpModel = "",

    [string]$PythonPath = "",

    [string]$OutputDirectory = "",

    [switch]$Resume
)

$ErrorActionPreference = "Stop"

$repoRoot = $PSScriptRoot
$sceneRoot = "C:\code\scene\gltf-research-scenes\scenes"
$executable = Join-Path $repoRoot "build/$Configuration/tauray.exe"
$assetConverter = Join-Path $repoRoot "tools/convert_pfm_to_exr.py"
$analyzer = Join-Path $repoRoot "tools/analyze_gltf_research_wskp.py"

if ([string]::IsNullOrWhiteSpace($WskpModel)) {
    $WskpModel = Join-Path $repoRoot "data/wskp/livingroom.wskp"
}
if ([string]::IsNullOrWhiteSpace($PythonPath)) {
    $workspacePython = (
        "C:\code\weight-sharing-kernel-prediction-denoising" +
        "\.venv\Scripts\python.exe"
    )
    if (Test-Path -LiteralPath $workspacePython -PathType Leaf) {
        $PythonPath = $workspacePython
    }
    else {
        $PythonPath = "python"
    }
}
if ([string]::IsNullOrWhiteSpace($OutputDirectory)) {
    $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
    $OutputDirectory = Join-Path $repoRoot (
        "result/gltf-research-restir-wskp-no-temporal/run-$stamp"
    )
}

foreach ($path in @($executable, $WskpModel, $assetConverter, $analyzer)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Required file does not exist: $path"
    }
}

$sceneCatalog = [ordered]@{
    "living-room" = [pscustomobject]@{
        Path = Join-Path $sceneRoot "living-room/gltf/living_room_extended.gltf"
        EnvironmentPfm = Join-Path $sceneRoot (
            "living-room/source/textures/Sky 19.pfm"
        )
        EnvironmentExr = Join-Path $OutputDirectory (
            "assets/living-room-sky.exr"
        )
    }
    "kitchen" = [pscustomobject]@{
        Path = Join-Path $sceneRoot "kitchen/gltf/kitchen_extended.gltf"
        EnvironmentPfm = $null
        EnvironmentExr = $null
    }
}

New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null

$selectedScenes = @()
foreach ($name in $SceneName) {
    $scene = $sceneCatalog[$name]
    if ($null -eq $scene) {
        throw "Unknown scene: $name"
    }
    if (-not (Test-Path -LiteralPath $scene.Path -PathType Leaf)) {
        throw "Scene does not exist: $($scene.Path)"
    }
    $selectedScenes += [pscustomobject]@{
        Name = $name
        Path = (Resolve-Path -LiteralPath $scene.Path).Path
        EnvironmentPfm = $scene.EnvironmentPfm
        EnvironmentExr = $scene.EnvironmentExr
    }
}

$livingRoom = @($selectedScenes | Where-Object Name -eq "living-room")
if ($livingRoom.Count -gt 0) {
    $environmentPfm = $livingRoom[0].EnvironmentPfm
    $environmentExr = $livingRoom[0].EnvironmentExr
    if (-not (Test-Path -LiteralPath $environmentPfm -PathType Leaf)) {
        throw "Living Room environment map does not exist: $environmentPfm"
    }
    $environmentMetadata = Join-Path $OutputDirectory (
        "assets/living-room-sky.json"
    )
    if ($Resume -and
        (Test-Path -LiteralPath $environmentExr -PathType Leaf) -and
        (Test-Path -LiteralPath $environmentMetadata -PathType Leaf)) {
        Write-Host "Reusing converted Living Room environment map: $environmentExr"
    }
    else {
        Write-Host "Converting the Living Room PFM environment map to linear EXR ..."
        & $PythonPath $assetConverter $environmentPfm $environmentExr `
            --metadata $environmentMetadata
        if ($LASTEXITCODE -ne 0) {
            throw "PFM-to-EXR conversion failed with exit code $LASTEXITCODE."
        }
    }
}

function Invoke-Tauray {
    param(
        [Parameter(Mandatory)]
        [string]$Label,

        [Parameter(Mandatory)]
        [string]$Directory,

        [Parameter(Mandatory)]
        [string[]]$Arguments,

        [Parameter(Mandatory)]
        [int]$ExpectedFrames
    )

    New-Item -ItemType Directory -Path $Directory -Force | Out-Null
    $existingImages = @(
        Get-ChildItem -LiteralPath $Directory -File -Filter "frame_*.png"
    )
    if ($Resume -and $existingImages.Count -eq $ExpectedFrames) {
        Write-Host "Reusing $Label ($ExpectedFrames completed frames)."
        return
    }
    $consoleLog = Join-Path $Directory "console.log"
    Write-Host "Rendering $Label ..."
    & $executable @Arguments 2>&1 | Tee-Object -FilePath $consoleLog
    if ($LASTEXITCODE -ne 0) {
        throw "$Label failed with exit code $LASTEXITCODE."
    }
    $images = @(
        Get-ChildItem -LiteralPath $Directory -File -Filter "frame_*.png"
    )
    if ($images.Count -ne $ExpectedFrames) {
        throw (
            "$Label produced $($images.Count) frames; expected $ExpectedFrames " +
            "in $Directory."
        )
    }
}

$modelPath = (Resolve-Path -LiteralPath $WskpModel).Path
$modelParameters = "0.0009,0.04,0.2,0.001"

foreach ($scene in $selectedScenes) {
    $sceneDirectory = Join-Path $OutputDirectory $scene.Name
    $nativeDirectory = Join-Path $sceneDirectory "native"
    $denoisedDirectory = Join-Path $sceneDirectory "denoised"
    $referenceDirectory = Join-Path $sceneDirectory "reference"
    $sceneArguments = @("--camera=Camera")
    if ($null -ne $scene.EnvironmentExr) {
        $sceneArguments += "--envmap=$($scene.EnvironmentExr)"
    }

    $sharedArguments = @(
        "--validation=off"
        "--display=headless"
        "--filetype=png"
        "--width=$Width"
        "--height=$Height"
        "--force-double-sided=on"
        "--film=point"
        "--tonemap=filmic"
        "--exposure=1"
        "--sampler=sobol-z3"
        "--max-ray-depth=8"
        "--sample-point-lights=1"
        "--sample-directional-lights=1"
        "--sample-emissive-triangles=1"
        "--sample-envmap=1"
        "--multiple-importance-sampling=power"
    ) + $sceneArguments

    $nativeArguments = @(
        "--preset=independent-restir"
        "--restir.temporal-reuse=on"
        "--samples-per-pixel=1"
        "--accumulation=off"
        "--frames=$FrameCount"
        "--warmup-frames=$WarmupFrames"
        "--rng-seed=$RngSeed"
        "--timing=on"
        "--timing-output=$(Join-Path $nativeDirectory 'timing.log')"
        "--headless=$(Join-Path $nativeDirectory 'frame_')"
    ) + $sharedArguments + @($scene.Path)
    Invoke-Tauray `
        -Label "$($scene.Name): native ReSTIR PT 1 spp" `
        -Directory $nativeDirectory `
        -Arguments $nativeArguments `
        -ExpectedFrames $FrameCount

    $denoisedArguments = @(
        "--preset=independent-restir"
        "--restir.temporal-reuse=on"
        "--samples-per-pixel=1"
        "--accumulation=off"
        "--denoiser=wskp"
        "--wskp-model=$modelPath"
        "--wskp=$modelParameters"
        "--wskp-input=renderer-default"
        "--wskp-output=full"
        "--wskp-temporal=off"
        "--frames=$FrameCount"
        "--warmup-frames=$WarmupFrames"
        "--rng-seed=$RngSeed"
        "--timing=on"
        "--timing-output=$(Join-Path $denoisedDirectory 'timing.log')"
        "--headless=$(Join-Path $denoisedDirectory 'frame_')"
    ) + $sharedArguments + @($scene.Path)
    Invoke-Tauray `
        -Label "$($scene.Name): Vulkan WSKP, temporal accumulation off" `
        -Directory $denoisedDirectory `
        -Arguments $denoisedArguments `
        -ExpectedFrames $FrameCount

    $referenceArguments = @(
        "--renderer=path-tracer"
        "--samples-per-pixel=$ReferenceSpp"
        "--samples-per-pass=$ReferenceSamplesPerPass"
        # Besides printing progress, this makes Tauray split a large reference
        # render into about 100 Vulkan submissions.  Without it, all passes are
        # recorded into one long command buffer and can trip Windows TDR.
        "--progress=on"
        "--accumulation=off"
        "--frames=1"
        "--warmup-frames=0"
        "--rng-seed=$ReferenceSeed"
        "--headless=$(Join-Path $referenceDirectory 'frame_')"
    ) + $sharedArguments + @($scene.Path)
    Invoke-Tauray `
        -Label "$($scene.Name): Path Tracer $ReferenceSpp spp reference" `
        -Directory $referenceDirectory `
        -Arguments $referenceArguments `
        -ExpectedFrames 1
}

$metadataScenes = foreach ($scene in $selectedScenes) {
    [ordered]@{
        name = $scene.Name
        path = $scene.Path
        sha256 = (Get-FileHash -LiteralPath $scene.Path -Algorithm SHA256).Hash
        environment_pfm = $scene.EnvironmentPfm
        environment_exr = $scene.EnvironmentExr
        lighting = if ($scene.Name -eq "living-room") {
            "source PBRT infinite environment map supplied explicitly"
        }
        else {
            "emissive mesh lights embedded in extended glTF"
        }
    }
}

[ordered]@{
    experiment = "gltf-research-scenes-restir-wskp-no-temporal"
    output_directory = (Resolve-Path -LiteralPath $OutputDirectory).Path
    scenes = @($metadataScenes)
    renderer = "independent ReSTIR PT"
    samples_per_pixel = 1
    renderer_accumulation = $false
    restir_temporal_reservoir_reuse = $true
    restir_spatial_samples = 2
    denoiser = "WSKP Vulkan compute"
    wskp_model = $modelPath
    wskp_model_sha256 = (Get-FileHash -LiteralPath $modelPath -Algorithm SHA256).Hash
    wskp_parameters = $modelParameters
    wskp_input = "ReSTIR demodulated diffuse plus reflection recomposition"
    wskp_temporal_accumulation = $false
    reference_renderer = "Path Tracer"
    reference_spp = $ReferenceSpp
    reference_samples_per_pass = $ReferenceSamplesPerPass
    width = $Width
    height = $Height
    frames = $FrameCount
    warmup_frames = $WarmupFrames
    rng_seed = $RngSeed
    reference_seed = $ReferenceSeed
    tauray_binary = (Resolve-Path -LiteralPath $executable).Path
    tauray_binary_sha256 = (
        Get-FileHash -LiteralPath $executable -Algorithm SHA256
    ).Hash
} | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (
    Join-Path $OutputDirectory "metadata.json"
) -Encoding utf8

Write-Host "Creating side-by-side comparisons and image-space metrics ..."
& $PythonPath $analyzer $OutputDirectory
if ($LASTEXITCODE -ne 0) {
    throw "Result analysis failed with exit code $LASTEXITCODE."
}

Write-Host "Experiment completed: $OutputDirectory"
