[CmdletBinding()]
param(
    [Alias("Scene")]
    [string]$SceneName = "test",

    [switch]$ListScenes,

    [switch]$ListModels,

    [ValidateSet(
        "auto",
        "classroom",
        "livingroom",
        "san-miguel",
        "sponza",
        "sponza-glossy",
        "sponza-moving-light"
    )]
    [string]$WskpModel = "auto",

    [ValidateSet(
        "comparison",
        "all",
        "independent-restir",
        "stereo-restir-v2.1",
        "path-tracer",
        "direct"
    )]
    [string]$Renderer = "comparison",

    [ValidateSet("Debug", "Release")]
    [string]$Configuration = "Release",

    [ValidateRange(1, 100000)]
    [int]$FrameCount = 50,

    [ValidateRange(1, 16384)]
    [int]$Width = 1280,

    [ValidateRange(1, 16384)]
    [int]$Height = 720,

    [ValidateRange(0, 100000)]
    [int]$WarmupFrames = 16,

    [ValidateRange(0, 2147483647)]
    [int]$RngSeed = 20260804
)

$ErrorActionPreference = "Stop"

$repoRoot = $PSScriptRoot
$executable = Join-Path $repoRoot "build/$Configuration/tauray.exe"

# Keep this catalog aligned with render_native_results.ps1 so that native and
# WSKP output use the same scene files and scene-specific Tauray arguments.
$sceneCatalog = [ordered]@{
    "test" = [pscustomobject]@{
        Path = Join-Path $repoRoot "test/test.glb"
        ResultDirectory = "test"
        Arguments = @()
    }
    "Sponza" = [pscustomobject]@{
        Path = "C:\code\scene\Sponza\glTF\Sponza.gltf"
        ResultDirectory = "Sponza"
        Arguments = @(
            "--camera=SponzaCamera"
            "--envmap=C:\code\scene\main_sponza\main_sponza\textures\kloppenheim_05_4k.hdr"
        )
    }
    "veach-ajar" = [pscustomobject]@{
        Path = "C:\code\scene\VeachAjar_Tauray_GLTF2_GLTF\VeachAjar_Static.gltf"
        ResultDirectory = "veach-ajar"
        Arguments = @()
    }
    "bathroom" = [pscustomobject]@{
        Path = "C:\code\scene\bathroom-tauray\scene-v4-tauray.pbrt"
        ResultDirectory = "bathroom"
        Arguments = @()
    }
    "kitchen" = [pscustomobject]@{
        Path = "C:\code\scene\kitchen-tauray\scene-v4.pbrt"
        ResultDirectory = "kitchen"
        Arguments = @()
    }
    "dining-room" = [pscustomobject]@{
        Path = "C:\code\scene\dining-room-tauray\scene-v4.pbrt"
        ResultDirectory = "dining-room"
        Arguments = @()
    }
    "living-room" = [pscustomobject]@{
        Path = "C:\code\scene\living-room-tauray\scene-v4.pbrt"
        ResultDirectory = "living-room"
        Arguments = @()
    }
    "staircase" = [pscustomobject]@{
        Path = "C:\code\scene\staircase-tauray\scene-v4.pbrt"
        ResultDirectory = "staircase"
        Arguments = @()
    }
    "veach-bidir" = [pscustomobject]@{
        Path = "C:\code\scene\veach-bidir-tauray\scene-v4.pbrt"
        ResultDirectory = "veach-bidir"
        Arguments = @()
    }
    "volumetric-caustic" = [pscustomobject]@{
        Path = "C:\code\scene\volumetric-caustic-tauray\scene-v4.pbrt"
        ResultDirectory = "volumetric-caustic"
        Arguments = @()
    }
    "water-caustic" = [pscustomobject]@{
        Path = "C:\code\scene\water-caustic-tauray\scene-v4.pbrt"
        ResultDirectory = "water-caustic"
        Arguments = @()
    }
}

$modelCatalog = [ordered]@{
    "classroom" = [pscustomobject]@{
        Path = Join-Path $repoRoot "data/wskp/classroom.wskp"
        Parameters = "0.01,1.0,0.2,0.001"
    }
    "livingroom" = [pscustomobject]@{
        Path = Join-Path $repoRoot "data/wskp/livingroom.wskp"
        Parameters = "0.0009,0.04,0.2,0.001"
    }
    "san-miguel" = [pscustomobject]@{
        Path = Join-Path $repoRoot "data/wskp/san-miguel.wskp"
        Parameters = "0.0009,1.0,0.2,0.001"
    }
    "sponza" = [pscustomobject]@{
        Path = Join-Path $repoRoot "data/wskp/sponza.wskp"
        Parameters = "0.0016,0.25,0.2,0.001"
    }
    "sponza-glossy" = [pscustomobject]@{
        Path = Join-Path $repoRoot "data/wskp/sponza-glossy.wskp"
        Parameters = "0.0016,0.25,0.2,0.001"
    }
    "sponza-moving-light" = [pscustomobject]@{
        Path = Join-Path $repoRoot "data/wskp/sponza-moving-light.wskp"
        Parameters = "0.0016,0.25,0.2,0.001"
    }
}

if ($ListScenes) {
    Write-Host "Available scenes:"
    foreach ($name in $sceneCatalog.Keys) {
        Write-Host "  $name -> $($sceneCatalog[$name].Path)"
    }
    return
}

if ($ListModels) {
    Write-Host "Available WSKP models:"
    foreach ($name in $modelCatalog.Keys) {
        Write-Host "  $name -> $($modelCatalog[$name].Path)"
    }
    return
}

if (-not (Test-Path -LiteralPath $executable -PathType Leaf)) {
    throw "Tauray executable not found: $executable"
}

$selectedScene = $sceneCatalog[$SceneName]
if ($null -eq $selectedScene) {
    $availableScenes = $sceneCatalog.Keys -join ", "
    throw "Unknown scene '$SceneName'. Available scenes: $availableScenes"
}

$selectedModelName = $WskpModel
if ($selectedModelName -eq "auto") {
    $sceneModelMap = @{
        "Sponza" = "sponza"
        "living-room" = "livingroom"
    }
    $selectedModelName = $sceneModelMap[$SceneName]
    if ([string]::IsNullOrEmpty($selectedModelName)) {
        $selectedModelName = "classroom"
        Write-Warning (
            "Scene '$SceneName' has no matching pretrained WSKP model; " +
            "using classroom.wskp. Use -WskpModel to override it."
        )
    }
}

$selectedModel = $modelCatalog[$selectedModelName]
if (-not (Test-Path -LiteralPath $selectedModel.Path -PathType Leaf)) {
    throw "WSKP model not found: $($selectedModel.Path)"
}

$scenePath = $selectedScene.Path
if (-not (Test-Path -LiteralPath $scenePath -PathType Leaf)) {
    throw "Scene not found: $scenePath"
}

$resultRoot = Join-Path $repoRoot (
    "result/wskp-denoised/{0}/{1}" -f
        $selectedScene.ResultDirectory,
        $selectedModelName
)
$viewCount = 2
$outputPrefix = "eye_"
$sourceNamePattern = '^{0}(\d+)_(\d+)$' -f [regex]::Escape($outputPrefix)

$commonArguments = @(
    "--denoiser=wskp"
    "--wskp-model=$($selectedModel.Path)"
    "--wskp=$($selectedModel.Parameters)"
    "--samples-per-pixel=1"
    "--accumulation=off"
    "--display=headless"
    "--filetype=png"
    "--frames=$FrameCount"
    "--warmup-frames=$WarmupFrames"
    "--rng-seed=$RngSeed"
    "--width=$Width"
    "--height=$Height"
    "--camera-grid=2,1,0.064,0"
    "--camera-recentering-distance=1"
    "--force-double-sided=on"
    "--tonemap=filmic"
    "--sampler=sobol-z3"
    "--max-ray-depth=8"
    "--sample-point-lights=1"
    "--sample-directional-lights=1"
    "--sample-emissive-triangles=1"
    "--sample-envmap=1"
    "--multiple-importance-sampling=power"
    "--timing=on"
) + @($selectedScene.Arguments)

$renderJobs = @(
    [pscustomobject]@{
        Name = "path-tracer"
        Arguments = @("--renderer=path-tracer")
    }
    [pscustomobject]@{
        Name = "direct"
        Arguments = @("--renderer=direct")
    }
    [pscustomobject]@{
        Name = "restir"
        Arguments = @("--preset=independent-restir")
    }
    [pscustomobject]@{
        Name = "stereo-restir-v2.1-reuse-on"
        Arguments = @("--preset=stereo-restir-v2.1-reuse-on")
    }
)

switch ($Renderer) {
    "comparison" {
        $names = @("restir", "stereo-restir-v2.1-reuse-on")
        $renderJobs = @($renderJobs | Where-Object Name -In $names)
    }
    "independent-restir" {
        $renderJobs = @($renderJobs | Where-Object Name -Eq "restir")
    }
    "stereo-restir-v2.1" {
        $renderJobs = @(
            $renderJobs | Where-Object Name -Eq "stereo-restir-v2.1-reuse-on"
        )
    }
    "path-tracer" {
        $renderJobs = @($renderJobs | Where-Object Name -Eq "path-tracer")
    }
    "direct" {
        $renderJobs = @($renderJobs | Where-Object Name -Eq "direct")
    }
}

foreach ($job in $renderJobs) {
    $outputDirectory = Join-Path $resultRoot $job.Name
    $stagingDirectory = Join-Path $outputDirectory (
        ".render-" + [guid]::NewGuid().ToString("N")
    )
    $timingFile = Join-Path $outputDirectory "timing.log"
    New-Item -ItemType Directory -Path $outputDirectory -Force | Out-Null
    New-Item -ItemType Directory -Path $stagingDirectory -Force | Out-Null

    try {
        $headlessPrefix = Join-Path $stagingDirectory $outputPrefix
        $renderArguments = @($job.Arguments) + $commonArguments + @(
            "--headless=$headlessPrefix"
            "--timing-output=$timingFile"
            $scenePath
        )

        Write-Host (
            "Rendering WSKP-denoised $($job.Name) for scene $SceneName " +
            "with model $selectedModelName ..."
        )
        & $executable @renderArguments

        if ($LASTEXITCODE -ne 0) {
            throw "WSKP rendering failed with exit code $LASTEXITCODE."
        }

        if (-not (Test-Path -LiteralPath $timingFile -PathType Leaf) -or
            (Get-Item -LiteralPath $timingFile).Length -eq 0) {
            throw "WSKP rendering did not produce timing data: $timingFile"
        }

        $images = @(
            Get-ChildItem -LiteralPath $stagingDirectory -File -Filter "$outputPrefix*.png"
        )
        $expectedImageCount = $FrameCount * $viewCount
        if ($images.Count -ne $expectedImageCount) {
            throw (
                "WSKP rendering produced $($images.Count) PNG files; " +
                "expected $expectedImageCount."
            )
        }

        $moves = foreach ($image in $images) {
            if ($image.BaseName -notmatch $sourceNamePattern) {
                throw "Unexpected output filename: $($image.Name)"
            }

            $view = [int]$Matches[1]
            $frame = [int]$Matches[2]
            if ($view -ge $viewCount -or $frame -ge $FrameCount) {
                throw "Output index is out of range: $($image.Name)"
            }

            [pscustomobject]@{
                Source = $image.FullName
                Destination = Join-Path $outputDirectory (
                    "{0}{1}_{2}.png" -f $outputPrefix, $frame, $view
                )
            }
        }

        Get-ChildItem -LiteralPath $outputDirectory -File -Filter "$outputPrefix*.png" |
            Remove-Item -Force
        foreach ($move in $moves) {
            Move-Item -LiteralPath $move.Source -Destination $move.Destination
        }

        [ordered]@{
            scene = $SceneName
            scene_arguments = @($selectedScene.Arguments)
            method = $job.Name
            denoiser = "wskp"
            wskp_model = $selectedModelName
            wskp_parameters = $selectedModel.Parameters
            width = $Width
            height = $Height
            views = $viewCount
            frames = $FrameCount
            warmup_frames = $WarmupFrames
            rng_seed = $RngSeed
            ipd = 0.064
            recentering_distance = 1
            tonemap = "filmic"
            filetype = "png"
        } | ConvertTo-Json | Set-Content -LiteralPath (
            Join-Path $outputDirectory "metadata.json"
        ) -Encoding utf8

        Write-Host (
            "Saved $expectedImageCount WSKP-denoised images and timing data to " +
            $outputDirectory
        )
    }
    finally {
        # Tauray writes only files into this unique staging directory.
        Get-ChildItem -LiteralPath $stagingDirectory -File -ErrorAction SilentlyContinue |
            Remove-Item -Force -ErrorAction SilentlyContinue
        Remove-Item -LiteralPath $stagingDirectory -Force -ErrorAction SilentlyContinue
    }
}

Write-Host "All requested WSKP-denoised renders completed."
