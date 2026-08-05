[CmdletBinding()]
param(
    [Alias("Scene")]
    [string]$SceneName = "test",

    [switch]$ListScenes,

    [switch]$GroundTruth,

    [switch]$ForceGroundTruth,

    [ValidateSet(
        "comparison",
        "all",
        "independent-restir",
        "stereo-restir-v2.1"
    )]
    [string]$Method = "comparison",

    [ValidateSet("Debug", "Release")]
    [string]$Configuration = "Release",

    [ValidateRange(1, 100000)]
    [int]$FrameCount = 50,

    [ValidateRange(0, 100000)]
    [int]$WarmupFrames = 16,

    [ValidateRange(0, 2147483647)]
    [int]$RngSeed = 20260804,

    [ValidateRange(1, 1048576)]
    [int]$ReferenceSpp = 16384,

    [ValidateRange(0, 2147483647)]
    [int]$ReferenceSeed = 900001,

    [ValidateRange(1, 16384)]
    [int]$Width = 1280,

    [ValidateRange(1, 16384)]
    [int]$Height = 720
)

$ErrorActionPreference = "Stop"

$repoRoot = $PSScriptRoot
$executable = Join-Path $repoRoot "build/$Configuration/tauray.exe"

# Add future scenes here. Each scene gets its own directory under
# result/native-undenoised/.
# Scene-specific Tauray options can be added to the Arguments array.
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

if ($ListScenes) {
    Write-Host "Available scenes:"
    foreach ($name in $sceneCatalog.Keys) {
        Write-Host "  $name -> $($sceneCatalog[$name].Path)"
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

if ($GroundTruth) {
    if (-not (Test-Path -LiteralPath $selectedScene.Path -PathType Leaf)) {
        throw "Ground-truth scene file not found: $($selectedScene.Path)"
    }

    $referenceDirectory = Join-Path $repoRoot (
        "reference/stereo/" + $selectedScene.ResultDirectory
    )
    $referenceFiles = @(
        (Join-Path $referenceDirectory "eye_0.png"),
        (Join-Path $referenceDirectory "eye_1.png")
    )
    $hasReference = @(
        $referenceFiles | Where-Object {
            (Test-Path -LiteralPath $_ -PathType Leaf) -and
            (Get-Item -LiteralPath $_).Length -gt 0
        }
    ).Count -eq 2
    $referenceMetadataPath = Join-Path $referenceDirectory "metadata.json"
    if ($hasReference -and
        (Test-Path -LiteralPath $referenceMetadataPath -PathType Leaf)) {
        try {
            $referenceMetadata = Get-Content -LiteralPath $referenceMetadataPath -Raw |
                ConvertFrom-Json
            $metadataSceneArguments = @($referenceMetadata.scene_arguments)
            $expectedSceneArguments = @($selectedScene.Arguments)
            $sceneArgumentsMatch =
                $metadataSceneArguments.Count -eq $expectedSceneArguments.Count
            if ($sceneArgumentsMatch -and $expectedSceneArguments.Count -gt 0) {
                $sceneArgumentsMatch = $null -eq (Compare-Object `
                    -ReferenceObject $metadataSceneArguments `
                    -DifferenceObject $expectedSceneArguments)
            }
            $hasReference =
                $referenceMetadata.scene -eq $SceneName -and
                $referenceMetadata.width -eq $Width -and
                $referenceMetadata.height -eq $Height -and
                $referenceMetadata.samples_per_pixel -eq $ReferenceSpp -and
                $referenceMetadata.rng_seed -eq $ReferenceSeed -and
                $sceneArgumentsMatch
        }
        catch {
            $hasReference = $false
        }
    }
    else {
        $hasReference = $false
    }
    if (-not $ForceGroundTruth -and $hasReference) {
        Write-Host "Skipping existing stereo ground truth: $referenceDirectory"
        return
    }

    New-Item -ItemType Directory -Path $referenceDirectory -Force | Out-Null
    $stagingDirectory = Join-Path $referenceDirectory (
        ".render-" + [guid]::NewGuid().ToString("N")
    )
    New-Item -ItemType Directory -Path $stagingDirectory -Force | Out-Null
    try {
        $headlessPrefix = Join-Path $stagingDirectory "eye_"
        $arguments = @(
            "--preset=reference"
            "--samples-per-pixel=$ReferenceSpp"
            "--rng-seed=$ReferenceSeed"
            "--frames=1"
            "--progress=on"
            "--force-double-sided=on"
            "--headless=$headlessPrefix"
            "--filetype=png"
            "--width=$Width"
            "--height=$Height"
            "--camera-grid=2,1,0.064,0"
            "--camera-recentering-distance=1"
            "--tonemap=filmic"
        ) + @($selectedScene.Arguments) + @($selectedScene.Path)

        Write-Host "Rendering stereo ground truth for $SceneName ..."
        & $executable @arguments
        if ($LASTEXITCODE -ne 0) {
            throw "Ground-truth rendering failed with exit code $LASTEXITCODE."
        }
        for ($view = 0; $view -lt 2; $view++) {
            $source = Join-Path $stagingDirectory ("eye_{0}_0.png" -f $view)
            if (-not (Test-Path -LiteralPath $source -PathType Leaf) -or
                (Get-Item -LiteralPath $source).Length -eq 0) {
                throw "Ground-truth rendering did not produce: $source"
            }
            Move-Item -LiteralPath $source -Destination $referenceFiles[$view] -Force
        }
        [ordered]@{
            scene = $SceneName
            scene_arguments = @($selectedScene.Arguments)
            width = $Width
            height = $Height
            views = 2
            ipd = 0.064
            recentering_distance = 1
            samples_per_pixel = $ReferenceSpp
            rng_seed = $ReferenceSeed
            tonemap = "filmic"
            filetype = "png"
        } | ConvertTo-Json | Set-Content -LiteralPath (
            Join-Path $referenceDirectory "metadata.json"
        ) -Encoding utf8
        Write-Host "Saved stereo ground truth to $referenceDirectory"
    }
    finally {
        Get-ChildItem -LiteralPath $stagingDirectory -File -ErrorAction SilentlyContinue |
            Remove-Item -Force -ErrorAction SilentlyContinue
        Remove-Item -LiteralPath $stagingDirectory -Force -ErrorAction SilentlyContinue
    }
    return
}

$scenePath = $selectedScene.Path
$resultRoot = Join-Path $repoRoot (
    "result/native-undenoised/" + $selectedScene.ResultDirectory
)

$viewCount = 2
$outputPrefix = "eye_"
$sourceNamePattern = '^{0}(\d+)_(\d+)$' -f [regex]::Escape($outputPrefix)

$commonArguments = @(
    "--display=headless"
    "--denoiser=none"
    "--filetype=png"
    "--frames=$frameCount"
    "--warmup-frames=$WarmupFrames"
    "--rng-seed=$RngSeed"
    "--width=$Width"
    "--height=$Height"
    "--camera-grid=2,1,0.064,0"
    "--camera-recentering-distance=1"
    "--timing=on"
)

$renderJobs = @(
    # This job is the like-for-like, non-denoised baseline for
    # render_wskp_results.ps1.
    [pscustomobject]@{
        Name = "path-tracer"
        Arguments = @(
            "--renderer=path-tracer"
            "--samples-per-pixel=1"
            "--accumulation=off"
            "--force-double-sided=on"
            "--tonemap=filmic"
            "--sampler=sobol-z3"
            "--max-ray-depth=8"
            "--sample-point-lights=1"
            "--sample-directional-lights=1"
            "--sample-emissive-triangles=1"
            "--sample-envmap=1"
            "--multiple-importance-sampling=power"
        )
    }
    [pscustomobject]@{
        Name = "restir"
        Arguments = @("--preset=independent-restir")
    }
    [pscustomobject]@{
        Name = "stereo-restir"
        Arguments = @("--preset=stereo-restir")
    }
    [pscustomobject]@{
        Name = "stereo-restir-v2"
        Arguments = @("--preset=stereo-restir-v2")
    }
    [pscustomobject]@{
        Name = "stereo-restir-v2.1-reuse-on"
        Arguments = @("--preset=stereo-restir-v2.1-reuse-on")
    }
    [pscustomobject]@{
        Name = "stereo-restir-v2.1-reuse-off"
        Arguments = @("--preset=stereo-restir-v2.1-reuse-off")
    }
)

$comparisonNames = @("restir", "stereo-restir-v2.1-reuse-on")
switch ($Method) {
    "comparison" {
        $renderJobs = @($renderJobs | Where-Object Name -In $comparisonNames)
    }
    "independent-restir" {
        $renderJobs = @($renderJobs | Where-Object Name -Eq "restir")
    }
    "stereo-restir-v2.1" {
        $renderJobs = @(
            $renderJobs | Where-Object Name -Eq "stereo-restir-v2.1-reuse-on"
        )
    }
}

if (-not (Test-Path -LiteralPath $scenePath -PathType Leaf)) {
    throw "Scene not found: $scenePath"
}

New-Item -ItemType Directory -Path $resultRoot -Force | Out-Null

foreach ($job in $renderJobs) {
    $outputDirectory = Join-Path $resultRoot $job.Name
    $stagingDirectory = Join-Path $outputDirectory (".render-" + [guid]::NewGuid().ToString("N"))
    $timingFile = Join-Path $outputDirectory "timing.log"
    New-Item -ItemType Directory -Path $outputDirectory -Force | Out-Null
    New-Item -ItemType Directory -Path $stagingDirectory -Force | Out-Null

    try {
        $headlessPrefix = Join-Path $stagingDirectory $outputPrefix
        $arguments = @($job.Arguments) + $commonArguments + @($selectedScene.Arguments) + @(
            "--headless=$headlessPrefix"
            "--timing-output=$timingFile"
            $scenePath
        )

        Write-Host "Rendering $($job.Name) with scene $SceneName ..."
        & $executable @arguments

        if ($LASTEXITCODE -ne 0) {
            throw "Rendering $($job.Name) failed with exit code $LASTEXITCODE."
        }

        if (-not (Test-Path -LiteralPath $timingFile -PathType Leaf) -or
            (Get-Item -LiteralPath $timingFile).Length -eq 0) {
            throw "Rendering $($job.Name) did not produce timing data: $timingFile"
        }

        $images = @(Get-ChildItem -LiteralPath $stagingDirectory -File -Filter "$outputPrefix*.png")
        $expectedImageCount = $frameCount * $viewCount
        if ($images.Count -ne $expectedImageCount) {
            throw "Rendering $($job.Name) produced $($images.Count) PNG files; expected $expectedImageCount."
        }

        $moves = foreach ($image in $images) {
            if ($image.BaseName -notmatch $sourceNamePattern) {
                throw "Unexpected output filename: $($image.Name)"
            }

            $view = [int]$Matches[1]
            $frame = [int]$Matches[2]
            if ($view -ge $viewCount -or $frame -ge $frameCount) {
                throw "Output index is out of range: $($image.Name)"
            }

            [pscustomobject]@{
                Source = $image.FullName
                Destination = Join-Path $outputDirectory ("{0}{1}_{2}.png" -f $outputPrefix, $frame, $view)
            }
        }

        Get-ChildItem -LiteralPath $outputDirectory -File -Filter "$outputPrefix*.png" |
            Remove-Item -Force
        foreach ($move in $moves) {
            if (Test-Path -LiteralPath $move.Destination -PathType Leaf) {
                Remove-Item -LiteralPath $move.Destination -Force
            }
            Move-Item -LiteralPath $move.Source -Destination $move.Destination
        }

        [ordered]@{
            scene = $SceneName
            scene_arguments = @($selectedScene.Arguments)
            method = $job.Name
            denoiser = "none"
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

        Write-Host "Saved $expectedImageCount images and timing data to $outputDirectory"
    }
    finally {
        # Tauray writes only files into this unique staging directory.
        Get-ChildItem -LiteralPath $stagingDirectory -File -ErrorAction SilentlyContinue |
            Remove-Item -Force -ErrorAction SilentlyContinue
        Remove-Item -LiteralPath $stagingDirectory -Force -ErrorAction SilentlyContinue
    }
}

Write-Host "All native undenoised renders completed."
