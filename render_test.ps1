[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"

$repoRoot = $PSScriptRoot
$executable = Join-Path $repoRoot "build/Debug/tauray.exe"
$scene = Join-Path $repoRoot "test/test.glb"
$resultRoot = Join-Path $repoRoot "result/test"

$frameCount = 30
$viewCount = 2
$outputPrefix = "eye_"
$sourceNamePattern = '^{0}(\d+)_(\d+)$' -f [regex]::Escape($outputPrefix)

$commonArguments = @(
    "--display=headless"
    "--filetype=png"
    "--frames=$frameCount"
    "--width=1280"
    "--height=720"
    "--camera-grid=2,1,0.064,0"
    "--camera-recentering-distance=1"
    "--timing=on"
)

# Renderer-specific options are kept separate so each run can be adjusted
# independently without duplicating the shared render settings.
$renderJobs = @(
    [pscustomobject]@{
        Name = "restir"
        Arguments = @(
            "--renderer=restir"
            "--max-ray-depth=3"
            "--restir.shift-mapping-type=hybrid-shift"
        )
    }
    [pscustomobject]@{
        Name = "stereo-restir"
        Arguments = @("--preset=stereo-restir")
    }
    [pscustomobject]@{
        Name = "stereo-restir-v2"
        Arguments = @("--preset=stereo-restir-v2")
    }
)

if (-not (Test-Path -LiteralPath $executable -PathType Leaf)) {
    throw "Tauray executable not found: $executable"
}

if (-not (Test-Path -LiteralPath $scene -PathType Leaf)) {
    throw "Scene not found: $scene"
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
        $arguments = @($job.Arguments) + $commonArguments + @(
            "--headless=$headlessPrefix"
            "--timing-output=$timingFile"
            $scene
        )

        Write-Host "Rendering $($job.Name) ..."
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

        foreach ($move in $moves) {
            if (Test-Path -LiteralPath $move.Destination -PathType Leaf) {
                Remove-Item -LiteralPath $move.Destination -Force
            }
            Move-Item -LiteralPath $move.Source -Destination $move.Destination
        }

        Write-Host "Saved $expectedImageCount images and timing data to $outputDirectory"
    }
    finally {
        # Tauray writes only files into this unique staging directory.
        Get-ChildItem -LiteralPath $stagingDirectory -File -ErrorAction SilentlyContinue |
            Remove-Item -Force -ErrorAction SilentlyContinue
        Remove-Item -LiteralPath $stagingDirectory -Force -ErrorAction SilentlyContinue
    }
}

Write-Host "All renders completed."
