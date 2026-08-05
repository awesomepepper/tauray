[CmdletBinding()]
param(
    [Alias("Scene")]
    [string[]]$SceneName = @("Sponza", "living-room"),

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

    [ValidateSet("Debug", "Release")]
    [string]$Configuration = "Release",

    [ValidateRange(1, 100000)]
    [int]$FrameCount = 50,

    [ValidateRange(0, 100000)]
    [int]$WarmupFrames = 16,

    [ValidateRange(1, 16384)]
    [int]$Width = 1280,

    [ValidateRange(1, 16384)]
    [int]$Height = 720,

    [ValidateRange(0, 2147483647)]
    [int]$RngSeed = 20260804,

    [ValidateRange(1, 1048576)]
    [int]$ReferenceSpp = 16384,

    [ValidateRange(0, 2147483647)]
    [int]$ReferenceSeed = 900001,

    [switch]$ForceGroundTruth,

    [switch]$AnalyzeOnly
)

$ErrorActionPreference = "Stop"
$repoRoot = $PSScriptRoot
$nativeScript = Join-Path $repoRoot "render_native_results.ps1"
$wskpScript = Join-Path $repoRoot "render_wskp_results.ps1"
$analysisScript = Join-Path $repoRoot "tools/analyze_restir_wskp_results.py"

if ($SceneName.Count -gt 1 -and $WskpModel -ne "auto") {
    throw "Use -WskpModel auto when running multiple scenes."
}

$sceneModelMap = @{
    "Sponza" = "sponza"
    "living-room" = "livingroom"
}

$python = Get-Command py -ErrorAction SilentlyContinue
if ($null -eq $python) {
    $python = Get-Command python -ErrorAction Stop
}

foreach ($currentScene in $SceneName) {
    $currentModel = $WskpModel
    if ($currentModel -eq "auto") {
        $currentModel = $sceneModelMap[$currentScene]
        if ([string]::IsNullOrEmpty($currentModel)) {
            $currentModel = "classroom"
        }
    }

    Write-Host (
        "=== ReSTIR/WSKP experiment: {0} + {1}.wskp ===" -f
            $currentScene,
            $currentModel
    )

    if (-not $AnalyzeOnly) {
        $referenceArguments = @{
            SceneName = $currentScene
            GroundTruth = $true
            Configuration = $Configuration
            Width = $Width
            Height = $Height
            ReferenceSpp = $ReferenceSpp
            ReferenceSeed = $ReferenceSeed
        }
        if ($ForceGroundTruth) {
            $referenceArguments.ForceGroundTruth = $true
        }
        & $nativeScript @referenceArguments

        & $nativeScript `
            -SceneName $currentScene `
            -Method comparison `
            -Configuration $Configuration `
            -FrameCount $FrameCount `
            -WarmupFrames $WarmupFrames `
            -Width $Width `
            -Height $Height `
            -RngSeed $RngSeed

        & $wskpScript `
            -SceneName $currentScene `
            -WskpModel $currentModel `
            -Renderer comparison `
            -Configuration $Configuration `
            -FrameCount $FrameCount `
            -WarmupFrames $WarmupFrames `
            -Width $Width `
            -Height $Height `
            -RngSeed $RngSeed
    }

    if ($python.Name -eq "py.exe") {
        & $python.Source -3 $analysisScript `
            --scene $currentScene `
            --wskp-model $currentModel `
            --warmup-frames $WarmupFrames
    }
    else {
        & $python.Source $analysisScript `
            --scene $currentScene `
            --wskp-model $currentModel `
            --warmup-frames $WarmupFrames
    }
    if ($LASTEXITCODE -ne 0) {
        throw (
            "Result analysis failed for scene '{0}' with exit code {1}." -f
                $currentScene,
                $LASTEXITCODE
        )
    }
}
