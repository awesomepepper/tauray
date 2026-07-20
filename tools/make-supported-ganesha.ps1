param(
    [Parameter(Mandatory=$true)][string]$Source,
    [Parameter(Mandatory=$true)][string]$Output
)

$sourcePath = (Resolve-Path -LiteralPath $Source).Path
$outputPath = [System.IO.Path]::GetFullPath($Output)
if ($sourcePath -eq $outputPath) {
    throw "Output must be a copy; the downloaded official scene is never modified in place."
}

$text = [System.IO.File]::ReadAllText($sourcePath)
$text = $text.Replace('Material "coateddiffuse"', 'Material "diffuse"')
$text = [regex]::Replace($text, '(?m)^\s*"bool remaproughness".*(?:\r?\n)?', '')
$text = [regex]::Replace($text, '(?m)^\s*"float [uv]roughness".*(?:\r?\n)?', '')
[System.IO.Directory]::CreateDirectory([System.IO.Path]::GetDirectoryName($outputPath)) | Out-Null
[System.IO.File]::WriteAllText($outputPath, $text)
Write-Host "Wrote strict supported-subset copy to $outputPath"
