param(
    [Parameter(Mandatory)]
    [string]$Media,
    [ValidateSet('complete', 'no_visual', 'no_audio', 'no_text')]
    [string]$Condition = 'complete',
    [string]$Transcript,
    [string]$Output
)

$ErrorActionPreference = 'Stop'
$project = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).ProviderPath
$release = Join-Path $project '.runtime\publish\qwen-review-guard-release'
if (-not (Test-Path -LiteralPath (Join-Path $release 'scripts\desktop_light_mer_runtime.py') -PathType Leaf)) {
    $release = $project
}
$assets = Join-Path $project '.runtime\light-mer-stage2\assets'
$python = Join-Path $project '.runtime\chsims-teacher\venv\Scripts\python.exe'
$source = (Resolve-Path -LiteralPath $Media).ProviderPath
if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { throw 'Media path must be a file.' }
if (-not (Test-Path -LiteralPath $python -PathType Leaf) -or
    -not (Test-Path -LiteralPath (Join-Path $assets 'manifest.json') -PathType Leaf) -or
    -not (Test-Path -LiteralPath (Join-Path $release 'scripts\desktop_light_mer_runtime.py') -PathType Leaf)) {
    throw 'The local Light-MER assets, CUDA environment or desktop code are missing.'
}
if (-not $Output) {
    $Output = Join-Path $project ("reports\light-mer-" + (Get-Date -Format 'yyyyMMdd-HHmmss-fff') + ".json")
}
$destination = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
if ([IO.Path]::GetExtension($destination) -ine '.json' -or $destination -ieq $source -or
    (Test-Path -LiteralPath $destination)) {
    throw 'Choose a new JSON output path.'
}
if ($Condition -eq 'no_text' -and $Transcript) { throw 'Do not supply a transcript for no_text.' }
$options = @(
    '-m', 'scripts.desktop_light_mer_runtime',
    '--media', $source, '--assets', $assets, '--condition', $Condition,
    '--device', 'cuda', '--subtitle-mode', 'parallel', '--output', $destination
)
if ($Transcript) {
    $options += @('--transcript', (Resolve-Path -LiteralPath $Transcript).ProviderPath)
}
$previousState = $env:EMOTION_ASSISTANT_STATE_ROOT
Push-Location -LiteralPath $release
try {
    $env:EMOTION_ASSISTANT_STATE_ROOT = $project
    & $python @options
    if ($LASTEXITCODE -ne 0) { throw "Light-MER worker exited with code $LASTEXITCODE." }
    $result = Get-Content -Raw -LiteralPath $destination | ConvertFrom-Json
    if ($result.status -ne 'ok') {
        throw ("Light-MER status " + $result.status + ". Result file " + $destination)
    }
    Write-Output $destination
} finally {
    Pop-Location
    $env:EMOTION_ASSISTANT_STATE_ROOT = $previousState
}
