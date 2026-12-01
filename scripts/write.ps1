[CmdletBinding(DefaultParameterSetName='Inline')]
param(
    [Parameter(Mandatory,ParameterSetName='Inline',Position=0)][AllowEmptyString()][string]$Text,
    [Parameter(Mandatory,ParameterSetName='File')][string]$TextFile,
    [string]$Title,
    [int]$Pages,
    [long]$Seed,
    [string[]]$Photos,
    [string]$Samples,
    [string]$OutputDir,
    [string]$ProjectRoot
)
$ErrorActionPreference = 'Stop'
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)

if (-not $ProjectRoot) { $ProjectRoot = $env:PERSONAL_INK_PROJECT }
if (-not $ProjectRoot) { $ProjectRoot = Split-Path -Parent $PSScriptRoot }
$inkPython = $env:PERSONAL_INK_PYTHON
if (-not $inkPython) {
    $inkPython = (Get-Command python -CommandType Application -ErrorAction SilentlyContinue |
        Where-Object Source -NotLike '*\Microsoft\WindowsApps\python.exe' | Select-Object -First 1).Source
}
if (-not $inkPython -or -not (Test-Path -LiteralPath $inkPython -PathType Leaf)) {
    throw '找不到本机笔迹推理环境。请用 PERSONAL_INK_PYTHON 指向已配置的 Python。'
}

$request = @{project=$ProjectRoot}
if ($PSCmdlet.ParameterSetName -eq 'File') {
    $request.file = (Resolve-Path -LiteralPath $TextFile).ProviderPath
} else {
    $request.text = $Text
}
if ($PSBoundParameters.ContainsKey('Seed')) { $request.seed = $Seed }
if ($PSBoundParameters.ContainsKey('Pages')) { $request.pages = $Pages }
if ($Photos) { $request.photos = @($Photos) }
if ($Title) { $request.title = $Title }
if ($Samples) { $request.samples = (Resolve-Path -LiteralPath $Samples).ProviderPath }
if ($OutputDir) { $request.output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDir) }
$request.project = (Resolve-Path -LiteralPath $ProjectRoot).ProviderPath
$previousEncoding = [Console]::OutputEncoding
try {
    [Console]::OutputEncoding = $OutputEncoding
    $request | ConvertTo-Json -Compress | & $inkPython -B -X utf8 (Join-Path $PSScriptRoot 'manuscript.py')
    $inkExit = $LASTEXITCODE
} finally {
    [Console]::OutputEncoding = $previousEncoding
}
exit $inkExit
