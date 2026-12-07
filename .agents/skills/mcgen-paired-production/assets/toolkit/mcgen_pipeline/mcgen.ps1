param([string]$Python = '')
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    $env:PYTHONIOENCODING = 'utf-8'
    if (-not $Python) {
        if ($env:MCGEN_PYTHON -and (Test-Path $env:MCGEN_PYTHON)) {
            $Python = $env:MCGEN_PYTHON
        } else {
            $Python = 'python'
        }
    }
    & $Python -m mcgen_pipeline @args
    $pipelineExitCode = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $pipelineExitCode
