param(
    [Parameter(Mandatory=$true)][string]$Batch,
    [string]$Python = '',
    [int]$Port = 8767,
    [int]$SpotAuditEvery = 100
)
$ErrorActionPreference = 'Stop'
if (-not $Python) {
    if ($env:MCGEN_PYTHON -and (Test-Path $env:MCGEN_PYTHON)) {
        $Python = $env:MCGEN_PYTHON
    } else {
        $cmd = Get-Command python -ErrorAction SilentlyContinue
        if (-not $cmd) { throw 'Specify -Python <path-to-python.exe> or set MCGEN_PYTHON' }
        $Python = $cmd.Source
    }
}
$HubWorkspace = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$HubBatch = (Resolve-Path $Batch).Path
$HubRuntime = Join-Path $HubBatch 'hub_runtime'
$HubSupervisor = Join-Path $HubWorkspace 'work/mcgen_service_supervisor.py'
if (Test-Path (Join-Path $HubRuntime 'supervisor_process.json')) {
    $HubState = Get-Content (Join-Path $HubRuntime 'supervisor_process.json') -Raw | ConvertFrom-Json
    $HubExisting = Get-CimInstance Win32_Process -Filter "ProcessId=$($HubState.pid)"
    if ($HubExisting -and $HubExisting.CommandLine.Contains($HubSupervisor)) {
        Write-Output ('Existing detached supervisor PID ' + $HubState.pid)
        exit 0
    }
}
if (Test-Path (Join-Path $HubRuntime 'supervisor.stop')) {
    throw 'Remove the explicit supervisor.stop marker before starting again'
}
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    throw 'Hub port is already in use by an unmanaged service; choose a different port'
}
$HubStartup = New-CimInstance -CimClass (Get-CimClass Win32_ProcessStartup) -ClientOnly -Property @{ShowWindow=[uint16]0}
$HubCommand = '"' + $Python + '" -X utf8 "' + $HubSupervisor + '" --batch "' + $HubBatch + '" --port ' + $Port + ' --spot-audit-every ' + $SpotAuditEvery
$HubCreated = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$HubCommand;CurrentDirectory=$HubWorkspace;ProcessStartupInformation=$HubStartup}
if ($HubCreated.ReturnValue -ne 0) {
    throw ('WMI process creation failed: ' + $HubCreated.ReturnValue)
}
Write-Output ('Detached supervisor PID ' + $HubCreated.ProcessId + '; private configuration in ' + $HubRuntime)
