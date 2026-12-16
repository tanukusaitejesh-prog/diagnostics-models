# Starts the six model servers on this laptop, each in its own minimized window, then opens the page.
#
#   start.cmd               (or: powershell -ExecutionPolicy Bypass -File start.ps1)
#   stop.cmd                (or: ... start.ps1 -Stop)
#   start.ps1 -NoPage       starts the models without opening the page
#
# Closing a server's window stops that server. Servers listen on 127.0.0.1 only, so nothing is
# reachable from other machines. A model already running on its port is left alone.
param([switch]$Stop, [switch]$NoPage)

$Root    = $PSScriptRoot
# What is not in the repository lives in the runtime folder that setup.ps1 fills: the Python environment,
# the depression weights, the Hugging Face cache, PACE-ASD and MS-G3D.
$Runtime = if ($env:DIAG_RUNTIME) { $env:DIAG_RUNTIME } else { Join-Path $HOME 'diag-runtime' }
$Venv    = Join-Path $Runtime 'venv\Scripts\python.exe'   # one environment for five of them (requirements-libraries.txt)
$VenvMri = Join-Path $Runtime 'venv-mri\Scripts\python.exe'   # MRI's own: its model needs scikit-learn 1.9.1, the others 1.6.1
# A machine-wide PYTHONPATH or PYTHONHOME from another Python install would be put in front of the
# environment's own paths. The servers inherit this shell's environment, so drop both here.
Remove-Item Env:PYTHONPATH, Env:PYTHONHOME -ErrorAction SilentlyContinue
# CPU threads per server. The math libraries reserve memory for every thread they may use; with the
# default (12 here) the five servers reserved over 5 GB for under 0.5 GB of real use, which filled
# the page file and the disk. Two threads each also keeps five servers from fighting over 6 cores.
$Threads = 2

$Models = @(
    @{ Name = 'depression-speech'; Port = 8001; Dir = 'depression\speech';       Py = $Venv
       Env = @{ MODEL_DIR = "$Runtime\weights\depression-speech"; HF_HOME = "$Runtime\hf" } },
    @{ Name = 'schizoeye';         Port = 8002; Dir = 'schizophrenia\schizoeye'; Py = $Venv
       Env = @{ MODEL_DIR = "$Root\weights\schizoeye" } },
    @{ Name = 'gait-pace';         Port = 8003; Dir = 'asd\gait-pace';           Py = $Venv
       Env = @{ MODEL_DIR = "$Runtime\PACE-ASD" } },
    @{ Name = 'gait-skeletal';     Port = 8004; Dir = 'asd\gait-skeletal';       Py = $Venv
       Env = @{ MODEL_DIR = "$Root\weights\gait-skeletal"; MSG3D_DIR = "$Runtime\ms-g3d" } },
    @{ Name = 'asd-eye';           Port = 8005; Dir = 'asd\eye';                 Py = $Venv
       Env = @{} },  # model file is in the folder
    @{ Name = 'asd-mri';           Port = 8006; Dir = 'asd\mri';                 Py = $VenvMri
       Env = @{ MODEL_DIR = "$Runtime\mri-fusion" } }
)

# Returns the id of the process listening on the port, or nothing.
# netstat answers in well under a second. Get-NetTCPConnection, used before, took about 15 s for a free port
# on a laptop with a few thousand open connections, and in a restricted shell it could return nothing
# without an error, so stop.cmd reported running servers as not running.
function Get-Listener([int]$Port) {
    foreach ($line in (netstat -ano -p TCP)) {
        if ($line -match "^\s*TCP\s+\S+:$Port\s+\S+\s+LISTENING\s+(\d+)") { return [int]$Matches[1] }
    }
}

if ($Stop) {
    foreach ($m in $Models) {
        $procId = Get-Listener $m.Port
        if ($procId) {
            # Also close the server's window: the cmd.exe that start.ps1 opened for it. The venv's python.exe is
            # a launcher that starts the real Python as its child, so the window is the listener's grandparent.
            # Find it before stopping anything, while the chain still exists.
            $window = $null; $id = $procId
            for ($k = 0; $k -lt 3 -and -not $window; $k++) {
                try { $id = (Get-CimInstance Win32_Process -Filter "ProcessId = $id" -ErrorAction Stop).ParentProcessId } catch { break }
                $p = if ($id) { Get-Process -Id $id -ErrorAction SilentlyContinue }
                if (-not $p) { break }
                if ($p.ProcessName -eq 'cmd') { $window = $id } elseif ($p.ProcessName -ne 'python') { break }
            }
            Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
            if ($window) { Stop-Process -Id $window -Force -ErrorAction SilentlyContinue }
            # Say "stopped" only once the port is free.
            $until = (Get-Date).AddSeconds(5)
            while ((Get-Listener $m.Port) -and (Get-Date) -lt $until) { Start-Sleep -Milliseconds 250 }
            if (Get-Listener $m.Port) {
                Write-Host ("STILL RUNNING {0,-13} :{1}  process {2} could not be stopped: close its window" -f $m.Name, $m.Port, $procId) -ForegroundColor Yellow
            } else {
                Write-Host ("stopped  {0,-18} :{1}" -f $m.Name, $m.Port)
            }
        } else {
            Write-Host ("not running {0,-15} :{1}" -f $m.Name, $m.Port)
        }
    }
    return
}

# ---- start
$launched = [System.Collections.ArrayList]@()   # the models to wait for: started now, or already running
foreach ($m in $Models) {
    if (Get-Listener $m.Port) { Write-Host ("running  {0,-18} :{1} (left as is)" -f $m.Name, $m.Port); [void]$launched.Add($m); continue }
    $missing = @($m.Py) + @($m.Env.Values) | Where-Object { -not $_ -or -not (Test-Path $_) }
    if ($missing) { Write-Host ("SKIPPED  {0,-18} missing: {1} (run setup.cmd first)" -f $m.Name, ($missing -join ', ')) -ForegroundColor Yellow; continue }
    [void]$launched.Add($m)

    # Child processes inherit this shell's environment, so set it per model and clear the last model's values.
    foreach ($k in 'MODEL_DIR', 'HF_HOME', 'MSG3D_DIR') { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
    $env:PORT = [string]$m.Port
    $env:HOST = '127.0.0.1'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:PYTHONIOENCODING = 'utf-8'
    $env:MPLCONFIGDIR = "$Runtime\mpl"
    foreach ($k in 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS') { Set-Item "Env:$k" ([string]$Threads) }
    foreach ($k in $m.Env.Keys) { Set-Item "Env:$k" $m.Env[$k] }

    # cmd /k keeps the window open if the server stops, so its error stays readable.
    $cmd = "/k title {0} :{1} & `"{2}`" app.py" -f $m.Name, $m.Port, $m.Py
    Start-Process cmd.exe -ArgumentList $cmd -WorkingDirectory (Join-Path $Root $m.Dir) -WindowStyle Minimized
    Write-Host ("started  {0,-18} :{1}" -f $m.Name, $m.Port)
}

if (-not $NoPage) {
    Start-Process (Join-Path $Root 'frontend\index.html')
    Write-Host "`nOpened frontend\index.html. Waiting for the models to load (the page shows each one as it gets ready)..."
} else {
    Write-Host "`nWaiting for the models to load..."
}

$deadline = (Get-Date).AddMinutes(5)
$pending = [System.Collections.ArrayList]@($launched)
while ($pending.Count -and (Get-Date) -lt $deadline) {
    foreach ($m in @($pending)) {
        try {
            $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 "http://127.0.0.1:$($m.Port)/health"
            if ($r.StatusCode -eq 200) { Write-Host ("ready    {0,-18} :{1}" -f $m.Name, $m.Port) -ForegroundColor Green; [void]$pending.Remove($m) }
        } catch { }
    }
    if ($pending.Count) { Start-Sleep -Seconds 2 }
}
foreach ($m in $pending) { Write-Host ("NOT READY {0,-17} :{1}  open its window to see why" -f $m.Name, $m.Port) -ForegroundColor Yellow }
if (-not $pending.Count) { Write-Host ("`n{0} of {1} models are ready. Run stop.cmd to stop them." -f $launched.Count, $Models.Count) }
