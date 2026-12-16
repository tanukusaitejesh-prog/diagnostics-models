# One-time setup on a new laptop. Run setup.cmd (or: powershell -ExecutionPolicy Bypass -File setup.ps1).
#
# Needs Python 3.12 and Git on PATH, an internet connection, and about 4 GB of free disk.
# Everything that is not in this repository goes into the runtime folder (default: %USERPROFILE%\diag-runtime,
# or set DIAG_RUNTIME first). Keep that folder out of OneDrive: the Python environment alone is over 2 GB.
#
#   <runtime>\venv                         Python environment for five of the servers (requirements-libraries.txt)
#   <runtime>\PACE-ASD                     gait-pace code and checkpoints (public, tag v1.2.0)
#   <runtime>\ms-g3d                       MS-G3D code used by gait-skeletal (public, pinned commit)
#   <runtime>\weights\depression-speech    unzipped from depression\depression_models_colab.zip
#   <runtime>\hf                           Bio_ClinicalBERT, downloaded from Hugging Face
#   <runtime>\venv-mri                     MRI's own Python environment (asd\mri\requirements.txt: scikit-learn 1.9.1)
#   <runtime>\mri-fusion                   unzipped from asd\mri\Fusion-07664-...zip, plus the AAL SPM12 atlas
#
# Safe to run again: finished steps are skipped.
$Root    = $PSScriptRoot
$Runtime = if ($env:DIAG_RUNTIME) { $env:DIAG_RUNTIME } else { Join-Path $HOME 'diag-runtime' }
$Venv    = Join-Path $Runtime 'venv\Scripts\python.exe'
# A PYTHONPATH or PYTHONHOME left on the machine by another Python install (for example one in another user's
# profile) is put in front of this environment's own paths and breaks pip. This script runs without them.
Remove-Item Env:PYTHONPATH, Env:PYTHONHOME -ErrorAction SilentlyContinue

$PaceRepo   = 'https://github.com/neuro-paradigm/PACE-ASD.git'; $PaceTag     = 'v1.2.0'
$Msg3dRepo  = 'https://github.com/kenziyuliu/MS-G3D.git';        $Msg3dCommit = '2f927f4'

function Step($text) { Write-Host "`n== $text" -ForegroundColor Cyan }
function Run {   # run a native command and stop on failure
    & $args[0] @($args | Select-Object -Skip 1)
    if ($LASTEXITCODE) { throw "Command failed ($LASTEXITCODE): $($args -join ' ')" }
}

Step "Checking Python 3.12 and Git"
$py = $null
if (Get-Command py -ErrorAction SilentlyContinue) {
    $exe = (& py -3.12 -c "import sys; print(sys.executable)" 2>$null)
    if ($LASTEXITCODE -eq 0 -and $exe) { $py = $exe.Trim() }
}
if (-not $py -and (Get-Command python -ErrorAction SilentlyContinue)) {
    if ((& python -c "import sys; print('%d.%d' % sys.version_info[:2])") -eq '3.12') { $py = (Get-Command python).Source }
}
if (-not $py) { throw "Python 3.12 not found. Install it from https://www.python.org/downloads/ (tick 'Add python.exe to PATH') and run setup again." }
if (-not (Get-Command git -ErrorAction SilentlyContinue)) { throw "Git not found. Install it from https://git-scm.com/download/win and run setup again." }
Write-Host "Python: $py"
Write-Host "Runtime folder: $Runtime"
$ErrorActionPreference = 'Stop'   # set only now: the probe above may print to stderr, which 5.1 would treat as fatal
New-Item -ItemType Directory -Force $Runtime | Out-Null

Step "Python environment"
if (-not (Test-Path $Venv)) { Run $py -m venv (Join-Path $Runtime 'venv') }
Run $Venv -m pip install --upgrade pip --quiet
Run $Venv -m pip install -r (Join-Path $Root 'requirements-libraries.txt')

Step "MediaPipe for gait-pace video upload (see requirements-video.txt)"
$ErrorActionPreference = 'Continue'   # optional step: a failure here must not stop setup
& $Venv -m pip install --no-deps -r (Join-Path $Root 'requirements-video.txt')
& $Venv -c "import mediapipe as mp; mp.solutions.pose.Pose().close(); print('video upload: ready')" 2>$null
$videoFailed = [bool]$LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($videoFailed) {
    Write-Host "MediaPipe did not install or load. Gait-pace still accepts pose files (.npy, .json), but not videos." -ForegroundColor Yellow
}

Step "PACE-ASD $PaceTag (gait-pace)"
$pace = Join-Path $Runtime 'PACE-ASD'
if (-not (Test-Path (Join-Path $pace 'src\inference_api.py'))) {
    Run git -c advice.detachedHead=false clone --depth 1 --branch $PaceTag $PaceRepo $pace
} else { Write-Host "already there" }

Step "MS-G3D $Msg3dCommit (gait-skeletal)"
$msg3d = Join-Path $Runtime 'ms-g3d'
if (-not (Test-Path (Join-Path $msg3d 'utils.py'))) {
    Run git clone --quiet $Msg3dRepo $msg3d
    Run git -C $msg3d -c advice.detachedHead=false checkout --quiet $Msg3dCommit
} else { Write-Host "already there" }

Step "Depression weights"
$dep = Join-Path $Runtime 'weights\depression-speech'
if (-not (Test-Path (Join-Path $dep 'fold_1_schnet.pth'))) {
    $zip = Join-Path $Root 'depression\depression_models_colab.zip'
    $tmp = Join-Path $Runtime 'weights\_unzip'
    Expand-Archive $zip -DestinationPath $tmp -Force
    New-Item -ItemType Directory -Force $dep | Out-Null
    foreach ($f in 'fold_1_schnet.pth', 'depression_model_v11.pkl', 'fusion_model_v1.pkl') {
        $src = Get-ChildItem $tmp -Recurse -Filter $f | Select-Object -First 1
        if (-not $src) { throw "$f is missing from $zip" }
        Move-Item $src.FullName (Join-Path $dep $f) -Force
    }
    Remove-Item $tmp -Recurse -Force
} else { Write-Host "already there" }

Step "Bio_ClinicalBERT (about 430 MB, depression)"
$env:HF_HOME = Join-Path $Runtime 'hf'
Run $Venv -c "from transformers import AutoModel, AutoTokenizer; n='emilyalsentzer/Bio_ClinicalBERT'; AutoTokenizer.from_pretrained(n); AutoModel.from_pretrained(n); print('ready')"

Step "MRI model: its own Python environment"
$VenvMri = Join-Path $Runtime 'venv-mri\Scripts\python.exe'
if (-not (Test-Path $VenvMri)) { Run $py -m venv (Join-Path $Runtime 'venv-mri') }
Run $VenvMri -m pip install --upgrade pip --quiet
Run $VenvMri -m pip install -r (Join-Path $Root 'asd\mri\requirements.txt')

Step "MRI model package and the AAL SPM12 atlas"
$mri = Join-Path $Runtime 'mri-fusion'
if (-not (Test-Path (Join-Path $mri 'engine.py'))) {
    $zip = Get-ChildItem (Join-Path $Root 'asd\mri') -Filter 'Fusion-*.zip' | Select-Object -First 1
    if (-not $zip) { throw "The MRI model zip (Fusion-*.zip) is missing from asd\mri" }
    Expand-Archive $zip.FullName -DestinationPath $mri -Force
} else { Write-Host "package already there" }
# The atlas is fetched once with Nilearn (about 2 MB); the package checks it against its SHA-256.
Push-Location $mri
try { Run $VenvMri inference.py fetch-atlas } finally { Pop-Location }

Write-Host "`nSetup finished. Double-click start.cmd to start the six models and open the page." -ForegroundColor Green
