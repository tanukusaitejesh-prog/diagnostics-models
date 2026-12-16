# Assembles the DGX build folders: dgx\build\<model>\ holds the files in dgx\<model>\ plus src\ with the model
# code and checkpoints, laid out as the DGX sample project asks, and sample\ with the model's test input. Copy a build folder to the DGX and run
# docker build there (see dgx\README.md).
#
#   powershell -ExecutionPolicy Bypass -File dgx\prepare.ps1                         all five
#   powershell -ExecutionPolicy Bypass -File dgx\prepare.ps1 gait-pace,asd-eye       some, by name
#   powershell -ExecutionPolicy Bypass -File dgx\prepare.ps1 gait-pace -Zip          also dgx\build\minds-gait-pace-dgx.zip, to send
#
# Needs setup.cmd to have run on this laptop: the depression weights, Bio_ClinicalBERT, PACE-ASD and MS-G3D come
# from the runtime folder it builds (%USERPROFILE%\diag-runtime).
param([string[]]$Models, [switch]$Zip)

$ErrorActionPreference = 'Stop'
$Dgx     = $PSScriptRoot
$Root    = Split-Path $Dgx -Parent
$Runtime = if ($env:DIAG_RUNTIME) { $env:DIAG_RUNTIME } else { Join-Path $HOME 'diag-runtime' }
$Py      = Join-Path $Runtime 'venv\Scripts\python.exe'
Remove-Item Env:PYTHONPATH, Env:PYTHONHOME -ErrorAction SilentlyContinue

# What each image's src\ gets. Code: files copied into src\. Checkpoints: [source, path under src\checkpoints].
$Spec = [ordered]@{
    'depression-speech' = @{
        Code = @("$Root\depression\speech\minds_model.py")
        Checkpoints = @(
            @("$Runtime\weights\depression-speech\fold_1_schnet.pth", ''),
            @("$Runtime\weights\depression-speech\depression_model_v11.pkl", ''),
            @("$Runtime\weights\depression-speech\fusion_model_v1.pkl", ''))
        Samples = @("$Root\samples\depression\transcript_low_mood.json", "$Root\samples\depression\speech_low_mood.wav")
        Bert = $true }
    'schizoeye' = @{
        Code = @("$Root\schizophrenia\schizoeye\minds_model.py")
        Checkpoints = @(
            @("$Root\weights\schizoeye\model.pkl", ''),
            @("$Root\weights\schizoeye\model_calibrated.pkl", ''),
            @("$Root\weights\schizoeye\label_encoder.pkl", ''),
            @("$Root\weights\schizoeye\feature_names.pkl", ''))
        Samples = @("$Root\samples\schizoeye\features.json") }
    'gait-pace' = @{
        Code = @("$Root\asd\gait-pace\minds_model.py")
        # PACE-ASD 1.2.0: only what inference reads (its code, configs and the release checkpoints).
        Checkpoints = @(
            @("$Runtime\PACE-ASD\src", 'PACE-ASD'),
            @("$Runtime\PACE-ASD\configs", 'PACE-ASD'),
            @("$Runtime\PACE-ASD\models\release", 'PACE-ASD\models'),
            @("$Runtime\PACE-ASD\LICENSE", 'PACE-ASD'))
        Samples = @("$Root\samples\gait-pace\walk_30fps.npy") }
    'gait-skeletal' = @{
        Code = @("$Root\asd\gait-skeletal\minds_model.py")
        # The explainable-asd-gait backend and weights, and the parts of MS-G3D it imports.
        Checkpoints = @(
            @("$Root\weights\gait-skeletal\backend", ''),
            @("$Root\weights\gait-skeletal\v40_artifacts", ''),
            @("$Runtime\ms-g3d\utils.py", 'ms-g3d'),
            @("$Runtime\ms-g3d\model", 'ms-g3d'),
            @("$Runtime\ms-g3d\graph", 'ms-g3d'),
            @("$Runtime\ms-g3d\LICENSE", 'ms-g3d'))
        Samples = @("$Root\samples\gait-skeletal\walk_30fps.csv") }
    'asd-eye' = @{
        Code = @("$Root\asd\eye\minds_model.py", "$Root\asd\eye\inference.py", "$Root\asd\eye\feature_engineering.py", "$Root\asd\eye\report.py")
        Checkpoints = @(, @("$Root\asd\eye\frozen_model.joblib", ''))   # the comma keeps a one-item list nested
        Samples = @("$Root\samples\asd-eye\session.csv") }
}

$names = if ($Models) { $Models } else { @($Spec.Keys) }
foreach ($name in $names) {
    if (-not $Spec.Contains($name)) { throw "Unknown model '$name'. Choose from: $($Spec.Keys -join ', ')" }
    $s = $Spec[$name]
    $missing = @($s.Code) + @($s.Checkpoints | ForEach-Object { $_[0] }) + @($s.Samples) | Where-Object { -not (Test-Path $_) }
    if ($missing) { Write-Host ("SKIPPED  {0,-18} missing: {1} (run setup.cmd first)" -f $name, ($missing -join ', ')) -ForegroundColor Yellow; continue }

    $out = Join-Path $Dgx "build\$name"
    if (Test-Path $out) { Remove-Item $out -Recurse -Force }
    $ckpt = Join-Path $out 'src\checkpoints'
    $inbox = Join-Path $out 'src\data\input'
    New-Item -ItemType Directory -Force $ckpt, $inbox | Out-Null
    New-Item -ItemType File (Join-Path $inbox '.gitkeep') | Out-Null

    Get-ChildItem -Force (Join-Path $Dgx $name) -File | Copy-Item -Destination $out
    foreach ($f in $s.Code) { Copy-Item $f (Join-Path $out 'src') }
    # The model's sample from samples\, for testing on the DGX (.dockerignore keeps it out of the image).
    New-Item -ItemType Directory -Force (Join-Path $out 'sample') | Out-Null
    foreach ($f in $s.Samples) { Copy-Item $f (Join-Path $out 'sample') }
    foreach ($c in $s.Checkpoints) {
        $dest = if ($c[1]) { Join-Path $ckpt $c[1] } else { $ckpt }
        New-Item -ItemType Directory -Force $dest | Out-Null
        Copy-Item $c[0] $dest -Recurse -Force
    }
    if ($s.Bert) {
        # Bio_ClinicalBERT from the Hugging Face cache that setup.ps1 filled, saved as a plain folder, so the image
        # never downloads it (the model code loads clinical_bert_local when it exists).
        $env:HF_HOME = "$Runtime\hf"; $env:HF_HUB_OFFLINE = '1'
        & $Py -c "import sys; from transformers import AutoModel, AutoTokenizer; n = 'emilyalsentzer/Bio_ClinicalBERT'; AutoTokenizer.from_pretrained(n).save_pretrained(sys.argv[1]); AutoModel.from_pretrained(n).save_pretrained(sys.argv[1])" (Join-Path $ckpt 'clinical_bert_local')
        if ($LASTEXITCODE) { throw "Could not save Bio_ClinicalBERT from $Runtime\hf (run setup.cmd first)." }
    }
    Get-ChildItem $out -Recurse -Directory -Filter '__pycache__' | Remove-Item -Recurse -Force
    $mb = (Get-ChildItem $out -Recurse -File | Measure-Object Length -Sum).Sum / 1MB
    Write-Host ("ready    {0,-18} dgx\build\{0}  ({1:N0} MB)" -f $name, $mb) -ForegroundColor Green
    if ($Zip) {
        # The zip holds the folder itself (<model>\...). .NET's ZipFile writes '/' between folder names, as Linux
        # expects; Compress-Archive in Windows PowerShell 5.1 writes '\', which unzip on Linux turns into file names.
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $zipPath = Join-Path $Dgx "build\minds-$name-dgx.zip"
        if (Test-Path $zipPath) { Remove-Item $zipPath -Force }
        [IO.Compression.ZipFile]::CreateFromDirectory($out, $zipPath, [IO.Compression.CompressionLevel]::Optimal, $true)
        Write-Host ("zipped   {0,-18} dgx\build\minds-{0}-dgx.zip  ({1:N0} MB)" -f $name, ((Get-Item $zipPath).Length / 1MB)) -ForegroundColor Green
    }
}
Write-Host "`nNext: copy a folder (or zip) in dgx\build to the DGX and run 'docker build' in it (dgx\README.md)."
