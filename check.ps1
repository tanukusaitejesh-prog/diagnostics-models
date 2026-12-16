# Sends each model its sample from samples\ and checks that the answer matches samples\README.md.
#
#   check.cmd               (or: powershell -ExecutionPolicy Bypass -File check.ps1)
#
# Start the servers first (start.cmd) and wait until the page shows them ready. Takes about 20 seconds.
# Prints PASS or FAIL for each model; the exit code is the number that did not pass.

$Root    = $PSScriptRoot
$Samples = Join-Path $Root 'samples'
$Tol     = 0.01   # scores may differ this much between laptops; a bigger change means something is wrong
try { [Console]::OutputEncoding = [Text.Encoding]::UTF8 } catch {}

# Posts with curl.exe (built into Windows 10 and 11). Returns @{ Code; Json; Text }.
function Send-Request([string]$Url, [string[]]$Body) {
    $curlArgs = @('-s', '-m', '300', '-X', 'POST', $Url, '-w', "`n%{http_code}") + $Body
    $out  = (& curl.exe @curlArgs) -join "`n"
    $i    = $out.LastIndexOf("`n")
    $code = if ($i -ge 0) { $out.Substring($i + 1) } else { $out }
    $text = if ($i -ge 0) { $out.Substring(0, $i) } else { '' }
    $json = $null; try { $json = $text | ConvertFrom-Json } catch {}
    @{ Code = $code; Json = $json; Text = $text }
}

function Get-State([int]$Port) {
    $code = & curl.exe -s -o NUL -m 5 -w '%{http_code}' "http://127.0.0.1:$Port/health"
    switch ($code) { '200' { 'ready' } '503' { 'loading' } default { 'off' } }
}

# The depression server takes the transcript's turns as a JSON form field.
$turnsFile = Join-Path $env:TEMP 'minds-check-turns.json'
$transcript = Get-Content (Join-Path $Samples 'depression\transcript_low_mood.json') -Raw -Encoding UTF8 | ConvertFrom-Json
[IO.File]::WriteAllText($turnsFile, (ConvertTo-Json -InputObject @($transcript.turns) -Depth 5 -Compress))

# Label and score each sample gives on the reference laptop (samples\README.md).
$Checks = @(
    @{ Name = 'Depression'; Port = 8001; Path = '/predict'; Label = 'NON-DEPRESSED'; Score = 0.0845
       Body = @('-F', "turns=<$turnsFile", '-F', "audio=@$Samples\depression\speech_low_mood.wav")
       Read = { param($r) $r.classification, $r.fusion_prob } },
    @{ Name = 'SchizoEye'; Port = 8002; Path = '/predict'; Label = 'Schizophrenia'; Score = 0.9918
       Body = @('-H', 'Content-Type: application/json', '--data-binary', "@$Samples\schizoeye\features.json")
       Read = { param($r) $r.predicted_label, $r.confidence } },
    @{ Name = 'Gait-pace'; Port = 8003; Path = '/api/v1/analyze'; Label = 'ASD'; Score = 0.914
       Body = @('-F', "file=@$Samples\gait-pace\walk_30fps.npy", '-F', 'fps=30')
       Read = { param($r) $r.prediction, $r.prob_asd } },
    @{ Name = 'Gait-skeletal'; Port = 8004; Path = '/api/v1/analyze'; Label = 'ASD'; Score = 0.4239
       Body = @('-F', "file=@$Samples\gait-skeletal\walk_30fps.csv")
       Read = { param($r) $r.prediction, $r.prob_asd } },
    @{ Name = 'Eye tracking'; Port = 8005; Path = '/api/v1/analyze'; Label = 'NO REFER'; Score = 0.298
       Body = @('-F', "file=@$Samples\asd-eye\session.csv", '-F', 'report=false')
       Read = { param($r) $r.outcome, $r.score } },
    @{ Name = 'MRI'; Port = 8006; Path = '/api/v1/analyze'; Label = 'TD'; Score = 0.4881
       Body = @('-F', "case=@$Samples\asd-mri\demo_case.json")
       Read = { param($r) $r.prediction, $r.asd_probability } }
)

Write-Host "Checking the $($Checks.Count) models against their samples...`n"
$failed = 0
foreach ($c in $Checks) {
    $line = '{0,-14}' -f $c.Name
    $state = Get-State $c.Port
    if ($state -ne 'ready') {
        $why = if ($state -eq 'loading') { 'still loading: run this again in a minute' } else { "not running on port $($c.Port): run start.cmd first" }
        Write-Host "$line FAIL  $why" -ForegroundColor Red; $failed++; continue
    }
    $t = Get-Date
    $res = Send-Request "http://127.0.0.1:$($c.Port)$($c.Path)" $c.Body
    $secs = ((Get-Date) - $t).TotalSeconds.ToString('0.0')
    if ($res.Code -ne '200' -or -not $res.Json) {
        $msg = if ($res.Json -and $res.Json.detail) { $res.Json.detail } else { $res.Text.Substring(0, [Math]::Min(160, $res.Text.Length)) }
        Write-Host "$line FAIL  HTTP $($res.Code): $msg" -ForegroundColor Red; $failed++; continue
    }
    $label, $score = & $c.Read $res.Json
    $ok = ($label -eq $c.Label) -and ($null -ne $score) -and ([Math]::Abs([double]$score - $c.Score) -le $Tol)
    $got = '{0} {1:0.000}' -f $label, [double]$score
    $want = '{0} {1:0.000}' -f $c.Label, $c.Score
    if ($ok) { Write-Host "$line PASS  $got  (${secs}s)" -ForegroundColor Green }
    else     { Write-Host "$line FAIL  got $got, expected $want" -ForegroundColor Red; $failed++ }
}
Remove-Item $turnsFile -ErrorAction SilentlyContinue

if ($failed) { Write-Host "`n$failed of $($Checks.Count) did not pass." -ForegroundColor Red }
else         { Write-Host "`nAll $($Checks.Count) models give their expected results." -ForegroundColor Green }
exit $failed
