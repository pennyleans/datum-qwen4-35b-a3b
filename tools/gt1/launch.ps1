$ErrorActionPreference = 'Stop'
function Get-DatumHash([string]$file) {
    $sha = [Security.Cryptography.SHA256]::Create()
    $stream = [IO.File]::OpenRead((Get-Item -LiteralPath $file).FullName)
    try { return [BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-', '') }
    finally { $stream.Dispose(); $sha.Dispose() }
}
$lib = Join-Path $PSScriptRoot 'libexec'
$repo = 'i64systems/Qwen4-35B-A3B-GT1'
$name = $repo.Split('/')[1]
$cache = if ($env:DATUM_MODELS) { $env:DATUM_MODELS } else { Join-Path $HOME ".cache/datum/$name" }
$pins = @{}
Get-Content -LiteralPath "$PSScriptRoot/DIGESTS" | ForEach-Object {
    if ($_ -match '^(gt_\w+) ([0-9a-f]{64})$') { $pins[$Matches[1]] = $Matches[2] }
}
function Test-DatumFile($path, $hash) {
    if (!$hash -or (Get-DatumHash $path) -ne $hash) {
        throw "SHA-256 mismatch for $path. Check the file before retrying."
    }
}
function Get-DatumFile($file, $hash) {
    $path = Join-Path $cache $file
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) {
        if ($env:HF_HUB_OFFLINE -eq '1') { throw "Offline and missing $file" }
        & "$env:SystemRoot\System32\curl.exe" -q -fL --proto '=https' --proto-redir '=https' --retry 3 -C - -o "$path.part" "https://huggingface.co/$repo/resolve/main/$file"
        if ($LASTEXITCODE) { throw "Download failed for $file" }
        Test-DatumFile "$path.part" $hash
        Move-Item -LiteralPath "$path.part" -Destination $path
    } elseif ($cmd -in 'verify','pull' -or !(Test-Path -LiteralPath "$path.ok") -or
        (Get-Item -LiteralPath "$path.ok").LastWriteTimeUtc -le (Get-Item -LiteralPath $path).LastWriteTimeUtc -or
        (Get-Content -LiteralPath "$path.ok" -TotalCount 1) -cne $hash) {
        Test-DatumFile $path $hash
    } else { return $path }
    try { Set-Content -LiteralPath "$path.ok" -Value $hash -Encoding Ascii } catch { Write-Warning "Cache is read-only." }
    return $path
}
$cmd = $args[0]
if (!$cmd -or $cmd -in '--help','-h','help') {
    Write-Output "datum {pull|verify|chat|serve|replay} [-hf $repo] [--cpu] [options] [receipt]"
    Write-Output 'Downloads 27.25 GB on first use. DATUM_MODELS sets the cache. HF_HUB_OFFLINE=1 blocks downloads.'
    exit 0
}
if ($cmd -eq '--version') { Write-Output 'Datum GT1 private rc1'; exit 0 }
if ($cmd -cnotin 'pull','verify','chat','serve','replay') { throw 'Unknown command. Try datum --help.' }
$i = 1
if ($args[$i] -in '-hf','--hf-repo') {
    if ($args[$i+1] -cne $repo) { throw "This build supports only $repo" }
    $i += 2
}
$cpu = $args[$i] -eq '--cpu'
if ($cpu) { $i++ }
$more = @($args | Select-Object -Skip $i)
if ($cmd -in 'pull','verify' -and $more.Count) { throw 'Unexpected argument' }
if ($cmd -eq 'replay' -and !$more.Count) { throw 'Give a receipt file' }
if ($cmd -in 'serve','chat' -and $more.Count -and $more[0] -notlike '--*') { throw 'Expected options' }
$kv = '0'
for ($j = 0; $j -lt $more.Count; $j++) {
    if ($more[$j] -eq '--kv') {
        $kv = $more[$j+1]
        if ($kv -notin '0','8') { throw 'This bundle supports --kv 0 (binary32) and --kv 8 (experimental)' }
    }
}
if (!(Test-Path -LiteralPath $cache)) { $null = New-Item -ItemType Directory -Path $cache -Force }
if ($env:DATUM_HF_CLI -eq '1' -and $env:HF_HUB_OFFLINE -ne '1' -and
    (!(Test-Path -LiteralPath "$cache/$name.dpf") -or !(Test-Path -LiteralPath "$cache/$name-engram.dpf"))) {
    & hf download $repo "$name.dpf" "$name-engram.dpf" --local-dir $cache
    if ($LASTEXITCODE -or !(Test-Path -LiteralPath "$cache/$name.dpf") -or !(Test-Path -LiteralPath "$cache/$name-engram.dpf")) {
        throw 'Incomplete Hub download'
    }
}
$base = Get-DatumFile "$name.dpf" $pins.gt_model_file
$table = Get-DatumFile "$name-engram.dpf" $pins.gt_table_file
if ($cmd -eq 'pull') { Write-Output "Both files verified in $cache"; exit 0 }
if (!$cpu -and (Test-Path "$env:SystemRoot\System32\nvcuda.dll")) {
    $engine = 'cuda'
    $target = if ($kv -eq "8") { "$lib/df_cache.ptx" } else { "$lib/df_fwd.ptx" }
    $test = "$lib/m3.exe"
    $options = @('--ptx',$target,'--ids',"$lib/model.ids",'--prefill','--batch','33')
} else {
    $engine = 'avx2'
    $target = if ($env:DATUM_THREADS) { $env:DATUM_THREADS } else { '4' }
    $test = "$lib/m2.exe"
    $options = @('--backend','avx2','--threads',$target,'--ids',"$lib/model.ids")
}
if ($cmd -eq 'verify') {
    $lines = & $test @options --greedy 27 $base $table
    if ($LASTEXITCODE -or !$pins.gt_model_logits -or $lines -cnotcontains "logits digest $($pins.gt_model_logits)") {
        throw "Reference mismatch on $engine"
    }
    Write-Output "GT1 reference verified on $engine"
    exit 0
}
& "$lib/datum-$engine.exe" $cmd --target $target @more $base $table
exit $LASTEXITCODE
