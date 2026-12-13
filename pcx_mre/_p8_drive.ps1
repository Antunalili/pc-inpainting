param(
    [int]$Parallel = 6,
    [string]$Arm = 'fix'
)

$ErrorActionPreference = 'Stop'
$py = 'C:\Users\86134\Desktop\code\forget project\.venv\Scripts\python.exe'

# 16 cells: {A,B} x {shallow16,deep16,shallow64,deep64} x {0.01,0.2}
$cells = @()
foreach ($d in @('shallow16', 'deep16', 'shallow64', 'deep64')) {
    foreach ($c in @('A', 'B')) {
        foreach ($e in @('0.01', '0.2')) {
            $cells += "$d`:$c`:$e"
        }
    }
}

$lossOut = if ($Arm -eq 'fix') { '1' } else { '0' }
$shards = @()
for ($i = 0; $i -lt $Parallel; $i++) { $shards += @() }
for ($i = 0; $i -lt $cells.Count; $i++) {
    $shards[$i % $Parallel] += $cells[$i]
}

$jobs = @()
for ($i = 0; $i -lt $Parallel; $i++) {
    if ($shards[$i].Count -eq 0) { continue }
    $spec = $shards[$i] -join ','
    $out = "_p8_grid_${Arm}_$i.json"
    $log = "_p8_grid_${Arm}_$i.log"
    $argLine = "pc_meta_pcn.py --stage shard --cells $spec --out $out --loss-out $lossOut"
    $jobs += Start-Process -FilePath $py -ArgumentList $argLine `
        -WorkingDirectory 'C:\Users\86134\Desktop\code\forget project\pcx_mre' `
        -RedirectStandardOutput $log -RedirectStandardError "$log.err" `
        -NoNewWindow -PassThru
}

foreach ($j in $jobs) { $j.WaitForExit() }
Write-Output "all shards finished arm=$Arm"
