$ErrorActionPreference = "Stop"
$py   = "C:\Users\86134\Desktop\code\forget project\.venv\Scripts\python.exe"
$root = "C:\Users\86134\Desktop\code\forget project\smgrnn-repro\code"
Set-Location $root

$envs  = @("CartPole-v1", "Acrobot-v1", "LunarLander-v3")
$seeds = @(0, 1, 2)

$procs = @()
foreach ($env in $envs) {
    $steps = if ($env -eq "LunarLander-v3") { 300000 } else { 150000 }
    foreach ($seed in $seeds) {
        $tag = $env + "_seed" + $seed
        $out = "logs\formal\" + $tag + ".out.log"
        $err = "logs\formal\" + $tag + ".err.log"
        $argList = @(
            "-m", "smgrnn.run",
            "--env", $env,
            "--seed", "$seed",
            "--episodes", "2000",
            "--expert-steps", "$steps",
            "--out", "logs\formal",
            "--update-unit", "step",
            "--spm-unit", "episode",
            "--threads", "1",
            "--log-every", "200"
        )
        $procs += Start-Process -FilePath $py -ArgumentList $argList -WorkingDirectory $root -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -NoNewWindow
        Write-Output ("started " + $tag + " pid=" + $procs[-1].Id)
    }
}

foreach ($p in $procs) { $p.WaitForExit() }
Write-Output "ALL DONE"
