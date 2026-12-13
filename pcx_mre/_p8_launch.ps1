param([string]$Arm = 'fix', [string]$Seeds = '0,1,2')

$py = 'C:\Users\86134\Desktop\code\forget project\.venv\Scripts\python.exe'
$drv = 'C:\Users\86134\Desktop\code\forget project\pcx_mre\_p8_drive.py'
$wd = 'C:\Users\86134\Desktop\code\forget project\pcx_mre'

$p = Start-Process -FilePath $py -ArgumentList @($drv, $Arm, '6', $Seeds) `
    -WorkingDirectory $wd -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput "$wd\_p8_driver_$Arm.log" `
    -RedirectStandardError "$wd\_p8_driver_$Arm.err"

"pid=$($p.Id) arm=$Arm" | Out-File -FilePath "$wd\_p8_launch_$Arm.txt" -Encoding utf8
Write-Output "launched pid=$($p.Id)"
