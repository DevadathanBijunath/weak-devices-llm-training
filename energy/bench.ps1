# Energy per training step and per teacher batch on a Windows laptop, from Intel RAPL counters (CPU package + memory only).
# Usage (in the network folder): powershell -File energy\bench.ps1 <python.exe> <seconds per part> <threads> <teacher.pt>
# Prints: idle power, then for each part: steps, seconds, joules, joules per step. Nothing else may be running.
param($py, $secs = 120, $threads = 4, $teacher = 'models\teacher_s1338.pt')
$c = '\Energy Meter(RAPL_Package0_PKG)\Energy', '\Energy Meter(RAPL_Package0_DRAM)\Energy'
function E { $v = (Get-Counter $c).CounterSamples.RawValue; [pscustomobject]@{ t = [double](Get-Date -UFormat %s); j = ($v[0] + $v[1]) * 3.6e-9 } }  # picowatt-hours -> joules
$a = E; Start-Sleep 60; $b = E; $idle = ($b.j - $a.j) / ($b.t - $a.t); "idle $([math]::Round($idle, 2)) W"
$marks = @{}; $start = $null
& $py energy\bench.py $secs $threads $teacher | % {
    $f = $_ -split ' '
    if ($f[0] -eq 'START') { $start = E } elseif ($f[0] -eq 'END') { $e = E; $n = [int]$f[3]; $s = $e.t - $start.t; $j = $e.j - $start.j
        "$($f[1]): $n steps in $([math]::Round($s,1)) s, $([math]::Round($j,1)) J, $([math]::Round($j/$n,3)) J per step, $([math]::Round(($j - $idle*$s)/$n,3)) J per step above idle, $([math]::Round($j/$s,2)) W" }
}
$cpu = Get-CimInstance Win32_Processor; "cpu $($cpu.Name) clock $($cpu.CurrentClockSpeed) MHz; on charger: $((Get-CimInstance -Namespace root\wmi BatteryStatus -ea 0).PowerOnline)"
