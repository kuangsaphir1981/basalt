#!/usr/bin/env pwsh
# bench_inkling.ps1 - Scan configs for Inkling 2 Mini and report the fastest one.

[CmdletBinding()]
param(
    [int]$Only = 0,
    [Parameter(Mandatory = $true)]
    [string]$Model,
    [string]$EngineRoot = "$env:APPDATA/com.basalt.desktop/engines/v0.6.2",
    [int]$Reps = 1
)

$bench = Join-Path $EngineRoot "bin/basalt-bench.exe"
$results = @()
$logDir = "$env:APPDATA/com.basalt.desktop/logs/bench"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

# Known-fit safe cells for 16GB + nvfp4
$ctxs = @(131072, 262144, 524288)
$experts = @(1200, 1600)
$reserves = @(300, 700)

# Stop any running engine processes (llama-server auto-restarts, so kill repeatedly)
Write-Host "`n[STOP] Killing engine processes..." -ForegroundColor Yellow
for ($i = 0; $i -lt 3; $i++) {
    $procs = Get-Process -Name 'basalt','basalt-bench','llama-server','llama-cli','llama' -ErrorAction SilentlyContinue
    if (-not $procs) { break }
    $procs | ForEach-Object {
        Write-Host "  Killing PID $($_.Id) ($($_.ProcessName))"
        Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Seconds 1
}
$conn = Get-NetTCPConnection -LocalPort 8080 -State Listen -ErrorAction SilentlyContinue
if ($conn) {
    $conn.OwningProcess | Select-Object -Unique | ForEach-Object {
        Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue
    }
}
Write-Host "  Engines stopped." -ForegroundColor Green

Write-Host "`n[SCAN] Starting Inkling 2 Mini configuration scan..." -ForegroundColor Cyan

foreach ($ctx in $ctxs) {
    if ($Only -and $Only -ne $ctx) { continue }
    foreach ($ec in $experts) {
        foreach ($vr in $reserves) {
            $label = "ctx=$ctx ec=$ec vr=$vr"
            Write-Host "`n=== $label ===" -ForegroundColor Cyan

            $tmpOut = Join-Path $logDir "tmp_${ctx}_${ec}_${vr}.txt"

            $start = Get-Date

            # Kill engines before each run to avoid port conflicts
            Get-Process -Name 'basalt','basalt-bench','llama-server','llama-cli','llama' -ErrorAction SilentlyContinue | ForEach-Object {
                Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue
            }
            Start-Sleep -Milliseconds 500

            $benchArgs = @(
                "--model", $Model,
                "-t", "conv,struct,prose",
                "-r", "$Reps",
                "--logs", $logDir,
                "--",
                "--max-context", "$ctx",
                "--expert-cache", "$ec",
                "--vram-reserve-mib", "$vr",
                "--kv", "nvfp4"
            )

            # Native stderr -> NativeCommandError; temporarily relax EAP when invoking
            $prevEAP = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            try {
                $out = & $bench @benchArgs 2>&1 | Out-String
            } finally {
                $ErrorActionPreference = $prevEAP
            }
            $out | Out-File -FilePath $tmpOut -Encoding utf8

            $elapsed = [math]::Round(((Get-Date) - $start).TotalSeconds, 1)

            # Parse "run 1 conv    60.2 tok/s, 1200 tokens"
            $tpsConv = 0.0; $tpsStruct = 0.0; $tpsProse = 0.0
            foreach ($line in ($out -split "`n")) {
                if ($line -match "run\s+\d+\s+conv\s+([\d.]+)\s+tok/s")   { $tpsConv = [double]$matches[1] }
                if ($line -match "run\s+\d+\s+struct\s+([\d.]+)\s+tok/s") { $tpsStruct = [double]$matches[1] }
                if ($line -match "run\s+\d+\s+prose\s+([\d.]+)\s+tok/s")  { $tpsProse = [double]$matches[1] }
            }
            # Primary metric: conv decode; fallback to average
            $primaryTps = $tpsConv
            if ($primaryTps -eq 0 -and $tpsStruct -gt 0) { $primaryTps = $tpsStruct }
            if ($primaryTps -eq 0) { $primaryTps = 0.0 }

            # Parse VRAM free from engine log
            $vramFree = "?"
            $engineLog = Join-Path $logDir "engine.log"
            if (Test-Path $engineLog) {
                $content = Get-Content $engineLog -Raw
                $m = [regex]::Matches($content, "(\d+) MiB of VRAM free")
                if ($m.Count -gt 0) { $vramFree = $m[$m.Count - 1].Groups[1].Value }
            }

            $results += [pscustomobject]@{
                Label     = $label
                Ctx       = $ctx
                Expert    = $ec
                Reserve   = $vr
                ConvTPS   = $tpsConv
                StructTPS = $tpsStruct
                ProseTPS  = $tpsProse
                DecodeTPS = $primaryTps
                VRAMFree  = $vramFree
                ElapsedS  = $elapsed
            }

            Write-Host "  conv=$tpsConv struct=$tpsStruct prose=$tpsProse tok/s | VRAM free=${vramFree}MiB | Time=${elapsed}s" -ForegroundColor White
        }
    }
}

if ($results.Count -eq 0) {
    Write-Host "`n[ERROR] No results collected. Check logs in $logDir" -ForegroundColor Red
    exit 1
}

$ranked = $results | Sort-Object DecodeTPS -Descending

Write-Host "`n===== RESULTS SUMMARY (ranked by conv decode t/s) =====" -ForegroundColor Green
Write-Host "Rank | Config              | conv  | struct | prose | VRAMfree | Time" -ForegroundColor Cyan
foreach ($r in $ranked) {
    $i = [array]::IndexOf($ranked, $r) + 1
    Write-Host "$i    | $($r.Label.PadRight(18)) | $($r.ConvTPS.ToString().PadRight(5)) | $($r.StructTPS.ToString().PadRight(6)) | $($r.ProseTPS.ToString().PadRight(5)) | $($r.VRAMFree.ToString().PadRight(8)) | $($r.ElapsedS)s" -ForegroundColor White
}

# Save JSON report
$reportPath = Join-Path $PSScriptRoot "bench_inkling_results.json"
$ranked | ConvertTo-Json -Depth 3 | Out-File -FilePath $reportPath -Encoding utf8

# Generate Markdown report
$mdPath = Join-Path $PSScriptRoot "bench_inkling_report.md"
$lines = @()
$lines += "# Inkling 2 Mini 配置扫描报告"
$lines += ""
$lines += "**日期**: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
$lines += "**模型**: $Model"
$lines += "**测试工具**: basalt-bench (build 9085245e02)"
$lines += ""
$lines += "## 测试配置"
$lines += "| 参数 | 候选值 |"
$lines += "|---|---|"
$lines += "| max-context | 131072, 262144, 524288 |"
$lines += "| expert-cache | 1200, 1600 |"
$lines += "| vram-reserve-mib | 300, 700 |"
$lines += "| kv | nvfp4 (固定) |"
$lines += ""
$lines += "## 结果（按 conv decode 降序）"
$lines += ""
$lines += "| Rank | 配置 | conv t/s | struct t/s | prose t/s | VRAM free | 耗时 |"
$lines += "|---|---|---|---|---|---|---|"
foreach ($r in $ranked) {
    $i = [array]::IndexOf($ranked, $r) + 1
    $lines += "| $i | $($r.Label) | $($r.ConvTPS) | $($r.StructTPS) | $($r.ProseTPS) | $($r.VRAMFree) MiB | $($r.ElapsedS)s |"
}
$lines += ""
$lines += "## 推荐配置"
$lines += ""
$lines += "**最快配置**: $($ranked[0].Label) - conv: $($ranked[0].ConvTPS) t/s"
$lines += ""
$lines += "**推荐写入配置**:"
$lines += '```json'
$lines += '{'
$lines += "  `"max-context`": $($ranked[0].Ctx),"
$lines += "  `"expert-cache`": $($ranked[0].Expert),"
$lines += "  `"vram-reserve-mib`": $($ranked[0].Reserve)"
$lines += '}'
$lines += '```'
$lines += ""
$lines += "## 详细日志"
$lines += ""
$lines += "每个配置的完整输出: $logDir"

$lines | Out-File -FilePath $mdPath -Encoding utf8

Write-Host "`nJSON report: $reportPath" -ForegroundColor Green
Write-Host "Markdown report: $mdPath" -ForegroundColor Green
Write-Host "`n[SCAN] Done." -ForegroundColor Green
