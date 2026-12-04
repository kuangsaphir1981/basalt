#!/usr/bin/env pwsh
# bench_model.ps1 - Generic Basalt model benchmark scanner.
# Finds the fastest config for ANY .basalt model by scanning a matrix of
# max-context / expert-cache / vram-reserve combinations.
#
# Usage:
#   ./scripts/bench_model.ps1 -Model <path-to-.basalt-file>
#   ./scripts/bench_model.ps1 -Model <path> -Preset inkling -Reps 1
#   ./scripts/bench_model.ps1 -Model <path> -Contexts 131072,262144 -Experts 1200,1600 -Reserves 300,700 -Kv nvfp4
#
# IMPORTANT (Windows PowerShell 5.1): this file MUST be saved as UTF-8 with BOM.
# PS 5.1 reads BOM-less UTF-8 as ANSI and garbles the Chinese output -> syntax error.

[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)]
    [string]$Model,
    [string]$Preset = "auto",          # auto|inkling|gemma|flash|generic
    [string]$EngineRoot = "$env:APPDATA/com.basalt.desktop/engines/v0.6.2",
    [int]$Reps = 1,
    [string]$Kv = "",                  # override: nvfp4|fp8|int8|fp16|q4_0|k8v4|k8v5
    [string]$Contexts = "",            # comma-separated, e.g. "131072,262144"
    [string]$Experts = "",             # comma-separated, e.g. "1200,1600"
    [string]$Reserves = "",            # comma-separated, e.g. "300,700"
    [string]$ExtraArgs = ""            # extra engine flags after -- (e.g. "--checkpoint-pool-mib 512")
)

$bench = Join-Path $EngineRoot "bin/basalt-bench.exe"
if (-not (Test-Path $bench)) { Write-Host "[ERROR] bench not found: $bench" -ForegroundColor Red; exit 1 }
if (-not (Test-Path $Model)) { Write-Host "[ERROR] model not found: $Model" -ForegroundColor Red; exit 1 }

$modelName = Split-Path $Model -Leaf

# Resolve preset -> KV + candidate grids
function Resolve-Preset([string]$name, [string]$preset) {
    $lower = $name.ToLower()
    if ($preset -eq "auto") {
        if ($lower -match "inkling") { $preset = "inkling" }
        elseif ($lower -match "gemma") { $preset = "gemma" }
        elseif ($lower -match "flash|qwen3\.8|deepseek|hy4|ernie|glm") { $preset = "flash" }
        else { $preset = "generic" }
    }
    switch ($preset) {
        "inkling" {
            return @{ kv="nvfp4"; contexts=@(131072,262144,524288); experts=@(1200,1600); reserves=@(300,700) }
        }
        "gemma" {
            # Gemma4 KV = fp8/fp16 only. 31B needs 32GB+ card; smaller variants fit 16GB.
            return @{ kv="fp8"; contexts=@(65536,131072,262144); experts=@(1200,1600); reserves=@(300,700) }
        }
        "flash" {
            return @{ kv="int8"; contexts=@(65536,131072,262144); experts=@(1200,1600); reserves=@(300,700) }
        }
        default {
            return @{ kv="fp8"; contexts=@(32768,65536,131072); experts=@(1200,1600); reserves=@(300,700) }
        }
    }
}

$p = Resolve-Preset $modelName $Preset
if ($Kv)       { $p.kv = $Kv }
if ($Contexts) { $p.contexts = @($Contexts.Split(',') | ForEach-Object { [int]$_.Trim() }) }
if ($Experts)  { $p.experts = @($Experts.Split(',') | ForEach-Object { [int]$_.Trim() }) }
if ($Reserves) { $p.reserves = @($Reserves.Split(',') | ForEach-Object { [int]$_.Trim() }) }

$logDir = Join-Path $env:APPDATA "com.basalt.desktop/logs/bench_$($preset)"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

Write-Host "`n[STOP] Killing engine processes..." -ForegroundColor Yellow
for ($i = 0; $i -lt 3; $i++) {
    $procs = Get-Process -Name 'basalt','basalt-bench','llama-server','llama-cli','llama' -ErrorAction SilentlyContinue
    if (-not $procs) { break }
    $procs | ForEach-Object { Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Seconds 1
}
Write-Host "  Done." -ForegroundColor Green

Write-Host "`n[SCAN] Model: $modelName" -ForegroundColor Cyan
Write-Host "  preset=$Preset kv=$($p.kv) contexts=$($p.contexts -join ',') experts=$($p.experts -join ',') reserves=$($p.reserves -join ',')" -ForegroundColor Cyan

$results = @()
foreach ($ctx in $p.contexts) {
    foreach ($ec in $p.experts) {
        foreach ($vr in $p.reserves) {
            $label = "ctx=$ctx ec=$ec vr=$vr kv=$($p.kv)"
            Write-Host "`n=== $label ===" -ForegroundColor Cyan

            Get-Process -Name 'basalt','basalt-bench','llama-server','llama-cli','llama' -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue }
            Start-Sleep -Milliseconds 500

            $a = @("--model",$Model,"-t","conv,struct,prose","-r","$Reps","--logs",$logDir,"--",
                   "--max-context","$ctx","--expert-cache","$ec","--vram-reserve-mib","$vr","--kv",$p.kv)
            if ($ExtraArgs) { $a += ($ExtraArgs -split '\s+') }

            $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
            try { $out = & $bench @a 2>&1 | Out-String } finally { $ErrorActionPreference = $prev }

            $tpsConv=0.0; $tpsStruct=0.0; $tpsProse=0.0
            foreach ($line in ($out -split "`n")) {
                if ($line -match "run\s+\d+\s+conv\s+([\d.]+)\s+tok/s")   { $tpsConv=[double]$matches[1] }
                if ($line -match "run\s+\d+\s+struct\s+([\d.]+)\s+tok/s") { $tpsStruct=[double]$matches[1] }
                if ($line -match "run\s+\d+\s+prose\s+([\d.]+)\s+tok/s")  { $tpsProse=[double]$matches[1] }
            }
            $vramFree="?"
            $engineLog = Join-Path $logDir "engine.log"
            if (Test-Path $engineLog) {
                $m = [regex]::Matches((Get-Content $engineLog -Raw), "(\d+) MiB of VRAM free")
                if ($m.Count -gt 0) { $vramFree = $m[$m.Count-1].Groups[1].Value }
            }
            $primary = if ($tpsConv -gt 0) { $tpsConv } elseif ($tpsStruct -gt 0) { $tpsStruct } else { 0.0 }
            $results += [pscustomobject]@{
                Label=$label; Ctx=$ctx; Expert=$ec; Reserve=$vr; Kv=$p.kv
                ConvTPS=$tpsConv; StructTPS=$tpsStruct; ProseTPS=$tpsProse
                DecodeTPS=$primary; VRAMFree=$vramFree
            }
            Write-Host "  conv=$tpsConv struct=$tpsStruct prose=$tpsProse tok/s | VRAM free=${vramFree}MiB" -ForegroundColor White
        }
    }
}

$ok = @($results | Where-Object { $_.DecodeTPS -gt 0 })
if ($ok.Count -eq 0) {
    Write-Host "`n[ERROR] No successful configs. Model may not load on this GPU. Logs: $logDir" -ForegroundColor Red
    exit 1
}
$ranked = $ok | Sort-Object DecodeTPS -Descending
Write-Host "`n===== RESULTS ($modelName) =====" -ForegroundColor Green
$i=0
foreach ($r in $ranked) { $i++; Write-Host "$i | $($r.Label) | conv=$($r.ConvTPS) struct=$($r.StructTPS) prose=$($r.ProseTPS)" -ForegroundColor White }

$stem = [System.IO.Path]::GetFileNameWithoutExtension($Model)
$jsonPath = Join-Path $PSScriptRoot "bench_${stem}_results.json"
$mdPath = Join-Path $PSScriptRoot "bench_${stem}_report.md"
$ranked | ConvertTo-Json -Depth 3 | Out-File -FilePath $jsonPath -Encoding utf8

$lines=@()
$lines += "# $modelName 配置扫描报告"
$lines += ""
$lines += "**日期**: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
$lines += "**模型**: $Model"
$lines += "**Preset**: $Preset / kv=$($p.kv)"
$lines += ""
$lines += "| Rank | 配置 | conv t/s | struct t/s | prose t/s | VRAM free |"
$lines += "|---|---|---|---|---|---|"
$i=0
foreach ($r in $ranked) { $i++; $lines += "| $i | $($r.Label) | $($r.ConvTPS) | $($r.StructTPS) | $($r.ProseTPS) | $($r.VRAMFree) MiB |" }
$lines += ""
$lines += "**最快**: $($ranked[0].Label) — conv $($ranked[0].ConvTPS) t/s"
$lines | Out-File -FilePath $mdPath -Encoding utf8
Write-Host "`nJSON: $jsonPath`nMD: $mdPath" -ForegroundColor Green
Write-Host "[SCAN] Done." -ForegroundColor Green
