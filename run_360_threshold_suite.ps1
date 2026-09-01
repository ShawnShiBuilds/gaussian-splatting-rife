param(
    [string[]]$Scenes = @("bicycle", "counter", "garden", "kitchen", "room", "stump")
)

$ErrorActionPreference = "Stop"

$Python = "D:\AIProject\envs\gaussian_splatting\python.exe"
$DataRoot = "D:\AIProject\paper\gaussian-splatting\data\360_v2"
$BaselineRoot = "D:\AIProject\paper\gaussian-splatting-440k"
$OpacityShRoot = $PSScriptRoot
$Thresholds = @("0.001", "0.002", "0.005", "0.01", "0.02", "0.05", "0.1")
$LogRoot = Join-Path $OpacityShRoot "output\360-threshold-suite-logs"

New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null

function Invoke-LoggedStep {
    param(
        [string]$Name,
        [string]$WorkingDirectory,
        [string[]]$Arguments,
        [string]$CompletionPath
    )

    if (Test-Path -LiteralPath $CompletionPath) {
        Write-Host "[skip] $Name"
        return
    }

    $StdoutPath = Join-Path $LogRoot "$Name.stdout.log"
    $StderrPath = Join-Path $LogRoot "$Name.stderr.log"
    Write-Host "[run] $Name"
    Write-Host "      stdout: $StdoutPath"
    Write-Host "      stderr: $StderrPath"
    $Process = Start-Process `
        -FilePath $Python `
        -ArgumentList $Arguments `
        -WorkingDirectory $WorkingDirectory `
        -WindowStyle Hidden `
        -RedirectStandardOutput $StdoutPath `
        -RedirectStandardError $StderrPath `
        -Wait `
        -PassThru
    if ($Process.ExitCode -ne 0) {
        throw "$Name failed with exit code $($Process.ExitCode); see $StderrPath"
    }

    if (-not (Test-Path -LiteralPath $CompletionPath)) {
        throw "$Name finished without creating $CompletionPath"
    }
}

foreach ($Scene in $Scenes) {
    $Source = Join-Path $DataRoot $Scene
    if (-not (Test-Path -LiteralPath $Source)) {
        throw "Scene does not exist: $Source"
    }

    $BaselineModel = Join-Path $BaselineRoot "output\$Scene-images2-30k-440k"
    $OpacityShModel = Join-Path $OpacityShRoot "output\$Scene-opacity-sh-images2-30k-440k"
    $BaselineSweep = Join-Path $OpacityShRoot "output\$Scene-3dgs-opacity-threshold-sweep-images2-30k-440k"
    $OpacityShSweep = Join-Path $OpacityShRoot "output\$Scene-opacity-threshold-sweep-images2-30k-440k"
    $Comparison = Join-Path $OpacityShRoot "output\$Scene-opacity-threshold-comparison-images2-30k-440k"

    Invoke-LoggedStep `
        -Name "$Scene-baseline-train" `
        -WorkingDirectory $BaselineRoot `
        -Arguments @(
            "train.py", "-s", $Source, "-m", $BaselineModel,
            "--images", "images_2", "-r", "2", "--iterations", "30000",
            "--max_gaussians", "440000", "--disable_viewer", "--quiet"
        ) `
        -CompletionPath (Join-Path $BaselineModel "point_cloud\iteration_30000\point_cloud.ply")

    Invoke-LoggedStep `
        -Name "$Scene-opacity-sh-train" `
        -WorkingDirectory $OpacityShRoot `
        -Arguments @(
            "train.py", "-s", $Source, "-m", $OpacityShModel,
            "--images", "images_2", "-r", "2", "--iterations", "30000",
            "--max_gaussians", "440000", "--disable_viewer", "--quiet"
        ) `
        -CompletionPath (Join-Path $OpacityShModel "point_cloud\iteration_30000\point_cloud.ply")

    Invoke-LoggedStep `
        -Name "$Scene-baseline-sweep" `
        -WorkingDirectory $OpacityShRoot `
        -Arguments (@(
            "opacity_threshold_sweep.py", "-m", $BaselineModel, "-s", $Source,
            "--images", "images_2", "-r", "2", "--iteration", "30000",
            "--split", "train", "--thresholds"
        ) + $Thresholds + @("--output", $BaselineSweep, "--quiet")) `
        -CompletionPath (Join-Path $BaselineSweep "summary.json")

    Invoke-LoggedStep `
        -Name "$Scene-opacity-sh-sweep" `
        -WorkingDirectory $OpacityShRoot `
        -Arguments (@(
            "opacity_threshold_sweep.py", "-m", $OpacityShModel, "-s", $Source,
            "--images", "images_2", "-r", "2", "--iteration", "30000",
            "--split", "train", "--thresholds"
        ) + $Thresholds + @("--output", $OpacityShSweep, "--quiet")) `
        -CompletionPath (Join-Path $OpacityShSweep "summary.json")

    Invoke-LoggedStep `
        -Name "$Scene-compare" `
        -WorkingDirectory $OpacityShRoot `
        -Arguments @(
            "compare_opacity_threshold_sweeps.py",
            "--scalar_summary", (Join-Path $BaselineSweep "summary.json"),
            "--sh_summary", (Join-Path $OpacityShSweep "summary.json"),
            "--output", $Comparison
        ) `
        -CompletionPath (Join-Path $Comparison "comparison.json")
}

Write-Host "All requested scenes completed."
