# Assemble a standalone VoiceIsolator folder (zero .venv dependency)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Dist = Join-Path $Root "dist\VoiceIsolator"
$Runtime = Join-Path $Dist "runtime"
$ModelDir = Join-Path $Dist "model"

New-Item -ItemType Directory -Force -Path $Runtime, $ModelDir | Out-Null

# 1. Main executable
Copy-Item -Force (Join-Path $Root "native\target\release\voice-isolator-win.exe") $Dist

# 2. Required ONNX Runtime + CUDA 13 + cuDNN 9 DLLs from .venv
#    (Exclude unused DLLs like cufft/curand/cudnn_adv/nvrtc/nvJitLink/tensorrt to save ~625 MB)
$SitePkgs = Join-Path $Root ".venv\Lib\site-packages"
$DllDirs = @(
    (Join-Path $SitePkgs "onnxruntime\capi"),
    (Join-Path $SitePkgs "nvidia\cu13\bin\x86_64"),
    (Join-Path $SitePkgs "nvidia\cudnn\bin")
)
$AllowedDlls = @(
    "onnxruntime.dll",
    "onnxruntime_providers_shared.dll",
    "onnxruntime_providers_cuda.dll",
    "cublas64_13.dll",
    "cublasLt64_13.dll",
    "cudart64_13.dll",
    "cudnn64_9.dll",
    "cudnn_ops64_9.dll",
    "cudnn_graph64_9.dll",
    "cudnn_heuristic64_9.dll",
    "cudnn_cnn64_9.dll",
    "cudnn_engines_precompiled64_9.dll",
    "cudnn_engines_runtime_compiled64_9.dll",
    "cudnn_engines_tensor_ir64_9.dll"
)
Get-ChildItem -Path $Runtime -Filter "*.dll" -ErrorAction SilentlyContinue | Where-Object {
    $AllowedDlls -notcontains $_.Name
} | Remove-Item -Force
foreach ($d in $DllDirs) {
    if (Test-Path $d) {
        Get-ChildItem -Path $d -Filter "*.dll" | Where-Object {
            $AllowedDlls -contains $_.Name
        } | ForEach-Object {
            Copy-Item -Force $_.FullName $Runtime
        }
    }
}

# 3. Native FP16-KV model (low VRAM & fast inference)
Get-ChildItem -Path $ModelDir -Filter "*.onnx" -ErrorAction SilentlyContinue | Remove-Item -Force
Copy-Item -Force (Join-Path $Root "model\unrolled\model_f8_kv16_native.onnx") $ModelDir

$TotalBytes = (Get-ChildItem -Recurse $Dist | Measure-Object -Property Length -Sum).Sum
$TotalMB = [math]::Round($TotalBytes / 1MB, 1)
Write-Host "Packaged standalone app to $Dist ($TotalMB MB)"
