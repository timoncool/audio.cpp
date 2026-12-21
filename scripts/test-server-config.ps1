using namespace System.Management.Automation.Language

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$path = Join-Path $PSScriptRoot "build_windows.ps1"
$tokens = $parseErrors = $null
$ast = [Parser]::ParseFile($path, [ref]$tokens, [ref]$parseErrors)
if ($parseErrors.Count) {
    throw ($parseErrors -join [Environment]::NewLine)
}

$statements = $ast.EndBlock.Statements
$configure = @($statements | Where-Object { $_.Extent.Text -eq 'Invoke-Checked $cmake $configureArgs' })
if ($configure.Count -ne 1) {
    throw "Expected one CMake configure invocation"
}
$index = $statements.IndexOf($configure[0])
if ($index -lt 1 -or $statements[$index - 1] -isnot [IfStatementAst]) {
    throw "Expected a conditional immediately before CMake configure"
}
$condition = [scriptblock]::Create($statements[$index - 1].Extent.Text)

$original = @("-G", "Ninja", "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache")
$cases = 0
foreach ($Preset in "windows-cuda-release", "windows-cpu-release", "windows-vulkan-release") {
    $isCudaPreset = $Preset -eq "windows-cuda-release"
    $isVulkanPreset = $Preset -eq "windows-vulkan-release"
    foreach ($DeploymentBuild in $true, $false) {
        foreach ($Target in "audiocpp_server", "audiocpp_cli") {
            foreach ($CpuArch in "all-variants", "all", "native", "avx2", "baseline", "") {
                $configureArgs = $original.Clone()
                . $condition
                $expected = $original
                if ($DeploymentBuild -and $Target -eq "audiocpp_server" -and $CpuArch -eq "all-variants") {
                    $expected += @("--fresh", "-DGGML_CUDA_NCCL=OFF")
                }
                if (($configureArgs -join '|') -cne ($expected -join '|')) {
                    throw "$Preset deployment=$DeploymentBuild target=$Target cpu='$CpuArch': expected [$expected], got [$configureArgs]"
                }
                $cases++
            }
        }
    }
}
Write-Host "Passed $cases configure argument checks (CUDA, CPU, Vulkan)"
