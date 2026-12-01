$ErrorActionPreference = "Stop"

# Enable unsigned CEP extensions for Premiere Pro (CSXS 9 through 12)
foreach ($ver in @("CSXS.9", "CSXS.10", "CSXS.11", "CSXS.12")) {
    $regPath = "HKCU:\Software\Adobe\$ver"
    if (-not (Test-Path $regPath)) {
        New-Item -Path $regPath -Force | Out-Null
    }
    Set-ItemProperty -Path $regPath -Name "PlayerDebugMode" -Value "1" -Type String
}

$dest = Join-Path $env:APPDATA "Adobe\CEP\extensions\com.autofoley.ai"
New-Item -ItemType Directory -Path (Split-Path $dest -Parent) -Force | Out-Null
if (Test-Path $dest) {
    Remove-Item -Path $dest -Recurse -Force
}

$src = Split-Path -Parent $MyInvocation.MyCommand.Path
Copy-Item -Path $src -Destination $dest -Recurse -Force
Write-Host "Installed AutoFoley AI Premiere Pro plugin to: $dest"
Write-Host "Restart Premiere Pro -> Window -> Extensions -> AutoFoley AI · Sound Design"
