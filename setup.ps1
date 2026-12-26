# Gets the studio ready on a Windows PC. Everything goes into this folder, nothing is installed in Windows.
# Safe to run again at any time: it only adds what is missing, and a broken download carries on where it stopped.
#   powershell -ExecutionPolicy Bypass -File setup.ps1
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$load = "tools\_download"
$sys = "$env:SystemRoot\System32"                                        # the curl and tar of Windows: started from Git Bash there are others in front, and that tar knows no zip

function Fail($text) { Write-Host ""; Write-Host "STOPPED: $text" -ForegroundColor Yellow; exit 1 }

function Get-Tool($what, $size, $url, $sum, $inside, $target) {
    # one zip file from the internet -> checked, unpacked, moved to its place
    $zip = Join-Path $load ($url.Split("/")[-1])
    New-Item -ItemType Directory -Force $load | Out-Null
    for ($try = 1; $try -le 2; $try++) {
        if (-not ((Test-Path $zip) -and (Get-FileHash $zip -Algorithm SHA256).Hash -eq $sum)) {
            Write-Host "Downloading $what ($size) ..."
            & "$sys\curl.exe" --location --fail --retry 8 --retry-delay 3 --connect-timeout 30 --continue-at - --progress-bar --output $zip $url
            if ($LASTEXITCODE -ne 0) { if ($try -eq 1) { Remove-Item $zip -ErrorAction SilentlyContinue; continue }; Fail "$what could not be downloaded. Is the internet working? Run setup again, it carries on." }
        }
        if ((Get-FileHash $zip -Algorithm SHA256).Hash -eq $sum) { break }
        Remove-Item $zip
        if ($try -eq 2) { Fail "The download of $what arrived damaged twice. Run setup again later." }
    }
    Write-Host "Unpacking $what ..."
    $box = Join-Path $load "unpacked"
    if (Test-Path $box) { Remove-Item $box -Recurse -Force }
    New-Item -ItemType Directory -Force $box | Out-Null
    & "$sys\tar.exe" -xf $zip -C $box
    if ($LASTEXITCODE -ne 0) { Fail "$what could not be unpacked. Is there enough room on the disk?" }
    Move-Item (Join-Path $box $inside) $target
    Remove-Item $box -Recurse -Force
    Remove-Item $zip
}

if (-not [Environment]::Is64BitOperatingSystem -or [Environment]::OSVersion.Version.Build -lt 17763) { Fail "This needs a 64-bit Windows 10 (version 1809 or newer) or Windows 11." }
$free = [math]::Round((New-Object IO.DriveInfo ((Get-Location).Path.Substring(0, 1))).AvailableFreeSpace / 1GB)
if ($free -lt 6 -and -not (Test-Path "tools\blender\blender.exe")) { Fail "Only $free GB are free on this drive. The studio needs about 4 GB, and every minute of film another 1 GB. Put the folder on a drive with 15 GB or more." }

if (-not (Test-Path "tools\blender\blender.exe")) {
    Get-Tool "Blender 5.2.6" "406 MB" "https://download.blender.org/release/Blender5.2/blender-5.2.6-windows-x64.zip" "005457c5228eb777adadc3587a8d8eef864cac730b92001f6cffd1918c1f033e" "blender-5.2.6-windows-x64" "tools\blender"
}
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue) -and -not (Test-Path "tools\ffmpeg\bin\ffmpeg.exe")) {
    Get-Tool "ffmpeg 8.0.1" "106 MB" "https://github.com/GyanD/codexffmpeg/releases/download/8.0.1/ffmpeg-8.0.1-essentials_build.zip" "e2aaeaa0fdbc397d4794828086424d4aaa2102cef1fb6874f6ffd29c0b88b673" "ffmpeg-8.0.1-essentials_build" "tools\ffmpeg"
}

# Python comes with Blender. A computer without the Visual C++ files gets them from Blender too.
$python = "tools\blender\5.2\python\bin\python.exe"
if (-not (Test-Path "$env:SystemRoot\System32\vcruntime140_1.dll")) { Copy-Item "tools\blender\blender.crt\vcruntime140*.dll", "tools\blender\blender.crt\msvcp140*.dll" (Split-Path $python) }
$works = $false
if (Test-Path ".venv\Scripts\python.exe") { try { & ".venv\Scripts\python.exe" -c "import numpy, scipy, cv2, PIL, soundfile, requests, fontTools, uharfbuzz, freetype, imageio" 2>$null; $works = $LASTEXITCODE -eq 0 } catch { } }
if (-not $works) {
    Write-Host "Getting the Python libraries (about 130 MB) ..."
    & $python -m venv --clear .venv
    if ($LASTEXITCODE -ne 0) { Fail "The Python of Blender does not start." }
    & ".venv\Scripts\python.exe" -m pip install --quiet --disable-pip-version-check --retries 8 --only-binary :all: -r requirements.txt
    if ($LASTEXITCODE -ne 0) { Fail "The Python libraries could not be downloaded. Run setup again, it carries on." }
}
if ((Test-Path $load) -and -not (Get-ChildItem $load)) { Remove-Item $load }

if (-not (Test-Path ".env.local") -and -not (Test-Path ".env")) {
    if (Test-Path ".env.example") { Copy-Item ".env.example" ".env.local" }
    else { Set-Content -Path ".env.local" -Encoding ascii -Value "# Your secret key from elevenlabs.io (for voices and music). Paste it after the = and save. Never show it to anybody.", "ELEVENLABS_API_KEY=" }
}
Write-Host ""
& ".venv\Scripts\python.exe" studio\cli.py doctor
Write-Host ""
Write-Host "Ready. In Claude Code, in this folder, write:   /video your idea"
