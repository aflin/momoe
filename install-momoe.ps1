# MoMoE: one-line installer for Windows (x86-64) with an NVIDIA graphics card. In PowerShell:
#
#     irm https://rampart.dev/install-momoe.ps1 | iex
#
# What it does, in order (and nothing else):
#   1. finds out which PC this is (graphics card, driver) to pick the right download: the CUDA 13 build with NVIDIA
#      driver 580 or newer, the CUDA 12 build with an older one (576 or newer);
#   2. downloads that file from the release (its name and SHA-256 are in the release's install-manifest.txt) and checks it;
#   3. unpacks it into %USERPROFILE%\momoe ($env:MOMOE_DIR to choose another folder). A MoMoE installed there before by
#      this script is updated: the new version is unpacked beside it and your models, packs, configs and logs are moved
#      into it; the previous version's folder stays as momoe.previous until you remove it;
#   4. runs MoMoE's setup (momoe setup), which asks which model to install ($env:MOMOE_NO_SETUP=1 skips it). Setup
#      installs Python for your user account if the PC has none, and NVIDIA's CUDA libraries into its own Python
#      environment if the PC has none.
#
# Nothing needs administrator rights and nothing is written outside that folder, except what setup itself does.
#
# Settings (all optional, as environment variables): MOMOE_DIR, MOMOE_CUDA (12 or 13: overrides the choice from the
# driver), MOMOE_NO_SETUP=1, MOMOE_SETUP_ARGS (options for setup, e.g. "--family ornith --yes"), MOMOE_FEED (the
# release folder's address; default GitHub's latest release of aflin/momoe).

# Everything is one function, called on the last line: a download that stops half-way runs nothing. It returns rather
# than exits, so the PowerShell window stays open with the message.
function Install-MoMoE {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'                 # (Windows PowerShell 5's progress bar slows downloads 10x)
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $feed = if ($env:MOMOE_FEED) { $env:MOMOE_FEED.TrimEnd('/') } else { 'https://github.com/aflin/momoe/releases/latest/download' }
    $dir = if ($env:MOMOE_DIR) { $env:MOMOE_DIR.TrimEnd('\', '/') } else { Join-Path $env:USERPROFILE 'momoe' }
    function Say($msg) { Write-Host $msg }
    function Warn($msg) { Write-Host ""; Write-Host "  !! $msg" -ForegroundColor Yellow; Write-Host "" }
    function Fail($msg) { Write-Host "momoe installer: $msg" -ForegroundColor Red; throw 'momoe-install-stopped' }

    try {
        # ---- 1. this PC
        if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -ne 'AMD64') {
            Fail "MoMoE's Windows build is for 64-bit x86 PCs (this one is $env:PROCESSOR_ARCHITECTURE)."
        }
        $smi = (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue).Source
        if (-not $smi -and (Test-Path "$env:SystemRoot\System32\nvidia-smi.exe")) { $smi = "$env:SystemRoot\System32\nvidia-smi.exe" }
        if (-not $smi) {
            Fail "no NVIDIA driver was found (nvidia-smi). MoMoE's ready-made Windows build needs an NVIDIA card and its driver (https://www.nvidia.com/drivers). For an AMD card, download https://github.com/aflin/momoe and run START-HERE.bat."
        }
        $rows = & $smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader 2>$null
        if (-not $rows) { Fail "nvidia-smi gave no answer; is the NVIDIA driver working? (run nvidia-smi to see)" }
        $cards = @($rows | ForEach-Object { $f = $_ -split ',\s*'; [pscustomobject]@{ Name = $f[0]; Driver = $f[1]; Cap = [int]($f[2] -replace '\.', '') } })
        $driver = $cards[0].Driver
        $major = [int]($driver -split '\.')[0]
        $newest = ($cards | Measure-Object Cap -Maximum).Maximum
        $oldest = ($cards | Measure-Object Cap -Minimum).Minimum
        Say "This PC: Windows x86-64, NVIDIA driver $driver, cards: $(($cards | ForEach-Object Name) -join ', ')"

        $cu = if ($env:MOMOE_CUDA) { $env:MOMOE_CUDA } elseif ($major -ge 580) { '13' } else { '12' }
        if ($cu -notin '12', '13') { Fail "MOMOE_CUDA is 12 or 13 (it is '$cu')" }
        if ($cu -eq '12' -and $major -lt 576) {
            Fail "driver $driver is too old: MoMoE's Windows builds need NVIDIA driver 576 or newer (580 or newer for the CUDA 13 build). Update the driver (https://www.nvidia.com/drivers) and run this again."
        }
        if ($cu -eq '13' -and $major -lt 580) {
            Fail "the CUDA 13 build needs NVIDIA driver 580 or newer (this one is $driver). Update the driver, or set `$env:MOMOE_CUDA = '12'."
        }
        if ($oldest -lt 75 -or ($cu -eq '12' -and $oldest -lt 80)) {
            $hint = if ($oldest -ge 75) { 'With driver 580 or newer the CUDA 13 build has it.' } else { 'Download https://github.com/aflin/momoe and run START-HERE.bat: it compiles an engine for older cards.' }
            Fail "a card here (compute capability $oldest) is not in the CUDA $cu build. $hint"
        }
        if ($cu -eq '12' -and $newest -ge 120) {
            Warn ("WARNING: this is an RTX 50 / Blackwell card with a driver older than 580, so it gets the CUDA 12 build.`n" +
                  "     Upstream Strata reports that its engines built with CUDA 12.8 crashed on long prompts on these cards`n" +
                  "     (its issues #220 and #224). We have not checked this ourselves. Updating the NVIDIA driver to 580 or`n" +
                  "     newer gets the CUDA 13 build, which does not have this problem.")
        }
        if ($cu -eq '12' -and $newest -ge 100) {
            Warn ("WARNING: Qwen4-35B-A3B on this card with the CUDA 12 build: upstream Strata reports it about 9 times`n" +
                  "     slower than with the CUDA 13 build (we have not measured it). Driver 580 or newer gets the CUDA 13 build.")
        }

        # ---- 2. the download
        $want = "windows-x86_64-cu$cu.zip"
        $tmp = Join-Path ([IO.Path]::GetTempPath()) ("momoe-install-" + [guid]::NewGuid().ToString('N').Substring(0, 8))
        New-Item -ItemType Directory -Path $tmp | Out-Null
        try {
            try { $manifest = (Invoke-WebRequest -UseBasicParsing "$feed/install-manifest.txt").Content }
            catch { Fail "cannot read $feed/install-manifest.txt (no network, or no release there yet)." }
            if ($manifest -is [byte[]]) { $manifest = [Text.Encoding]::UTF8.GetString($manifest) }
            $line = $manifest -split "`r?`n" | Where-Object { $_ -match "\s(momoe-\S*-$([regex]::Escape($want)))$" } | Select-Object -First 1
            if (-not $line) { Fail "the release has no $want. Its files: $(($manifest -split "`r?`n" | ForEach-Object { ($_ -split '\s+')[-1] }) -join ' ')" }
            $sum, $file = ($line -split '\s+')[0], ($line -split '\s+')[-1]
            Say "Downloading $file ..."
            try { Invoke-WebRequest -UseBasicParsing "$feed/$file" -OutFile (Join-Path $tmp $file) }
            catch { Fail "the download of $file failed; run this again (it starts afresh)." }
            if ((Get-FileHash -Algorithm SHA256 (Join-Path $tmp $file)).Hash -ne $sum.ToUpper()) {
                Fail "$file does not match its SHA-256 in the release: not installed. Run this again."
            }

            # ---- 3. unpack (an update keeps the models, packs, configs and logs)
            $new = "$dir.new"
            if (Test-Path $new) { Remove-Item -Recurse -Force $new }
            New-Item -ItemType Directory -Path $new -Force | Out-Null
            Say "Unpacking into $dir ..."
            $unz = Join-Path $tmp 'unzip'
            $tar = Join-Path $env:SystemRoot 'System32\tar.exe'
            if (Test-Path $tar) { New-Item -ItemType Directory -Path $unz | Out-Null; & $tar -xf (Join-Path $tmp $file) -C $unz; if ($LASTEXITCODE) { Fail "could not unpack $file." } }
            else { Expand-Archive -Path (Join-Path $tmp $file) -DestinationPath $unz }
            $top = Get-ChildItem $unz -Directory | Select-Object -First 1
            Get-ChildItem -Force $top.FullName | Move-Item -Destination $new
            if (Test-Path $dir) {
                if (-not (Test-Path (Join-Path $dir 'RELEASE.json'))) {
                    Remove-Item -Recurse -Force $new
                    Fail "$dir exists and was not installed by this script (a git clone?): nothing was changed. Update it with its UPDATE.bat, or set `$env:MOMOE_DIR to another folder."
                }
                if (Test-Path (Join-Path $dir '.venv\Scripts\python.exe')) {
                    $state = & cmd /c "`"$dir\momoe.bat`" status" 2>$null
                    if ($state -match '^State:\s*ready') {
                        Remove-Item -Recurse -Force $new
                        Fail "a model is running from ${dir}: stop it first ($dir\momoe.bat stop) and run this again."
                    }
                }
                foreach ($d in 'models', 'packs', 'mtp', 'marks', 'config', 'logs', '.venv') {   # (marks: --leave-model-folder's finish marks)
                    $old = Join-Path $dir $d
                    if (-not (Test-Path $old)) { continue }
                    $dst = Join-Path $new $d
                    if (Test-Path $dst) { Remove-Item -Recurse -Force $dst }
                    Move-Item $old $dst
                }
                if (Test-Path "$dir.previous") { Remove-Item -Recurse -Force "$dir.previous" }
                Move-Item $dir "$dir.previous"
                Say "The previous version is in $dir.previous (your models, packs and configs moved to the new one); remove it when this one works."
            }
            Move-Item $new $dir
            $version = (Get-Content -Raw (Join-Path $dir 'RELEASE.json') | ConvertFrom-Json).version
            Say "MoMoE $version is in $dir (CUDA $cu)."
        }
        finally { Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue }

        # ---- 4. setup
        if ($env:MOMOE_NO_SETUP) {
            Say "Next: $dir\momoe.bat setup   (or double-click START-HERE.bat in $dir)"
        } else {
            Say "Starting MoMoE's setup ..."
            $setupArgs = if ($env:MOMOE_SETUP_ARGS) { $env:MOMOE_SETUP_ARGS } else { '' }
            & cmd /c "`"$dir\momoe.bat`" setup $setupArgs"
        }
    }
    catch {
        if ($_.Exception.Message -ne 'momoe-install-stopped') { Write-Host "momoe installer: $($_.Exception.Message)" -ForegroundColor Red }
    }
}

Install-MoMoE
