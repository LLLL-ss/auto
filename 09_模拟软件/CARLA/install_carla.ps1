$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$archive = Join-Path $root 'CARLA_1.0.zip'
$runtime = Join-Path $root 'runtime'
$staging = Join-Path $root 'runtime.extracting'

if (-not (Test-Path -LiteralPath $archive -PathType Leaf)) {
    throw "CARLA_1.0.zip not found. Finish the download before installing."
}

$executables = @('CarlaUnreal.exe', 'CarlaUE5.exe')
$installed = Get-ChildItem -LiteralPath $runtime -Recurse -File -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -in $executables } | Select-Object -First 1

if (-not $installed) {
    if (Test-Path -LiteralPath $runtime) {
        $existing = Get-ChildItem -LiteralPath $runtime -Force -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($existing) {
            throw "runtime already contains files but no CARLA executable was found; inspect it before extracting: $runtime"
        }
        [System.IO.Directory]::Delete($runtime)
    }
    if (Test-Path -LiteralPath $staging) {
        throw "An earlier extraction directory exists; inspect it before retrying: $staging"
    }

    $freeBytes = (Get-PSDrive -Name ([System.IO.Path]::GetPathRoot($root).Substring(0, 1))).Free
    $archiveBytes = (Get-Item -LiteralPath $archive).Length
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zipFile = [System.IO.Compression.ZipFile]::OpenRead($archive)
    try {
        $expandedBytes = ($zipFile.Entries | Measure-Object -Property Length -Sum).Sum
    } finally {
        $zipFile.Dispose()
    }
    $requiredBytes = [long]$expandedBytes + 25GB
    if ($freeBytes -lt $requiredBytes) {
        $requiredGB = [math]::Round($requiredBytes / 1GB, 1)
        $freeGB = [math]::Round($freeBytes / 1GB, 1)
        throw "Extraction needs about $requiredGB GB free including a 25 GB safety margin; this drive has $freeGB GB."
    }

    Write-Host ("Extracting CARLA into {0} (about {1:N1} GB expanded). This can take several minutes." -f $runtime, ($expandedBytes / 1GB))
    New-Item -ItemType Directory -Path $staging | Out-Null
    Expand-Archive -LiteralPath $archive -DestinationPath $staging
    $stagedExecutable = Get-ChildItem -LiteralPath $staging -Recurse -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -in $executables } | Select-Object -First 1
    if (-not $stagedExecutable) {
        throw "Extraction completed but no CARLA Windows executable was found under $staging."
    }
    $stagedRelative = $stagedExecutable.FullName.Substring($staging.Length + 1)
    Move-Item -LiteralPath $staging -Destination $runtime
    $installed = Get-Item -LiteralPath (Join-Path $runtime $stagedRelative)
}

Write-Host "CARLA executable: $($installed.FullName)"
$python = 'E:\Python\python.exe'
if ($env:PYTHON_HOME) {
    $configuredPython = Join-Path $env:PYTHON_HOME 'python.exe'
    if (Test-Path -LiteralPath $configuredPython -PathType Leaf) { $python = $configuredPython }
}
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    $command = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($command) {
        & $command.Source -3.10 -c "import sys,struct; sys.exit(0 if struct.calcsize('P') == 8 else 1)"
        if ($LASTEXITCODE -eq 0) { $python = 'py.exe' }
    }
}
if ($python -eq 'py.exe') {
    & py.exe -3.10 (Join-Path $root 'prepare_python_api.py')
} else {
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        throw "A 64-bit Python matching one of the packaged CARLA wheels was not found."
    }
    & $python (Join-Path $root 'prepare_python_api.py')
}
if ($LASTEXITCODE -ne 0) { throw "Installing the CARLA Python API failed with exit code $LASTEXITCODE." }
Write-Host 'CARLA runtime and local Python API are ready.'
