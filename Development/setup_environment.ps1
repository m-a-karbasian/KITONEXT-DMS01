$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$runtime = Join-Path $root '.python311'
$target = Join-Path $runtime 'tools\python.exe'
$hostPython = (Get-Command python.exe).Source

# Install a private CPython distribution without changing PATH or global packages.
if (!(Test-Path -LiteralPath $target)) {
    $stage = Join-Path $root ('.python-stage-' + [guid]::NewGuid())
    New-Item -ItemType Directory -Path $stage | Out-Null
    try {
        $archive = Join-Path $stage 'python.zip'
        Invoke-WebRequest -UseBasicParsing -Uri 'https://api.nuget.org/v3-flatcontainer/python/3.11.9/python.3.11.9.nupkg' -OutFile $archive
        $expanded = Join-Path $stage 'runtime'
        Expand-Archive -LiteralPath $archive -DestinationPath $expanded
        & (Join-Path $expanded 'tools\python.exe') -I -c "import struct,sys; assert sys.version_info[:3]==(3,11,9) and struct.calcsize('P')==8"
        if ($LASTEXITCODE -ne 0) { throw 'Private Python verification failed.' }
        if (Test-Path -LiteralPath $runtime) { throw "Destination already exists: $runtime" }
        Move-Item -LiteralPath $expanded -Destination $runtime
    } finally {
        $resolvedStage = (Resolve-Path -LiteralPath $stage).Path
        if ((Split-Path $resolvedStage -Parent) -eq $root -and (Split-Path $resolvedStage -Leaf) -match '^\.python-stage-[a-f0-9-]{36}$') {
            Remove-Item -LiteralPath $resolvedStage -Recurse -Force
        }
    }
}
& $hostPython -m pip --isolated --python $target install --index-url https://pypi.org/simple --only-binary=:all: --require-hashes -r (Join-Path $PSScriptRoot 'requirements-win311.txt')
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
& $target -E -s (Join-Path $PSScriptRoot 'check_environment.py')
if ($LASTEXITCODE -ne 0) { throw 'Environment verification failed.' }
