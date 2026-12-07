# TokenCut installer (Windows PowerShell):
#   irm https://github.com/Masooma-Ali/TokenCut/releases/latest/download/install.ps1 | iex
# Installs uv (Astral's Python tool manager) if missing, then the tokencut command in its own
# environment, then runs `tokencut setup`. Re-run it to update.
# $env:TOKENCUT_PACKAGE overrides what is installed (e.g. git+https://github.com/Masooma-Ali/TokenCut).
$ErrorActionPreference = "Stop"
$pkg = if ($env:TOKENCUT_PACKAGE) { $env:TOKENCUT_PACKAGE } else { "tokencut-proxy" }
$log = Join-Path $env:TEMP "tokencut-install.log"
Set-Content -Path $log -Value ""
function Step($text) { Write-Host " ... $text" -ForegroundColor DarkGray -NoNewline }
function Done($text) { Write-Host "`r + $text                              " -ForegroundColor Green }
function Fail($text) { Write-Host "`r x $text" -ForegroundColor Red; Write-Host "   details: $log"; exit 1 }
Write-Host "`n TokenCut installer`n" -ForegroundColor White
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Step "Installing uv (Python tool manager)"
    try { irm https://astral.sh/uv/install.ps1 | iex *>> $log } catch { Fail "Could not install uv" }
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
    Done "uv installed"
}
Step "Installing TokenCut"
try {
    if ((uv tool list 2>$null) -match '^tokencut-proxy ') {
        uv tool upgrade --quiet tokencut-proxy *>> $log
    } else {
        uv tool install --quiet --python 3.12 $pkg *>> $log
    }
    if ($LASTEXITCODE -ne 0) { throw "uv failed" }
} catch { Fail "Could not install TokenCut" }
Done "TokenCut installed"
uv tool update-shell *> $null
$env:Path = "$(uv tool dir --bin);$env:Path"
tokencut setup
Write-Host "`n Open a new terminal, go to your project folder and run: tokencut`n"
