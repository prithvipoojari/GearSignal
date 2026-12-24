# Start an existing Ollama installation. Never download a model implicitly.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$tools = Join-Path $root '.tools'
$exe = Join-Path $tools 'ollama\ollama.exe'
$endpoint = 'http://127.0.0.1:11434/api/tags'

function Get-GearSignalModels {
    try {
        return Invoke-RestMethod -Uri $endpoint -TimeoutSec 3
    }
    catch {
        return $null
    }
}

$catalog = Get-GearSignalModels
if ($null -eq $catalog) {
    if (Test-Path -LiteralPath $exe) {
        $env:OLLAMA_MODELS = Join-Path $tools 'models'
    }
    else {
        $exe = (Get-Command ollama.exe -CommandType Application).Source
    }
    $env:OLLAMA_HOST = '127.0.0.1:11434'
    $env:OLLAMA_NO_CLOUD = '1'
    $server = Start-Process -FilePath $exe -ArgumentList 'serve' -WindowStyle Hidden -PassThru
    for ($attempt = 0; $attempt -lt 20; $attempt++) {
        Start-Sleep -Seconds 1
        $catalog = Get-GearSignalModels
        if ($null -ne $catalog -or $server.HasExited) { break }
    }
}
if ($null -eq $catalog) { throw 'Could not reach Ollama on port 11434.' }
if ($catalog.models.name -notcontains 'qwen3:4b') {
    throw 'The local Ollama server has no qwen3:4b model. Check available storage before pulling it.'
}
$catalog.models | Where-Object name -eq 'qwen3:4b' | Select-Object name, digest, size
