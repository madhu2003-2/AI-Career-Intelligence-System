$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
& "$PSScriptRoot\venv\Scripts\python.exe" -m streamlit run "$PSScriptRoot\web_app\app.py"
