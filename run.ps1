$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Start-Process "http://127.0.0.1:8000"
& .\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000
