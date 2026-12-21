# Launch the Shafah app with the project's conda env (PowerShell). Usage:  .\run_app.ps1   (then open http://127.0.0.1:7860)
$E = "C:\Users\LaptopV\miniforge3\envs\lrwar"
$env:PATH = "$E;$E\Library\bin;$E\Library\mingw-w64\bin;$E\Scripts;$env:PATH"
$env:PYTHONUTF8 = "1"
Set-Location $PSScriptRoot
& "$E\python.exe" -u -X utf8 -m app.app
