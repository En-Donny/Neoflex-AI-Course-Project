## Чтобы принудительно завершить все процессы Ollama, выполнить в PowerShell:
### Powershell:
```powershell
Get-Process ollama* -ErrorAction SilentlyContinue | Stop-Process -Force
```
### CMD:
```cmd
taskkill /F /IM ollama*.exe /T
```

## Проверить, что все процессы завершены:
### Powershell:
```powershell
Get-Process ollama* -ErrorAction SilentlyContinue
```
### CMD:
```cmd
tasklist | findstr /I ollama
```

## Запустить Ollama с параметрами параллельных запросов
### Powershell:
```powershell
$env:OLLAMA_CONTEXT_LENGTH = "8192"
$env:OLLAMA_NUM_PARALLEL = "2"
ollama serve
```
### CMD:
```cmd
set OLLAMA_NUM_PARALLEL=2
set OLLAMA_CONTEXT_LENGTH=8192
ollama serve
```
