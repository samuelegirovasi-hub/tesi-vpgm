import ctypes
import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = ROOT / "bin" / "llama_cpp"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Calcola l'impronta SHA-256 leggendo il file a blocchi (sicuro anche per file da 1+ GB)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def find_single_file(base_dir: Path, pattern: str, label: str) -> Path:
    """Cerca il file anche se lo zip è stato estratto in una sottocartella."""
    matches = sorted(base_dir.rglob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"Non ho trovato {label} ({pattern}) dentro {base_dir}. "
            "Controlla di aver estratto lo zip / spostato il file nella cartella giusta."
        )
    return matches[0]


def get_windows_ram_gb() -> float | None:
    """Legge la RAM fisica totale di Windows usando solo la libreria standard."""
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    try:
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return round(stat.ullTotalPhys / (1024 ** 3), 2)
    except Exception:
        pass
    return None


def get_windows_cpu_info() -> dict:
    """Rileva nome CPU, core fisici e thread logici tramite PowerShell."""
    logical_fallback = os.cpu_count() or 4
    info = {
        "cpu_name": platform.processor() or "unknown",
        "physical_cores": max(1, logical_fallback // 2),
        "logical_processors": logical_fallback,
    }
    try:
        cmd = [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_Processor | "
            "Select-Object Name, NumberOfCores, NumberOfLogicalProcessors | "
            "ConvertTo-Json -Compress",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if res.returncode == 0 and res.stdout.strip():
            raw = json.loads(res.stdout.strip())
            if isinstance(raw, list):
                names = [str(x.get("Name", "")).strip() for x in raw]
                info["cpu_name"] = " / ".join(dict.fromkeys(names))
                info["physical_cores"] = sum(int(x["NumberOfCores"]) for x in raw)
                info["logical_processors"] = sum(int(x["NumberOfLogicalProcessors"]) for x in raw)
            else:
                info["cpu_name"] = str(raw.get("Name", info["cpu_name"])).strip()
                info["physical_cores"] = int(raw["NumberOfCores"])
                info["logical_processors"] = int(raw["NumberOfLogicalProcessors"])
    except Exception:
        pass
    return info


def get_llama_version(server_exe: Path) -> str:
    """Esegue `llama-server.exe --version` e legge il numero di build."""
    res = subprocess.run(
        [str(server_exe), "--version"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    combined = "\n".join(
        line.strip()
        for line in (res.stdout + "\n" + res.stderr).splitlines()
        if line.strip()
    )
    return combined or f"exit_code={res.returncode} (versione non restituita)"


def main() -> None:
    print("Ricerca file di llama.cpp e del modello GGUF...")
    server_exe = find_single_file(BIN_DIR, "llama-server.exe", "llama-server.exe")
    model_gguf = find_single_file(MODELS_DIR, "*.gguf", "il modello .gguf")

    print("Lettura versione llama-server.exe e calcolo impronte SHA-256 (richiede 2-5 secondi)...")
    llama_version = get_llama_version(server_exe)
    server_sha256 = sha256_file(server_exe)
    model_sha256 = sha256_file(model_gguf)

    cpu_info = get_windows_cpu_info()
    ram_gb = get_windows_ram_gb()
    # Scelta standard per CPU: fissiamo i thread al numero di core fisici
    recommended_threads = max(1, int(cpu_info["physical_cores"]))

    manifest = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "hardware": {
            **cpu_info,
            "total_ram_gb": ram_gb,
            "ram_80pct_limit_gb": round(ram_gb * 0.80, 2) if ram_gb is not None else None,
        },
        "llama_cpp": {
            "server_executable_relpath": server_exe.relative_to(ROOT).as_posix(),
            "version_output": llama_version,
            "sha256": server_sha256,
            "size_mb": round(server_exe.stat().st_size / (1024 ** 2), 2),
        },
        "model": {
            "filename": model_gguf.name,
            "relpath": model_gguf.relative_to(ROOT).as_posix(),
            "sha256": model_sha256,
            "size_mb": round(model_gguf.stat().st_size / (1024 ** 2), 2),
        },
        "runtime_defaults": {
            "host": "127.0.0.1",
            "port": 8080,
            "threads": recommended_threads,
            "ctx_size": 2048,
            "temperature": 0.5,
            "top_p": 0.95,
            "max_new_tokens": 160,
            "seeds": [101, 202, 303],
        },
    }

    out_path = RESULTS_DIR / "llm_runtime_manifest.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print("\n✅ Registrazione completata con successo!")
    print(f"  File salvato        : {out_path}")
    print(f"  CPU rilevata        : {cpu_info['cpu_name']}")
    print(f"  Core fisici/logici  : {cpu_info['physical_cores']} fisici / {cpu_info['logical_processors']} logici -> thread fissati: {recommended_threads}")
    print(f"  RAM totale          : {ram_gb} GB (soglia 80% pilota: {manifest['hardware']['ram_80pct_limit_gb']} GB)")
    print(f"  llama-server.exe    : {manifest['llama_cpp']['server_executable_relpath']}")
    print(f"  Versione llama.cpp  : {llama_version.splitlines()[0]}")
    print(f"  SHA-256 server      : {server_sha256}")
    print(f"  Modello GGUF        : {model_gguf.name} ({manifest['model']['size_mb']} MB)")
    print(f"  SHA-256 modello     : {model_sha256}")


if __name__ == "__main__":
    main()