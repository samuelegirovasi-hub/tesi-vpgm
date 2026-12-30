import ctypes
import hashlib
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST_PATH = ROOT / "results" / "llm_runtime_manifest.json"
DEFAULT_CACHE_PATH = ROOT / "cache" / "llm_generations.jsonl"
DEFAULT_SERVER_LOG = ROOT / "cache" / "llama_server.log"


def get_system_ram_status() -> Dict[str, Optional[float]]:
    """Restituisce RAM usata, totale (GB) e percentuale su Windows (solo stdlib)."""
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
            total_gb = stat.ullTotalPhys / (1024 ** 3)
            used_gb = (stat.ullTotalPhys - stat.ullAvailPhys) / (1024 ** 3)
            return {
                "used_gb": round(used_gb, 2),
                "total_gb": round(total_gb, 2),
                "used_pct": round((used_gb / total_gb) * 100.0, 1),
            }
    except Exception:
        pass
    return {"used_gb": None, "total_gb": None, "used_pct": None}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_cache_key(
    *,
    model_sha256: str,
    prompt_id: str,
    system_prompt: str,
    user_prompt: str,
    seed: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    grammar: Optional[str] = None,
) -> str:
    """
    Calcola una chiave SHA-256 univoca a partire da:
    modello, prompt (id + system), input utente, seme e parametri di decodifica (inclusa GBNF).
    """
    canonical_payload = {
        "model_sha256": model_sha256,
        "prompt_id": prompt_id,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "seed": int(seed),
        "params": {
            "temperature": round(float(temperature), 6),
            "top_p": round(float(top_p), 6),
            "max_new_tokens": int(max_new_tokens),
            "grammar_sha256": sha256_text(grammar) if grammar is not None else None,
        },
    }
    serialized = json.dumps(canonical_payload, sort_keys=True, ensure_ascii=False)
    return sha256_text(serialized)


class AppendOnlyJSONLCache:
    """
    Cache persistente append-only in formato JSONL.
    - Non sovrascrive né cancella mai righe esistenti.
    - Forza il salvataggio immediato su disco (flush + fsync) dopo ogni generazione.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._index: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        with open(self.path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    key = rec.get("cache_key")
                    if key:
                        self._index[key] = rec
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Riga JSON corrotta in {self.path} alla riga {line_no}: {exc}"
                    ) from exc

    def __len__(self) -> int:
        return len(self._index)

    def get(self, cache_key: str) -> Optional[Dict[str, Any]]:
        return self._index.get(cache_key)

    def append(self, record: Dict[str, Any]) -> None:
        key = record["cache_key"]
        line = json.dumps(record, ensure_ascii=False)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
        self._index[key] = record


class LlamaServerManager:
    """
    Avvia e ferma automaticamente `llama-server.exe` in locale su 127.0.0.1.
    Può essere usato con `with LlamaServerManager(...) as server:`.
    """

    def __init__(
        self,
        manifest: Dict[str, Any],
        log_path: Path = DEFAULT_SERVER_LOG,
        startup_timeout_sec: int = 60,
    ):
        self.manifest = manifest
        self.host = manifest["runtime_defaults"]["host"]
        self.port = int(manifest["runtime_defaults"]["port"])
        self.threads = int(manifest["runtime_defaults"]["threads"])
        self.ctx_size = int(manifest["runtime_defaults"]["ctx_size"])
        self.server_exe = ROOT / manifest["llama_cpp"]["server_executable_relpath"]
        self.model_path = ROOT / manifest["model"]["relpath"]
        self.base_url = f"http://{self.host}:{self.port}"
        self.log_path = Path(log_path)
        self.startup_timeout_sec = startup_timeout_sec

        self._proc: Optional[subprocess.Popen] = None
        self._log_file = None
        self._started_by_us = False

    def is_healthy(self, timeout: float = 1.5) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/health", timeout=timeout) as resp:
                return resp.status == 200
        except Exception:
            return False

    def start(self) -> None:
        if self.is_healthy():
            self._started_by_us = False
            return

        if not self.server_exe.exists():
            raise FileNotFoundError(f"Eseguibile non trovato: {self.server_exe}")
        if not self.model_path.exists():
            raise FileNotFoundError(f"Modello GGUF non trovato: {self.model_path}")

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = open(self.log_path, "w", encoding="utf-8")

        cmd = [
            str(self.server_exe),
            "-m", str(self.model_path),
            "--host", self.host,
            "--port", str(self.port),
            "-t", str(self.threads),
            "-c", str(self.ctx_size),
            "-np", "1",
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            cwd=str(self.server_exe.parent),
        )
        self._started_by_us = True

        t0 = time.perf_counter()
        while time.perf_counter() - t0 < self.startup_timeout_sec:
            if self._proc.poll() is not None:
                self.stop()
                raise RuntimeError(
                    f"llama-server.exe si è chiuso inaspettatamente (exit={self._proc.returncode}). "
                    f"Controlla il log in: {self.log_path}"
                )
            if self.is_healthy():
                return
            time.sleep(0.5)

        self.stop()
        raise TimeoutError(
            f"llama-server.exe non ha risposto entro {self.startup_timeout_sec}s. "
            f"Controlla il log in: {self.log_path}"
        )

    def stop(self) -> None:
        if self._started_by_us and self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            self._proc = None
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
        self._started_by_us = False

    def __enter__(self) -> "LlamaServerManager":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()


class LocalLLMClient:
    """
    Client locale per `Qwen2.5-1.5B-Instruct` via `llama-server.exe`.
    Legge i default congelati dal manifest (`T=0.5`, `top_p=0.95`, `max_new_tokens=160`,
    `seeds=[101, 202, 303]`) e consulta sempre prima la cache append-only JSONL.
    """

    def __init__(
        self,
        manifest_path: Path = DEFAULT_MANIFEST_PATH,
        cache_path: Path = DEFAULT_CACHE_PATH,
        request_timeout_sec: int = 180,
    ):
        with open(manifest_path, "r", encoding="utf-8") as f:
            self.manifest = json.load(f)

        defaults = self.manifest["runtime_defaults"]
        self.base_url = f"http://{defaults['host']}:{defaults['port']}"
        self.temperature: float = float(defaults["temperature"])
        self.top_p: float = float(defaults["top_p"])
        self.max_new_tokens: int = int(defaults["max_new_tokens"])
        self.default_seeds: List[int] = [int(s) for s in defaults["seeds"]]
        self.model_sha256: str = self.manifest["model"]["sha256"]
        self.model_name: str = self.manifest["model"]["filename"]
        self.server_sha256: str = self.manifest["llama_cpp"]["sha256"]
        self.threads: int = int(defaults["threads"])
        self.request_timeout_sec = request_timeout_sec

        self.cache = AppendOnlyJSONLCache(cache_path)

    def server(self) -> LlamaServerManager:
        """Restituisce un context manager che avvia e ferma automaticamente llama-server.exe."""
        return LlamaServerManager(self.manifest)

    def _post_chat_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        seed: int,
        temperature: float,
        top_p: float,
        max_new_tokens: int,
        grammar: Optional[str],
    ) -> Tuple[Dict[str, Any], float]:
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_new_tokens,
            "seed": int(seed),
            "cache_prompt": True,
        }
        if grammar is not None:
            payload["grammar"] = grammar

        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.request_timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            err_body = err.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Errore HTTP {err.code} da llama-server: {err_body}") from err
        except urllib.error.URLError as err:
            raise RuntimeError(
                f"Impossibile connettersi a {self.base_url}. "
                "Assicurati di usare `with client.server():` oppure di aver avviato llama-server.exe."
            ) from err

        wall_ms = (time.perf_counter() - t0) * 1000.0
        return body, wall_ms

    def generate(
        self,
        *,
        prompt_id: str,
        system_prompt: str,
        user_prompt: str,
        seed: int,
        case_id: Optional[str] = None,
        grammar: Optional[str] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_new_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Genera una risposta (o la legge in 0 ms dalla cache JSONL se già calcolata)."""
        temp = self.temperature if temperature is None else float(temperature)
        tp = self.top_p if top_p is None else float(top_p)
        mnt = self.max_new_tokens if max_new_tokens is None else int(max_new_tokens)

        cache_key = build_cache_key(
            model_sha256=self.model_sha256,
            prompt_id=prompt_id,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            seed=seed,
            temperature=temp,
            top_p=tp,
            max_new_tokens=mnt,
            grammar=grammar,
        )

        cached = self.cache.get(cache_key)
        if cached is not None:
            return {**cached, "from_cache": True}

        raw_resp, wall_ms = self._post_chat_completion(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            seed=seed,
            temperature=temp,
            top_p=tp,
            max_new_tokens=mnt,
            grammar=grammar,
        )

        choice = raw_resp["choices"][0]
        content = choice["message"]["content"]
        finish_reason = choice.get("finish_reason")
        usage = raw_resp.get("usage", {})
        timings = raw_resp.get("timings", {})

        record = {
            "cache_key": cache_key,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "case_id": case_id,
            "prompt_id": prompt_id,
            "model_filename": self.model_name,
            "model_sha256": self.model_sha256,
            "llama_server_sha256": self.server_sha256,
            "threads": self.threads,
            "seed": int(seed),
            "params": {
                "temperature": temp,
                "top_p": tp,
                "max_new_tokens": mnt,
                "grammar_sha256": sha256_text(grammar) if grammar is not None else None,
            },
            "response_text": content,
            "finish_reason": finish_reason,
            "usage": {
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
            },
            "timings": {
                "wall_ms": round(wall_ms, 2),
                "prompt_ms": round(float(timings["prompt_ms"]), 2) if "prompt_ms" in timings else None,
                "predicted_ms": round(float(timings["predicted_ms"]), 2) if "predicted_ms" in timings else None,
                "predicted_per_second": (
                    round(float(timings["predicted_per_second"]), 2)
                    if "predicted_per_second" in timings
                    else None
                ),
            },
        }

        self.cache.append(record)
        return {**record, "from_cache": False}

    def generate_ensemble(
        self,
        *,
        prompt_id: str,
        system_prompt: str,
        user_prompt: str,
        case_id: Optional[str] = None,
        seeds: Optional[List[int]] = None,
        grammar: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Esegue M generazioni (default M=3 semi fissi: [101, 202, 303]) sullo stesso caso."""
        seed_list = self.default_seeds if seeds is None else list(seeds)
        return [
            self.generate(
                prompt_id=prompt_id,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                seed=s,
                case_id=case_id,
                grammar=grammar,
            )
            for s in seed_list
        ]


# ------------------------------------------------------------------------------
# SMOKE TEST DEL CLIENT LOCALE (usa un file cache separato per non sporcare la cache vera)
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    smoke_cache_path = ROOT / "cache" / "llm_smoke_test.jsonl"
    if smoke_cache_path.exists():
        smoke_cache_path.unlink()

    client = LocalLLMClient(cache_path=smoke_cache_path)
    test_sys = "You are a concise plant pathology assistant. Reply in one short JSON object."
    test_usr = (
        "Leaf shows dark water-soaked lesions in cool humid weather (18C, 93% RH). "
        'Return {"status": "ok", "note": "<max 8 words>"}.'
    )

    print("1) Avvio automatico di llama-server.exe in locale...")
    with client.server():
        ram = get_system_ram_status()
        print(
            f"   Server pronto! RAM sistema in uso: {ram['used_gb']} / {ram['total_gb']} GB ({ram['used_pct']}%)"
        )

        print("\n2) Prima esecuzione con M=3 semi fissi [101, 202, 303] (calcolo reale su CPU):")
        first_run = client.generate_ensemble(
            prompt_id="smoke_test_v1",
            system_prompt=test_sys,
            user_prompt=test_usr,
            case_id="SMOKE_001",
        )
        for r in first_run:
            tps = r["timings"]["predicted_per_second"]
            ms = r["timings"]["wall_ms"]
            print(
                f"   seed={r['seed']} | from_cache={str(r['from_cache']):5s} | "
                f"tempo={ms:7.1f} ms | speed={tps} tok/s | risposta={r['response_text']!r}"
            )

        print("\n3) Seconda esecuzione identica (deve leggere TUTTO dalla cache JSONL in ~0 ms):")
        t0 = time.perf_counter()
        second_run = client.generate_ensemble(
            prompt_id="smoke_test_v1",
            system_prompt=test_sys,
            user_prompt=test_usr,
            case_id="SMOKE_001",
        )
        cache_elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert all(r["from_cache"] is True for r in second_run), "ERRORE: cache miss inatteso!"
        assert [r["response_text"] for r in first_run] == [r["response_text"] for r in second_run]
        print(f"   ✅ 3/3 risposte lette dalla cache in {cache_elapsed_ms:.2f} ms (0 chiamate al server)!")

    print(f"\n4) Server arrestato in modo pulito. Cache di test verificata in: {smoke_cache_path}")
    print("✅ Punto 5.1 completato e collaudato!")