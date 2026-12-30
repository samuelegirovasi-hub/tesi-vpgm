import hashlib
import json
import tarfile
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional


ROOT = Path(__file__).resolve().parents[1]
OUT_IMG_DIR = ROOT / "data_raw" / "PlantVillage_official"
OUT_META_DIR = ROOT / "data_raw" / "PlantVillage_official_meta"
TMP_ARCHIVE_DIR = ROOT / "data_raw" / "_tmp_pv_download"
PROVENANCE_PATH = ROOT / "data_manifests" / "plantvillage_provenance.json"

TARGET_CLASSES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Septoria_leaf_spot",
]
TARGET_CLASS_SET = set(TARGET_CLASSES)
META_FILENAMES = {"leaf-map.json", "color_train.txt", "color_test.txt", "plant_village.py"}
IMG_EXTS = {".jpg", ".jpeg", ".png"}
USER_AGENT = "tesi-vpgm-downloader/1.0"


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def http_get_json(url: str, timeout: int = 30) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_file(url: str, dest: Path, show_progress: bool = False, timeout: int = 120) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as out:
        total = resp.headers.get("Content-Length")
        total_mb = int(total) / (1024 ** 2) if total and total.isdigit() else None
        downloaded = 0
        last_report = 0
        while chunk := resp.read(1024 * 1024):
            out.write(chunk)
            downloaded += len(chunk)
            if show_progress and (downloaded - last_report >= 25 * 1024 * 1024):
                last_report = downloaded
                mb = downloaded / (1024 ** 2)
                if total_mb:
                    print(f"   ... scaricati {mb:6.1f} / {total_mb:.1f} MB ({mb / total_mb * 100:4.1f}%)")
                else:
                    print(f"   ... scaricati {mb:6.1f} MB")
    if show_progress:
        print(f"   Completato: {dest.name} ({dest.stat().st_size / (1024 ** 2):.1f} MB)")


def match_target_class(parts: tuple[str, ...]) -> Optional[str]:
    lower_parts = {p.lower() for p in parts}
    # Esclude esplicitamente le varianti grayscale e segmented
    if "grayscale" in lower_parts or "segmented" in lower_parts:
        return None
    for part in parts:
        if part in TARGET_CLASS_SET:
            return part
    return None


def extract_from_zip(archive_path: Path, out_img_dir: Path, out_meta_dir: Path) -> Dict[str, int]:
    counts = {c: 0 for c in TARGET_CLASSES}
    with zipfile.ZipFile(archive_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            p = Path(info.filename)
            # 1) Estrae eventuali file di metadati se non già presenti
            if p.name in META_FILENAMES:
                dest_meta = out_meta_dir / p.name
                if not dest_meta.exists():
                    dest_meta.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info) as src, open(dest_meta, "wb") as dst:
                        dst.write(src.read())
                continue

            # 2) Estrae solo le immagini RGB delle 4 classi pomodoro
            if p.suffix.lower() not in IMG_EXTS:
                continue
            cls_name = match_target_class(p.parts)
            if cls_name is None:
                continue

            dest_img = out_img_dir / cls_name / p.name
            dest_img.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(dest_img, "wb") as dst:
                dst.write(src.read())
            counts[cls_name] += 1
    return counts


def extract_from_tar(archive_path: Path, out_img_dir: Path, out_meta_dir: Path) -> Dict[str, int]:
    counts = {c: 0 for c in TARGET_CLASSES}
    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            p = Path(member.name)
            if p.name in META_FILENAMES:
                dest_meta = out_meta_dir / p.name
                if not dest_meta.exists():
                    dest_meta.parent.mkdir(parents=True, exist_ok=True)
                    src = tf.extractfile(member)
                    if src is not None:
                        with open(dest_meta, "wb") as dst:
                            dst.write(src.read())
                continue

            if p.suffix.lower() not in IMG_EXTS:
                continue
            cls_name = match_target_class(p.parts)
            if cls_name is None:
                continue

            dest_img = out_img_dir / cls_name / p.name
            dest_img.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is not None:
                with open(dest_img, "wb") as dst:
                    dst.write(src.read())
                counts[cls_name] += 1
    return counts


def main() -> None:
    OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_META_DIR.mkdir(parents=True, exist_ok=True)
    TMP_ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    PROVENANCE_PATH.parent.mkdir(parents=True, exist_ok=True)

    provenance: Dict[str, object] = {
        "accessed_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_classes": TARGET_CLASSES,
        "sources": {},
        "metadata_files": {},
        "extracted_counts": {},
    }

    # ------------------------------------------------------------------
    # 1. INTERROGA HUGGING FACE (mohanty/PlantVillage) PER METADATI E ARCHIVIO
    # ------------------------------------------------------------------
    hf_archive_relpath: Optional[str] = None
    hf_sha: Optional[str] = None

    print("1) Controllo metadati ufficiali su Hugging Face (mohanty/PlantVillage)...")
    try:
        hf_info = http_get_json("https://huggingface.co/api/datasets/mohanty/PlantVillage")
        hf_sha = hf_info.get("sha")
        siblings: List[str] = [s["rfilename"] for s in hf_info.get("siblings", [])]

        license_tags = [t for t in hf_info.get("tags", []) if t.startswith("license:")]
        hf_license = (
            hf_info.get("cardData", {}).get("license")
            or (license_tags[0].split(":", 1)[1] if license_tags else "unknown")
        )
        provenance["sources"]["huggingface"] = {
            "url": "https://huggingface.co/datasets/mohanty/PlantVillage",
            "commit_sha": hf_sha,
            "license": hf_license,
        }

        # Scarica subito leaf-map.json, splits/color_train.txt, splits/color_test.txt, plant_village.py
        for rfile in siblings:
            fname = Path(rfile).name
            if fname in META_FILENAMES:
                url = f"https://huggingface.co/datasets/mohanty/PlantVillage/resolve/{hf_sha}/{rfile}"
                dest = OUT_META_DIR / fname
                print(f"   Scarico {rfile} -> {dest.relative_to(ROOT)}")
                download_file(url, dest)

        # Cerca se esiste un archivio compresso con le immagini a colori su HF
        archive_candidates = [
            r for r in siblings
            if r.lower().endswith((".zip", ".tar.gz", ".tgz", ".tar"))
            and "grayscale" not in r.lower()
            and "segmented" not in r.lower()
        ]
        # Preferisce un archivio che abbia 'color' o 'data' nel nome
        archive_candidates.sort(key=lambda x: (0 if "color" in x.lower() else (1 if "data" in x.lower() else 2), len(x)))
        if archive_candidates:
            hf_archive_relpath = archive_candidates[0]
            print(f"   Archivio immagini individuato su HF: {hf_archive_relpath}")
        else:
            print("   Nessun archivio zip/tar unico su HF: userò il repository GitHub ufficiale per le immagini.")
    except Exception as exc:
        print(f"   Avviso: impossibile leggere HF API ({exc}). Passo direttamente a GitHub ufficiale.")

    # ------------------------------------------------------------------
    # 2. SCARICA L'ARCHIVIO IMMAGINI (HF SE PRESENTE, ALTRIMENTI GITHUB UFFICIALE)
    # ------------------------------------------------------------------
    archive_path: Optional[Path] = None
    counts: Dict[str, int] = {c: 0 for c in TARGET_CLASSES}

    try:
        if hf_archive_relpath and hf_sha:
            archive_url = f"https://huggingface.co/datasets/mohanty/PlantVillage/resolve/{hf_sha}/{hf_archive_relpath}"
            archive_path = TMP_ARCHIVE_DIR / Path(hf_archive_relpath).name
            print(f"\n2) Scaricamento archivio da Hugging Face ({hf_archive_relpath})...")
            download_file(archive_url, archive_path, show_progress=True)
        else:
            print("\n2) Interrogazione repository ufficiale GitHub (spMohanty/PlantVillage-Dataset)...")
            gh_repo = http_get_json("https://api.github.com/repos/spMohanty/PlantVillage-Dataset")
            default_branch = gh_repo.get("default_branch", "master")
            gh_commit = http_get_json(
                f"https://api.github.com/repos/spMohanty/PlantVillage-Dataset/commits/{default_branch}"
            )
            gh_sha = gh_commit["sha"]
            gh_license = (gh_repo.get("license") or {}).get("spdx_id", "see repository")

            provenance["sources"]["github"] = {
                "url": "https://github.com/spMohanty/PlantVillage-Dataset",
                "branch": default_branch,
                "commit_sha": gh_sha,
                "license": gh_license,
            }

            archive_url = f"https://github.com/spMohanty/PlantVillage-Dataset/archive/{gh_sha}.zip"
            archive_path = TMP_ARCHIVE_DIR / f"PlantVillage-Dataset-{gh_sha[:10]}.zip"
            print(f"   Commit ufficiale rilevato: {gh_sha}")
            print("   Avvio download dello zip ufficiale (può richiedere 1-3 minuti)...")
            download_file(archive_url, archive_path, show_progress=True)

        print("\n3) Estrazione selettiva delle sole 4 classi pomodoro a colori...")
        if archive_path.suffix.lower() == ".zip":
            counts = extract_from_zip(archive_path, OUT_IMG_DIR, OUT_META_DIR)
        else:
            counts = extract_from_tar(archive_path, OUT_IMG_DIR, OUT_META_DIR)

    finally:
        # Pulisce sempre lo zip temporaneo per non sprecare GB su disco
        if archive_path is not None and archive_path.exists():
            archive_path.unlink()
        if TMP_ARCHIVE_DIR.exists():
            try:
                TMP_ARCHIVE_DIR.rmdir()
            except OSError:
                pass

    # ------------------------------------------------------------------
    # 3. VERIFICA METADATI E SALVATAGGIO PROVENIENZA
    # ------------------------------------------------------------------
    for fname in sorted(META_FILENAMES):
        fpath = OUT_META_DIR / fname
        if fpath.exists():
            provenance["metadata_files"][fname] = {
                "relpath": fpath.relative_to(ROOT).as_posix(),
                "size_bytes": fpath.stat().st_size,
                "sha256": sha256_file(fpath),
            }

    provenance["extracted_counts"] = counts
    provenance["total_extracted_images"] = sum(counts.values())

    with open(PROVENANCE_PATH, "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2, ensure_ascii=False)

    print("\n✅ Download ed estrazione completati!")
    print(f"   Immagini salvate in : {OUT_IMG_DIR}")
    print(f"   Metadati salvati in : {OUT_META_DIR}")
    print(f"   Provenienza salvata : {PROVENANCE_PATH}")

    print("\n--- Immagini estratte per classe ---")
    for cls_name, n in counts.items():
        print(f"   {cls_name:30s}: {n:4d}")
    print(f"   {'TOTALE':30s}: {sum(counts.values()):4d}")

    print("\n--- Controllo file di metadati ufficiali ---")
    for fname in ["leaf-map.json", "color_train.txt", "color_test.txt", "plant_village.py"]:
        fpath = OUT_META_DIR / fname
        status = f"OK ({fpath.stat().st_size:,} byte)" if fpath.exists() else "MANCANTE"
        print(f"   {fname:20s}: {status}")


if __name__ == "__main__":
    main()