"""
Download benchmark datasets for Text-to-SQL evaluation.
Downloads Spider, BIRD, and WikiSQL into data/raw/.

Usage:
    python scripts/download_data.py --all
    python scripts/download_data.py --spider --wikisql
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

# Ensure we can install packages if needed
def ensure_package(package_name, import_name=None):
    """Install a package if not already available."""
    import_name = import_name or package_name
    try:
        __import__(import_name)
    except ImportError:
        print(f"Installing {package_name}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package_name, "-q"])


def download_spider(data_dir: Path):
    """Download Spider dataset using HuggingFace datasets + official DB files."""
    spider_dir = data_dir / "spider"
    spider_dir.mkdir(parents=True, exist_ok=True)

    ensure_package("datasets")
    ensure_package("gdown")

    from datasets import load_dataset
    import gdown

    print("\n[Spider] Downloading question/query data from HuggingFace...")
    try:
        ds = load_dataset("xlangai/spider", trust_remote_code=True)
    except Exception:
        # Fallback name
        ds = load_dataset("spider", trust_remote_code=True)

    # Save train and dev splits as JSON
    for split_name in ["train", "validation"]:
        if split_name in ds:
            out_name = "dev" if split_name == "validation" else split_name
            out_path = spider_dir / f"{out_name}.json"
            records = []
            for item in ds[split_name]:
                records.append({
                    "question": item.get("question", ""),
                    "query": item.get("query", ""),
                    "db_id": item.get("db_id", ""),
                    "difficulty": item.get("difficulty", "unknown") if "difficulty" in item else "unknown",
                })
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(records, f, indent=2, ensure_ascii=False)
            print(f"  Saved {len(records)} examples to {out_path.name}")

    # Download database files (official Spider zip from Google Drive)
    db_dir = spider_dir / "database"
    if not db_dir.exists():
        print("[Spider] Downloading database files...")
        zip_path = spider_dir / "spider_databases.zip"
        # Official Spider dataset Google Drive link
        gdown.download(
            "https://drive.google.com/uc?id=1TqleXec_OykOYFREKKtschzY29dUcVAQ",
            str(zip_path),
            quiet=False,
        )
        if zip_path.exists():
            print("[Spider] Extracting databases...")
            with zipfile.ZipFile(zip_path, "r") as z:
                z.extractall(spider_dir)
            # The zip extracts into spider/spider/database — move if needed
            nested = spider_dir / "spider" / "database"
            if nested.exists() and not db_dir.exists():
                shutil.move(str(nested), str(db_dir))
                # Clean up nested folder
                nested_parent = spider_dir / "spider"
                if nested_parent.exists():
                    shutil.rmtree(str(nested_parent), ignore_errors=True)
            zip_path.unlink(missing_ok=True)
            print(f"  Databases extracted to {db_dir}")
        else:
            print("  WARNING: Could not download Spider databases. Download manually from:")
            print("  https://yale-lily.github.io/spider")
    else:
        print(f"  Database directory already exists: {db_dir}")

    print("[Spider] Done!\n")


def download_bird(data_dir: Path):
    """Download BIRD benchmark."""
    bird_dir = data_dir / "bird"
    bird_dir.mkdir(parents=True, exist_ok=True)

    ensure_package("datasets")
    ensure_package("gdown")

    import gdown

    print("\n[BIRD] Downloading BIRD benchmark...")

    # BIRD dev set from Google Drive (official link)
    dev_zip = bird_dir / "bird_dev.zip"
    if not (bird_dir / "dev.json").exists():
        print("[BIRD] Downloading dev set...")
        try:
            gdown.download(
                "https://drive.google.com/uc?id=1CPNmDW03gTEAGOIST8VmUJ4xDYseHqX_",
                str(dev_zip),
                quiet=False,
            )
            if dev_zip.exists():
                with zipfile.ZipFile(dev_zip, "r") as z:
                    z.extractall(bird_dir)
                dev_zip.unlink(missing_ok=True)
                print("  Extracted BIRD dev set")

                # Rename/move files if needed (BIRD zip structure varies)
                for candidate in ["dev.json", "dev/dev.json"]:
                    src = bird_dir / candidate
                    if src.exists() and candidate != "dev.json":
                        shutil.move(str(src), str(bird_dir / "dev.json"))
                        break
            else:
                raise FileNotFoundError("Download failed")
        except Exception as e:
            print(f"  WARNING: Automated download failed ({e}).")
            print("  Please download BIRD manually from: https://bird-bench.github.io/")
            print(f"  Place dev.json and database/ into: {bird_dir}")
    else:
        print("  dev.json already exists, skipping.")

    # BIRD databases
    db_dir = bird_dir / "database"
    if not db_dir.exists():
        print("[BIRD] Downloading database files...")
        db_zip = bird_dir / "bird_dev_databases.zip"
        try:
            gdown.download(
                "https://drive.google.com/uc?id=1mHA00fr5_gOhG_xI-Y9xJoH6_X3D2yB7",
                str(db_zip),
                quiet=False,
            )
            if db_zip.exists():
                with zipfile.ZipFile(db_zip, "r") as z:
                    z.extractall(bird_dir)
                db_zip.unlink(missing_ok=True)
                print(f"  Databases extracted to {db_dir}")
            else:
                raise FileNotFoundError("Download failed")
        except Exception as e:
            print(f"  WARNING: Database download failed ({e}).")
            print(f"  Place database/ folder into: {bird_dir}")
    else:
        print(f"  Database directory already exists: {db_dir}")

    print("[BIRD] Done!\n")


def download_wikisql(data_dir: Path):
    """Download WikiSQL dataset from HuggingFace."""
    wikisql_dir = data_dir / "wikisql"
    wikisql_dir.mkdir(parents=True, exist_ok=True)

    ensure_package("datasets")

    from datasets import load_dataset

    print("\n[WikiSQL] Downloading from HuggingFace...")

    try:
        ds = load_dataset("wikisql", trust_remote_code=True)
    except Exception as e:
        print(f"  WARNING: Could not load WikiSQL: {e}")
        print("  Trying alternative source...")
        try:
            ds = load_dataset("Salesforce/wikisql", trust_remote_code=True)
        except Exception as e2:
            print(f"  ERROR: Failed to download WikiSQL: {e2}")
            return

    for split_name in ["train", "validation", "test"]:
        if split_name in ds:
            out_name = "dev" if split_name == "validation" else split_name
            out_path = wikisql_dir / f"{out_name}.jsonl"
            count = 0
            with open(out_path, "w", encoding="utf-8") as f:
                for item in ds[split_name]:
                    record = {
                        "question": item.get("question", ""),
                        "table_id": item.get("table", {}).get("id", "") if isinstance(item.get("table"), dict) else "",
                        "sql": item.get("sql", {}),
                        "human_readable": item.get("human_readable", ""),
                    }
                    # Try to extract the human-readable SQL
                    if not record["human_readable"]:
                        sql_obj = item.get("sql", {})
                        if isinstance(sql_obj, dict):
                            record["human_readable"] = sql_obj.get("human_readable", "")
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    count += 1
            print(f"  Saved {count} examples to {out_path.name}")

    print("[WikiSQL] Done!\n")


def main():
    parser = argparse.ArgumentParser(description="Download Text-to-SQL benchmark datasets")
    parser.add_argument("--all", action="store_true", help="Download all benchmarks")
    parser.add_argument("--spider", action="store_true", help="Download Spider")
    parser.add_argument("--bird", action="store_true", help="Download BIRD")
    parser.add_argument("--wikisql", action="store_true", help="Download WikiSQL")
    parser.add_argument("--data_dir", type=str, default="data/raw", help="Target data directory")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    if not (args.all or args.spider or args.bird or args.wikisql):
        print("No benchmark specified. Use --all or --spider / --bird / --wikisql")
        print("Example: python scripts/download_data.py --all")
        return

    print("=" * 60)
    print("  Text-to-SQL Benchmark Dataset Downloader")
    print("=" * 60)

    if args.all or args.spider:
        download_spider(data_dir)

    if args.all or args.bird:
        download_bird(data_dir)

    if args.all or args.wikisql:
        download_wikisql(data_dir)

    print("=" * 60)
    print("  Download complete!")
    print(f"  Data directory: {data_dir.resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
