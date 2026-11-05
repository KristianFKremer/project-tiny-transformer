"""
Package trained checkpoints for upload to GitHub Releases or the Hugging Face Hub.

Only the final checkpoints of each run are packaged (model_best_icl.pt, model_best.pt,
model_latest.pt), not every model-step-*.pt. A manifest JSON (sha256, task, config, seed
per file, plus the git commit) is written next to the zip and inside it.

    python scripts/package_checkpoints.py                         # -> dist/<tag>.zip + dist/<tag>_manifest.json
    python scripts/package_checkpoints.py --seeds 0 1 2 3 4 --tag scaling-v1
    python scripts/package_checkpoints.py --upload gh --tag scaling-v1
    python scripts/package_checkpoints.py --upload hf --hf_repo <user>/tiny-transformer-icl
"""
import os
import sys
# Add project root to sys.path for robust imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import hashlib
import json
import subprocess
import zipfile
from datetime import datetime, timezone

from src.runs import CHECKPOINT_ROOT, PREFERRED_CHECKPOINTS, parse_seed_tag, get_git_info


def sha256_file(path, chunk_size=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_checkpoints(checkpoint_root=CHECKPOINT_ROOT, tasks=None, configs=None, seeds=None, names=PREFERRED_CHECKPOINTS):
    """
    Finds final checkpoints in both layouts:
        {root}/{task}/{config}/seed{N}/{name}   (seeded)
        {root}/{task}/{config}/{name}           (legacy, seed unknown -> None)
    Returns a list of manifest entries (without hashes).
    """
    entries = []
    if not os.path.isdir(checkpoint_root):
        return entries
    for dirpath, _, filenames in os.walk(checkpoint_root):
        rel_parts = os.path.relpath(dirpath, checkpoint_root).split(os.sep)
        if len(rel_parts) == 3 and parse_seed_tag(rel_parts[2]) is not None:
            task, configkey, seed = rel_parts[0], rel_parts[1], parse_seed_tag(rel_parts[2])
        elif len(rel_parts) == 2:
            task, configkey, seed = rel_parts[0], rel_parts[1], None
        else:
            continue
        if tasks and task not in tasks: continue
        if configs and configkey not in configs: continue
        if seeds is not None and seed not in seeds: continue
        for name in sorted(filenames):
            if name not in names: continue
            path = os.path.join(dirpath, name)
            entries.append({
                "path": os.path.relpath(os.path.abspath(path), os.path.dirname(os.path.abspath(checkpoint_root))),
                "task": task,
                "config": configkey,
                "seed": seed,
                "legacy_layout": seed is None,
                "file": name,
                "_abs": os.path.abspath(path),
            })
    entries.sort(key=lambda e: (e["task"], e["config"], -1 if e["seed"] is None else e["seed"], e["file"]))
    return entries


def package(entries, out_dir, tag):
    """Writes {out_dir}/{tag}.zip and {out_dir}/{tag}_manifest.json. Returns (zip_path, manifest_path, manifest)."""
    os.makedirs(out_dir, exist_ok=True)
    files = []
    for e in entries:
        files.append({k: v for k, v in e.items() if not k.startswith("_")} | {
            "sha256": sha256_file(e["_abs"]),
            "size_bytes": os.path.getsize(e["_abs"]),
        })
    manifest = {
        "tag": tag,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **get_git_info(),
        "n_files": len(files),
        "files": files,
    }
    zip_path = os.path.join(out_dir, f"{tag}.zip")
    manifest_path = os.path.join(out_dir, f"{tag}_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for e, meta in zip(entries, files):
            zf.write(e["_abs"], arcname=meta["path"])
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))
    return zip_path, manifest_path, manifest


def upload_commands(zip_path, manifest_path, tag, hf_repo=None):
    cmds = {
        "gh": [
            f'gh release create {tag} --title "{tag}" --notes "Checkpoints (see {os.path.basename(manifest_path)})"   # once, if the release does not exist yet',
            f"gh release upload {tag} {zip_path} {manifest_path} --clobber",
        ],
        "hf": [
            f"huggingface-cli upload {hf_repo or '<user>/<repo>'} {zip_path} {tag}/{os.path.basename(zip_path)}",
            f"huggingface-cli upload {hf_repo or '<user>/<repo>'} {manifest_path} {tag}/{os.path.basename(manifest_path)}",
        ],
    }
    return cmds


def upload_hf(zip_path, manifest_path, tag, hf_repo):
    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("huggingface_hub is not installed (pip install huggingface_hub). Run instead:")
        for c in upload_commands(zip_path, manifest_path, tag, hf_repo)["hf"]: print(f"  {c}")
        return False
    api = HfApi()
    api.create_repo(hf_repo, repo_type="model", exist_ok=True)
    for p in (zip_path, manifest_path):
        api.upload_file(path_or_fileobj=p, path_in_repo=f"{tag}/{os.path.basename(p)}", repo_id=hf_repo, repo_type="model")
    print(f"Uploaded to https://huggingface.co/{hf_repo}/tree/main/{tag}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Zip final checkpoints with a sha256 manifest for GitHub Releases / Hugging Face.")
    parser.add_argument("--checkpoint_dir", type=str, default=CHECKPOINT_ROOT, help="Checkpoint root to package.")
    parser.add_argument("--out_dir", type=str, default="dist", help="Where to write the zip and manifest.")
    parser.add_argument("--tag", type=str, default=None, help="Release tag / archive name (default: checkpoints-<date>-<commit>).")
    parser.add_argument("--tasks", type=str, nargs="+", default=None, help="Only package these tasks.")
    parser.add_argument("--configs", type=str, nargs="+", default=None, help="Only package these configs.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Only package these seeds (legacy unseeded runs are then excluded).")
    parser.add_argument("--upload", type=str, choices=['none', 'gh', 'hf'], default='none', help="Upload after packaging (default: only print the commands).")
    parser.add_argument("--hf_repo", type=str, default=None, help="Hugging Face repo id for --upload hf, e.g. user/tiny-transformer-icl.")
    args = parser.parse_args()

    if args.tag is None:
        commit = (get_git_info()["git_commit"] or "nogit")[:7]
        args.tag = f"checkpoints-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{commit}"

    entries = collect_checkpoints(args.checkpoint_dir, tasks=args.tasks, configs=args.configs, seeds=args.seeds)
    if not entries:
        print(f"No final checkpoints ({', '.join(PREFERRED_CHECKPOINTS)}) found under {args.checkpoint_dir}.")
        sys.exit(1)

    zip_path, manifest_path, manifest = package(entries, args.out_dir, args.tag)
    runs = {(f["task"], f["config"], f["seed"]) for f in manifest["files"]}
    size_mb = os.path.getsize(zip_path) / 1e6
    print(f"Packaged {manifest['n_files']} files from {len(runs)} runs -> {zip_path} ({size_mb:.1f} MB)")
    print(f"Manifest: {manifest_path}")
    if size_mb > 2000:
        print("  Warning: GitHub release assets are limited to 2 GB each; split with --tasks/--seeds.")

    cmds = upload_commands(zip_path, manifest_path, args.tag, args.hf_repo)
    if args.upload == 'gh':
        # Create the release first; this fails harmlessly if it already exists
        subprocess.run(["gh", "release", "create", args.tag, "--title", args.tag,
                        "--notes", f"Checkpoints (see {os.path.basename(manifest_path)})"])
        sys.exit(subprocess.run(["gh", "release", "upload", args.tag, zip_path, manifest_path, "--clobber"]).returncode)
    elif args.upload == 'hf':
        if not args.hf_repo:
            parser.error("--upload hf requires --hf_repo")
        sys.exit(0 if upload_hf(zip_path, manifest_path, args.tag, args.hf_repo) else 1)
    else:
        print("\nUpload with GitHub Releases:")
        for c in cmds["gh"]: print(f"  {c}")
        print("\nOr with the Hugging Face Hub (pip install huggingface_hub; huggingface-cli login):")
        for c in cmds["hf"]: print(f"  {c}")


if __name__ == "__main__":
    main()
