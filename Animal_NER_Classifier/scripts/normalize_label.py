from pathlib import Path
import argparse
import shutil

# Target classes used by code/inference
TARGETS = {
    "butterfly", "cat", "chicken", "cow", "dog",
    "elephant", "horse", "sheep", "spider", "squirrel",
}

# Italian -> English mapping
IT_TO_EN = {
    "cane": "dog",
    "cavallo": "horse",
    "elefante": "elephant",
    "farfalla": "butterfly",
    "gallina": "chicken",
    "gatto": "cat",
    "mucca": "cow",
    "pecora": "sheep",
    "ragno": "spider",
    "scoiattolo": "squirrel",
}

# Some aliases/typos (optional)
ALIASES = {
    "cats": "cat", "dogs": "dog", "horses": "horse", "cows": "cow",
    "sheeps": "sheep", "chickens": "chicken", "butterflies": "butterfly",
    "spiders": "spider", "squirrels": "squirrel",
    "thecat": "cat", "thedog": "dog",
}

def norm(s: str) -> str:
    return s.strip().lower().replace(" ", "").replace("-", "").replace("_", "").replace(".", "")

def map_to_target(folder_name: str) -> str | None:
    n = norm(folder_name)
    if n in IT_TO_EN:
        return IT_TO_EN[n]
    if n in ALIASES:
        return ALIASES[n]
    for t in TARGETS:
        if norm(t) == n:
            return t
    return None

def main():
    ap = argparse.ArgumentParser(description="Rename/normalize class folders to English labels.")
    ap.add_argument("--root", required=True, help="Path to folder that contains class subfolders")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Root not found: {root}")

    print(f"[i] Root: {root}")
    renamed = []
    merged = []
    skipped = []
    already = []

    for p in sorted(root.iterdir()):
        if not p.is_dir():
            continue

        src = p.name
        target = map_to_target(src)

        if target is None:
            skipped.append(src)
            print(f"[skip] Unknown folder: {src}")
            continue

        if src == target:
            already.append(src)
            continue

        dst = root / target

        # 1) Try simple rename if destination doesn't exist
        if not dst.exists():
            print(f"[mv] {src} -> {target} (rename dir)")
            p.rename(dst)
            renamed.append((src, target))
            continue

        # 2) Merge: move files then remove source dir
        print(f"[merge] {src} -> {target} (dest exists, moving files)")
        moved = 0
        for f in p.glob("*.*"):
            shutil.move(str(f), str(dst / f.name))
            moved += 1
        try:
            p.rmdir()
        except OSError:
            pass
        merged.append((src, target, moved))

    print("\n=== Summary ===")
    if renamed:
        print("Renamed dirs:")
        for a, b in renamed:
            print(f"  {a} -> {b}")
    if merged:
        print("Merged into existing dirs:")
        for a, b, n in merged:
            print(f"  {a} -> {b} (moved {n} files)")
    if already:
        print("Already normalized:")
        for s in already:
            print(f"  {s}")
    if skipped:
        print("Skipped (unknown):")
        for s in skipped:
            print(f"  {s}")

    if not any([renamed, merged, skipped]):
        print("Nothing to rename — dataset already normalized.")

if __name__ == "__main__":
    main()