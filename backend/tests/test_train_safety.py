"""Static safety checks for training entry points (no training is run)."""

from __future__ import annotations

from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
SCRIPTS = PROJECT / "scripts"


def read(rel: str) -> str:
    return (SCRIPTS / rel).read_text(encoding="utf-8")


def main() -> None:
    yolo = read("train_yolo.py")
    clean = read("_impl/train_clean_ext.py")
    official = read("_impl/train_official82.py")
    classifier = read("_impl/train_qcvn257_cls.py")

    assert "--deploy" in yolo and "if args.deploy:" in yolo, "train_yolo.py missing --deploy gate"
    assert "shutil.copy2(best_pt, target_pt)" in yolo
    assert "--deploy" in clean and "if args.deploy and best.exists():" in clean, (
        "train_clean_ext.py must only deploy behind --deploy"
    )
    assert "--no-deploy" not in clean, "train_clean_ext.py still has implicit no-deploy switch"
    assert "exist_ok=False" in yolo or "resume_path" in yolo
    assert "exist_ok=False" in clean
    assert "exist_ok=False" in official
    assert "exist_ok=False" in classifier
    assert "copy2(" not in official and "copyfile(" not in official, (
        "train_official82.py must not copy a checkpoint into backend/models"
    )
    assert "copy2(" not in classifier and "copyfile(" not in classifier, (
        "train_qcvn257_cls.py must not copy a checkpoint into backend/models"
    )

    print("[TRAIN SAFETY TESTS]")
    print("  [OK] train_yolo.py deploys only behind --deploy")
    print("  [OK] train_clean_ext.py deploys only behind --deploy, unique run dirs")
    print("  [OK] official82/classifier scripts do not write backend/models/best.pt")
    print("[SUMMARY] training scripts preserve the active checkpoint unless explicitly deployed.")


if __name__ == "__main__":
    main()
