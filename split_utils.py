import os
import random


def case_name_from_path(path):
    base = os.path.basename(path.strip())
    stem, _ = os.path.splitext(base)
    for suffix in ("_PAS_CPG", "_PAS", "_CPG"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return f"{stem}.zarr"


def load_fold_cases(fold_root):
    folds = {}
    for fold_idx in range(5):
        fold_file = os.path.join(fold_root, f"fold{fold_idx}", f"fold_{fold_idx}.txt")
        if not os.path.exists(fold_file):
            raise FileNotFoundError(f"can not find: {fold_file}")

        with open(fold_file, "r", encoding="utf-8") as file:
            cases = [
                case_name_from_path(line)
                for line in file
                if line.strip()
            ]

        if not cases:
            raise ValueError(f"fold is null: {fold_file}")
        folds[fold_idx] = sorted(cases)

    return folds


def build_fold_split(fold_root, test_fold, train_val_split, seed, zarr_dir=None):
    test_fold = int(test_fold)
    if test_fold not in range(5):
        raise ValueError("test_fold is 0, 1, 2, 3, 4 ")
    if not 0 < float(train_val_split) < 1:
        raise ValueError("train_val_split must in (0, 1) ")

    folds = load_fold_cases(fold_root)
    test_cases = folds[test_fold]
    pool_cases = []
    for fold_idx, cases in folds.items():
        if fold_idx != test_fold:
            pool_cases.extend(cases)

    rng = random.Random(int(seed))
    rng.shuffle(pool_cases)
    split_idx = int(len(pool_cases) * float(train_val_split))
    train_cases = sorted(pool_cases[:split_idx])
    val_cases = sorted(pool_cases[split_idx:])

    if zarr_dir is not None:
        missing = [
            case
            for case in train_cases + val_cases + test_cases
            if not os.path.isdir(os.path.join(zarr_dir, case))
        ]
        if missing:
            preview = ", ".join(missing[:5])
            raise FileNotFoundError(
                f" {preview}"
                + (" ..." if len(missing) > 5 else "")
            )

    return train_cases, val_cases, test_cases


def get_fold_run_root(fold_root, test_fold):
    return os.path.join(fold_root, f"fold{int(test_fold)}", "proposedckpt", "runs")
