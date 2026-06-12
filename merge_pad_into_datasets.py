import argparse
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import pandas as pd
import torch
from PIL import Image
from torchvision import transforms as T


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build PAD DataFrame from augmented images and append it to selected "
            "merged train/test datasets."
        )
    )
    parser.add_argument(
        "--compressed-dir",
        type=Path,
        default=Path("/home/user/projects/CW-pipeline/compressed"),
        help="Directory with *_merged_train.pt and *_merged_test.pt files.",
    )
    parser.add_argument(
        "--dx-df-dir",
        type=Path,
        default=Path("/home/user/projects/CW-pipeline/dumps/pics/dx_df/augment"),
        help="Directory with dx_df augmented images.",
    )
    parser.add_argument(
        "--dx-vasc-dir",
        type=Path,
        default=Path("/home/user/projects/CW-pipeline/dumps/pics/dx_vasc/augment"),
        help="Directory with dx_vasc augmented images.",
    )
    parser.add_argument(
        "--dataset-ids",
        nargs="+",
        default=None,
        help=(
            "Dataset ids to update (examples: 1000 3000 5299). "
            "For each id script expects <id>__merged_train.pt and <id>__merged_test.pt."
        ),
    )
    parser.add_argument(
        "--train-files",
        nargs="+",
        default=None,
        help="Explicit train file names (example: 1000__merged_train.pt).",
    )
    parser.add_argument(
        "--test-files",
        nargs="+",
        default=None,
        help="Explicit test file names (example: 1000__merged_test.pt).",
    )
    parser.add_argument(
        "--schema-from",
        type=Path,
        default=None,
        help=(
            "Optional path to .pt dataframe used as schema template. "
            "If omitted, schema is taken from the first selected train file."
        ),
    )
    parser.add_argument(
        "--pad-train-frac",
        type=float,
        default=0.7,
        help="Fraction of PAD samples to append into train datasets (rest goes to test).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random state for PAD split.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not save files, only print what would be changed.",
    )
    return parser.parse_args()


def discover_dataset_ids(compressed_dir: Path) -> List[str]:
    train_ids = {
        p.name.replace("__merged_train.pt", "")
        for p in compressed_dir.glob("*__merged_train.pt")
    }
    test_ids = {
        p.name.replace("__merged_test.pt", "")
        for p in compressed_dir.glob("*__merged_test.pt")
    }
    return sorted(train_ids.intersection(test_ids))


def resolve_pairs(args: argparse.Namespace) -> List[Tuple[Path, Path]]:
    if args.train_files is not None or args.test_files is not None:
        if args.train_files is None or args.test_files is None:
            raise ValueError("Both --train-files and --test-files must be provided together.")
        if len(args.train_files) != len(args.test_files):
            raise ValueError("--train-files and --test-files must have the same length.")

        pairs = []
        for train_name, test_name in zip(args.train_files, args.test_files):
            pairs.append((args.compressed_dir / train_name, args.compressed_dir / test_name))
        return pairs

    dataset_ids = args.dataset_ids if args.dataset_ids is not None else discover_dataset_ids(args.compressed_dir)
    if not dataset_ids:
        raise ValueError("No dataset ids found. Pass --dataset-ids or check --compressed-dir.")

    return [
        (
            args.compressed_dir / f"{dataset_id}__merged_train.pt",
            args.compressed_dir / f"{dataset_id}__merged_test.pt",
        )
        for dataset_id in dataset_ids
    ]


def build_pad_df(
    schema_df: pd.DataFrame,
    dx_df_dir: Path,
    dx_vasc_dir: Path,
) -> pd.DataFrame:
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
    ])

    schema_cols = schema_df.columns.tolist()
    schema_dtypes = schema_df.dtypes.to_dict()

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    class_dirs: Dict[str, Path] = {
        "dx_df": dx_df_dir,
        "dx_vasc": dx_vasc_dir,
    }

    missing_dirs = [f"{name}: {path}" for name, path in class_dirs.items() if not path.exists()]
    if missing_dirs:
        raise FileNotFoundError(
            "Input directories were not found:\n"
            + "\n".join(missing_dirs)
            + "\nPass valid --dx-df-dir and --dx-vasc-dir paths."
        )

    rows = []
    skipped = []
    found_images = {"dx_df": 0, "dx_vasc": 0}

    for cls_name, cls_dir in class_dirs.items():
        for img_path in sorted(cls_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in image_exts:
                continue

            found_images[cls_name] += 1

            try:
                img = Image.open(img_path).convert("RGB")
                img_tensor = transform(img)
            except Exception as exc:
                skipped.append((str(img_path), str(exc)))
                continue

            row = {}
            for col in schema_cols:
                dtype_str = str(schema_dtypes[col])
                if col == "y":
                    row[col] = img_tensor
                elif dtype_str.startswith("int"):
                    row[col] = 0
                elif dtype_str.startswith("float"):
                    row[col] = 0.0
                else:
                    row[col] = None

            if cls_name in row:
                row[cls_name] = 1.0

            if "sex_unknown" in row:
                row["sex_unknown"] = 1.0

            rows.append(row)

    pad_df = pd.DataFrame(rows, columns=schema_cols)

    for col in schema_cols:
        try:
            pad_df[col] = pad_df[col].astype(schema_dtypes[col], copy=False)
        except Exception:
            pass

    if pad_df.empty:
        raise ValueError(
            "PAD dataframe is empty. Nothing to merge.\n"
            f"Scanned dx_df dir: {dx_df_dir} -> {found_images['dx_df']} image files\n"
            f"Scanned dx_vasc dir: {dx_vasc_dir} -> {found_images['dx_vasc']} image files\n"
            "Check --dx-df-dir / --dx-vasc-dir and ensure they contain images "
            "with supported extensions: .jpg, .jpeg, .png, .bmp, .webp, .tif, .tiff"
        )

    print(f"PAD rows prepared: {len(pad_df)}")
    print(f"Skipped files: {len(skipped)}")
    return pad_df


def split_pad_df(pad_df: pd.DataFrame, train_frac: float, random_state: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if pad_df.empty:
        raise ValueError("PAD dataframe is empty. Nothing to merge.")
    if not 0.0 < train_frac < 1.0:
        raise ValueError("--pad-train-frac must be in range (0, 1).")

    pad_train = pad_df.sample(frac=train_frac, random_state=random_state).copy()
    pad_test = pad_df.drop(pad_train.index).copy()

    pad_train.reset_index(drop=True, inplace=True)
    pad_test.reset_index(drop=True, inplace=True)
    return pad_train, pad_test


def merge_into_pair(
    train_path: Path,
    test_path: Path,
    pad_train: pd.DataFrame,
    pad_test: pd.DataFrame,
    dry_run: bool,
) -> None:
    if not train_path.exists() or not test_path.exists():
        print(f"[WARN] Pair not found: {train_path} | {test_path}")
        return

    train_df = torch.load(train_path, weights_only=False)
    test_df = torch.load(test_path, weights_only=False)

    if not isinstance(train_df, pd.DataFrame) or not isinstance(test_df, pd.DataFrame):
        print(f"[WARN] Not a DataFrame: {train_path.name} or {test_path.name}")
        return

    pad_train_aligned = pad_train.reindex(columns=train_df.columns).copy()
    pad_test_aligned = pad_test.reindex(columns=test_df.columns).copy()

    for col in train_df.columns:
        try:
            pad_train_aligned[col] = pad_train_aligned[col].astype(train_df.dtypes[col], copy=False)
        except Exception:
            pass

    for col in test_df.columns:
        try:
            pad_test_aligned[col] = pad_test_aligned[col].astype(test_df.dtypes[col], copy=False)
        except Exception:
            pass

    merged_train_df = pd.concat([train_df, pad_train_aligned], ignore_index=True)
    merged_test_df = pd.concat([test_df, pad_test_aligned], ignore_index=True)

    print(
        f"[OK] {train_path.name}: {len(train_df)} + {len(pad_train_aligned)} -> {len(merged_train_df)}"
    )
    print(
        f"[OK] {test_path.name}: {len(test_df)} + {len(pad_test_aligned)} -> {len(merged_test_df)}"
    )

    if not dry_run:
        torch.save(merged_train_df, train_path)
        torch.save(merged_test_df, test_path)


def main() -> None:
    args = parse_args()

    pairs = resolve_pairs(args)
    print("Selected dataset pairs:")
    for train_path, test_path in pairs:
        print(f"  - {train_path.name} | {test_path.name}")

    schema_source = args.schema_from if args.schema_from is not None else pairs[0][0]
    if not schema_source.exists():
        raise FileNotFoundError(f"Schema source file not found: {schema_source}")

    schema_df = torch.load(schema_source, weights_only=False)
    if not isinstance(schema_df, pd.DataFrame):
        raise TypeError(f"Schema source is not a DataFrame: {schema_source}")

    pad_df = build_pad_df(
        schema_df=schema_df,
        dx_df_dir=args.dx_df_dir,
        dx_vasc_dir=args.dx_vasc_dir,
    )

    pad_train, pad_test = split_pad_df(
        pad_df=pad_df,
        train_frac=args.pad_train_frac,
        random_state=args.random_state,
    )
    print(
        f"PAD split: train={len(pad_train)} ({len(pad_train)/len(pad_df):.1%}), "
        f"test={len(pad_test)} ({len(pad_test)/len(pad_df):.1%})"
    )

    for train_path, test_path in pairs:
        merge_into_pair(
            train_path=train_path,
            test_path=test_path,
            pad_train=pad_train,
            pad_test=pad_test,
            dry_run=args.dry_run,
        )

    if args.dry_run:
        print("Dry run completed. Files were not modified.")
    else:
        print("Merge completed and files were updated.")


if __name__ == "__main__":
    main()
