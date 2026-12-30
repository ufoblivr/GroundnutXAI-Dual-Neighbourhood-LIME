"""Train the published split protocol on a CUDA device. Run from the command line."""
import argparse
if __name__ != "__main__":
    raise ImportError("This script is a command-line entry point")
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dataset",default="dataset")
parser.add_argument("--output",default="training_run")
parser.add_argument("--audit-only",action="store_true",help="Validate data and create folds on CPU, then stop")
args=parser.parse_args()
display=print
import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTHONHASHSEED"] = "42"

import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(args.output).resolve()
REPORT_DIR = PROJECT_ROOT / "reports" / "step_1"
INPUT_ROOT = Path(args.dataset).resolve()

REPORT_DIR.mkdir(parents=True, exist_ok=True)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SEED = 42
CLASS_NAMES = (
    "early_leaf_spot",
    "early_rust",
    "healthy_leaf",
    "late_leaf_spot",
    "nutrition_deficiency",
    "rust",
)
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
SKIP_TRAIN_DIRS = {"exp1", "exp2", "exp3", "exp4", "exp5"}

def find_groundnut_splits(root):
    """Locate the paired splits, including class folders nested under a wrapper."""
    matches = []
    for directory, names, _ in os.walk(root):
        names[:] = [n for n in names if n.casefold() not in SKIP_TRAIN_DIRS and not n.startswith(".")]
        children = {n.casefold(): Path(directory) / n for n in names}
        if "train" not in children or "test" not in children:
            continue
        pair = children["train"], children["test"]
        for split in pair:
            labels = set()
            for _, subdirs, _ in os.walk(split):
                subdirs[:] = [n for n in subdirs if n.casefold() not in SKIP_TRAIN_DIRS]
                labels.update(n.removesuffix("_1") for n in subdirs)
                subdirs[:] = [n for n in subdirs if n.removesuffix("_1") not in CLASS_NAMES]
                if labels.issuperset(CLASS_NAMES):
                    break
            if not labels.issuperset(CLASS_NAMES):
                break
        else:
            matches.append(pair)
        names[:] = [n for n in names if n.casefold() not in {"train", "test"}]
    return matches

splits=find_groundnut_splits(INPUT_ROOT)
if len(splits)!=1:
    raise ValueError("Expected one processed six-class train/test pair")
TRAIN_ROOT, TEST_ROOT = splits[0]
DATASET_ROOT = TRAIN_ROOT.parent
print("Training split:", TRAIN_ROOT)
print("Test split:", TEST_ROOT)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if not args.audit_only and not torch.cuda.is_available():
    raise RuntimeError("Enable a GPU accelerator, restart the session, and rerun Block 1.")

torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True)

if not args.audit_only: print("GPU:", torch.cuda.get_device_name(0))
print("Seed:", SEED)
print("Dataset:", DATASET_ROOT)
print("Output directory:", REPORT_DIR)
print("BLOCK 1 PASS")

# If multiple saved runs are attached, set this to the chosen groundnut_all_in_one folder.
FROZEN_STUDY = False
FRAMEWORK_STUDY = False
RUN_VISIBILITY = RUN_SPATIAL = False
if RUN_VISIBILITY and not (FROZEN_STUDY and FRAMEWORK_STUDY):
    raise ValueError('Visibility study requires the frozen ensemble.')
if RUN_SPATIAL and not (RUN_VISIBILITY and FROZEN_STUDY and FRAMEWORK_STUDY):
    raise ValueError("Use the saved classifiers and keep visibility definitions active for spatial inference.")
RESTORE_ROOT = None
NEW_FOLDS_PER_RUN = None  # Optional limit on newly trained folds per saved version.
if NEW_FOLDS_PER_RUN is not None and (type(NEW_FOLDS_PER_RUN) is not int or NEW_FOLDS_PER_RUN < 1):
    raise ValueError('NEW_FOLDS_PER_RUN must be None or a positive integer.')
EPOCHS = 15
LR, WEIGHT_DECAY = 3e-4, 1e-4
LIME_SAMPLES, FIDELITY_SAMPLES = 256, 64

from catboost import CatBoostClassifier
import hashlib
import struct
import tempfile

from PIL import Image

MANIFEST_COLUMNS = [
    "split", "class_name", "class_index", "path",
    "width", "height", "mode", "pixel_sha256",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_csv_atomic(frame, destination):
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, suffix=".tmp", delete=False
    ) as temporary:
        staging = Path(temporary.name)
    try:
        frame.to_csv(staging, index=False)
        os.replace(staging, destination)
    finally:
        staging.unlink(missing_ok=True)


def raise_walk_error(error):
    raise error


Image.init()
image_extensions = set(Image.registered_extensions())
metadata_extensions = {".txt", ".csv", ".json", ".md", ".yaml", ".yml"}
rows = []
issues = []
skipped = set()

for split, split_root in (("train", TRAIN_ROOT), ("test", TEST_ROOT)):
    for directory, dirnames, filenames in os.walk(
        split_root, topdown=True, followlinks=False, onerror=raise_walk_error
    ):
        current = Path(directory)

        if split == "train":
            skipped.update(name for name in dirnames if name.casefold() in SKIP_TRAIN_DIRS)
            dirnames[:] = [name for name in dirnames if name.casefold() not in SKIP_TRAIN_DIRS]

        dirnames[:] = sorted(
            name for name in dirnames
            if not name.startswith(".") and name != "__MACOSX"
        )

        for filename in sorted(filenames):
            path = current / filename
            suffix = path.suffix.lower()

            if filename.startswith(".") or filename.lower() == "thumbs.db":
                continue
            if suffix in metadata_extensions:
                continue
            if suffix not in image_extensions:
                issues.append((split, str(path), "Unrecognized file type"))
                continue

            labels = {
                part.removesuffix("_1")
                for part in current.relative_to(split_root).parts
                if part.removesuffix("_1") in CLASS_TO_INDEX
            }
            if len(labels) != 1:
                issues.append((split, str(path), "Missing or ambiguous class folder"))
                continue

            label = labels.pop()
            try:
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    image.load()
                    width, height = image.size
                    mode = image.mode
                    digest = hashlib.sha256(struct.pack(">II", width, height))
                    digest.update(image.convert("RGB").tobytes())
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
                issues.append((split, str(path), str(exc)))
                continue

            rows.append((
                split, label, CLASS_TO_INDEX[label], str(path),
                width, height, mode, digest.hexdigest(),
            ))

print("Skipped training directories:", ", ".join(sorted(skipped)) or "(none present)")
audit = pd.DataFrame(rows, columns=MANIFEST_COLUMNS).sort_values(
    ["split", "path"], ignore_index=True
)
problems = pd.DataFrame(issues, columns=["split", "path", "issue"])
write_csv_atomic(problems, REPORT_DIR / "audit_issues.csv")
require(problems.empty, f"Inspect {REPORT_DIR / 'audit_issues.csv'}")
require(audit["path"].is_unique, "The audit repeats a file path.")

train_audit = audit.loc[audit["split"].eq("train")]
test_audit = audit.loc[audit["split"].eq("test")].reset_index(drop=True)

require(len(train_audit) == 7909, f"Expected 7,909 train files, found {len(train_audit)}.")
require(len(test_audit) == 2451, f"Expected 2,451 test files, found {len(test_audit)}.")
require(
    all(SKIP_TRAIN_DIRS.isdisjoint(part.casefold() for part in Path(p).relative_to(TRAIN_ROOT).parts)
        for p in train_audit["path"]),
    "An excluded training path entered the audit.",
)
require(
    set(train_audit["pixel_sha256"]).isdisjoint(test_audit["pixel_sha256"]),
    "An exact image hash occurs in both train and test.",
)

write_csv_atomic(audit, REPORT_DIR / "image_manifest.csv")
print("Audited training files:", len(train_audit))
print("Audited test files:", len(test_audit))
print("File or label-mapping issues:", len(problems))
print("Cross-split exact duplicate groups: 0")
print("BLOCK 2 PASS")

UNRESOLVED_HASHES = {
    "1854c33b52abf66094767a04e64856182be7d3d82bc93318049f3959e75e08c6",
    "19bded083287ea6aecaf478f060ca7dfc2786689c13f6fc072fac7e5dde55ef5",
    "21df49f0dd3abadd473f49ed7f50bd6bc43e251c8e24ef4bcb8dac6901439495",
    "2b50a3116f1b585d4bc3f9a4721e86d3b1ef5ae3d1c7b860ffded8105b8437d1",
    "2cbe6c84f9c2b5f4823f577f0d12421aa3dcff961716cb5db18f837eea6844bf",
    "37adecce58e6deb6ed5fe537fe2280b97b9377c24cf9f42e501d3cfead13b816",
    "593d34f2ed2e55f35b253fd731473ebfe48f764ad602f48f5e8b75e76c498295",
    "f9bd808bc3378836ab4b4bd382817ea441ace686674f7413feef15b4d74f2d6e",
}

audit = pd.read_csv(REPORT_DIR / "image_manifest.csv", keep_default_na=False)
label_counts = audit.groupby("pixel_sha256")["class_name"].nunique()
found_conflicts = set(label_counts.index[label_counts.gt(1)])
require(found_conflicts == UNRESOLVED_HASHES, "Conflict hashes differ from the reviewed eight.")

exclude = audit["pixel_sha256"].isin(UNRESOLVED_HASHES)
excluded = audit.loc[exclude].copy()
require(len(excluded) == 16 and excluded["split"].eq("train").all(),
        "Expected exactly 16 eligible training entries across the eight hashes.")

for digest, group in excluded.groupby("pixel_sha256"):
    require(
        group["class_name"].value_counts().to_dict()
        == {"healthy_leaf": 1, "nutrition_deficiency": 1},
        f"Unexpected labels or file count for {digest}.",
    )

project = audit.loc[~exclude].reset_index(drop=True)
train = project.loc[project["split"].eq("train")]
test = project.loc[project["split"].eq("test")].reset_index(drop=True)

counts = pd.DataFrame({
    "training_files": train.groupby("class_name").size(),
    "distinct_training_images": train.groupby("class_name")["pixel_sha256"].nunique(),
    "test_files": test.groupby("class_name").size(),
}).reindex(CLASS_NAMES)

expected = pd.DataFrame(
    [
        (1322, 1322, 409),
        (1064, 1064, 409),
        (1454, 1453, 409),
        (1491, 1491, 405),
        (1247, 1247, 410),
        (1315, 1315, 409),
    ],
    index=pd.Index(CLASS_NAMES, name="class_name"),
    columns=counts.columns,
)
pd.testing.assert_frame_equal(counts, expected)
require(project.groupby("pixel_sha256")["class_name"].nunique().max() == 1,
        "A conflicting label remains.")

excluded["exclusion_reason"] = "Unresolved healthy_leaf / nutrition_deficiency conflict"
project_path = REPORT_DIR / "image_manifest_project.csv"
write_csv_atomic(excluded, REPORT_DIR / "excluded_conflicting_train_rows.csv")
write_csv_atomic(counts.reset_index(), REPORT_DIR / "class_counts.csv")
write_csv_atomic(project, project_path)

saved = pd.read_csv(project_path, keep_default_na=False)
pd.testing.assert_frame_equal(saved, project)
pd.testing.assert_frame_equal(
    saved.loc[saved["split"].eq("test")].reset_index(drop=True),
    audit.loc[audit["split"].eq("test")].reset_index(drop=True),
)

print(counts.to_string())
print("\nExcluded unresolved hashes:", len(found_conflicts))
print("Excluded eligible training files:", len(excluded))
print("Final training files:", len(train))
print("Distinct training images:", train["pixel_sha256"].nunique())
print("Test rows verified unchanged:", len(test))
print("Remaining conflicting-label groups: 0")
print("Project manifest:", project_path)
print("STEP 1 PASS")

import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedKFold

STEP1_DIR = PROJECT_ROOT / "reports" / "step_1"
STEP2_DIR = PROJECT_ROOT / "reports" / "step_2"
PROJECT_MANIFEST = STEP1_DIR / "image_manifest_project.csv"
FOLD_MANIFEST = STEP2_DIR / "train_folds.csv"

FOLD_SEED = 42
N_FOLDS = 5
FOLD_CLASSES = (
    "early_leaf_spot",
    "early_rust",
    "healthy_leaf",
    "late_leaf_spot",
    "nutrition_deficiency",
    "rust",
)


def check_fold(condition, message):
    if not condition:
        raise ValueError(message)


def build_fold_manifest(training_rows):
    # One stratification unit per distinct image. Sorting makes the assignments
    # reproducible even if the source CSV rows arrive in a different order.
    images = (
        training_rows[["pixel_sha256", "class_name"]]
        .drop_duplicates()
        .sort_values(["class_name", "pixel_sha256"], ignore_index=True)
    )

    check_fold(images["pixel_sha256"].is_unique, "A hash has multiple class labels.")
    check_fold(set(images["class_name"]) == set(FOLD_CLASSES), "Unexpected class labels.")
    check_fold(
        images["class_name"].value_counts().min() >= N_FOLDS,
        "A class has fewer distinct images than folds.",
    )

    splitter = StratifiedKFold(
        n_splits=N_FOLDS, shuffle=True, random_state=FOLD_SEED
    )
    fold_numbers = np.zeros(len(images), dtype=np.int64)

    for fold, (_, validation_indices) in enumerate(
        splitter.split(images["pixel_sha256"], images["class_name"]), start=1
    ):
        fold_numbers[validation_indices] = fold

    fold_by_hash = pd.Series(fold_numbers, index=images["pixel_sha256"])
    result = training_rows.copy()
    result["fold"] = result["pixel_sha256"].map(fold_by_hash)
    check_fold(result["fold"].isin(range(1, 6)).all(), "A row lacks a valid fold.")
    return result


if not PROJECT_MANIFEST.is_file():
    raise FileNotFoundError(
        f"Missing {PROJECT_MANIFEST}. Run Blocks 1–3 in this session first."
    )

source_digest = hashlib.sha256(PROJECT_MANIFEST.read_bytes()).hexdigest()
project_rows = pd.read_csv(PROJECT_MANIFEST, keep_default_na=False)

check_fold(set(project_rows["split"]) == {"train", "test"}, "Unexpected split labels.")
check_fold(project_rows["path"].is_unique, "A path occurs more than once.")

training_rows = project_rows.loc[project_rows["split"].eq("train")].reset_index(drop=True)
test_rows = project_rows.loc[project_rows["split"].eq("test")].reset_index(drop=True)

check_fold(len(training_rows) == 7893, "Expected 7,893 Step 1 training files.")
check_fold(training_rows["pixel_sha256"].nunique() == 7892, "Unexpected training hash count.")
check_fold(len(test_rows) == 2451, "Expected 2,451 Step 1 test files.")
check_fold(
    set(training_rows["pixel_sha256"]).isdisjoint(test_rows["pixel_sha256"]),
    "An exact image hash appears in both train and test.",
)

assigned = build_fold_manifest(training_rows)

STEP2_DIR.mkdir(parents=True, exist_ok=True)
with tempfile.NamedTemporaryFile(dir=STEP2_DIR, suffix=".csv", delete=False) as tmp:
    staging = Path(tmp.name)

try:
    assigned.to_csv(staging, index=False)
    pd.testing.assert_frame_equal(
        pd.read_csv(staging, keep_default_na=False),
        assigned,
    )
    os.replace(staging, FOLD_MANIFEST)
finally:
    staging.unlink(missing_ok=True)

print("Seed:", FOLD_SEED)
print("scikit-learn:", sklearn.__version__)
print("Training rows written:", len(assigned))
print("Distinct training images:", assigned["pixel_sha256"].nunique())
print("Fold manifest:", FOLD_MANIFEST)
print("BLOCK 4 PASS")

saved_folds = pd.read_csv(FOLD_MANIFEST, keep_default_na=False)
source_after = pd.read_csv(PROJECT_MANIFEST, keep_default_na=False)
audit_rows = pd.read_csv(STEP1_DIR / "image_manifest.csv", keep_default_na=False)

# Confirm that creating the folds did not change a single byte of the project CSV.
check_fold(
    hashlib.sha256(PROJECT_MANIFEST.read_bytes()).hexdigest() == source_digest,
    "The Step 1 project manifest changed during fold creation.",
)

expected_train = source_after.loc[source_after["split"].eq("train")].reset_index(drop=True)
expected_test = source_after.loc[source_after["split"].eq("test")].reset_index(drop=True)
audited_test = audit_rows.loc[audit_rows["split"].eq("test")].reset_index(drop=True)

# Every original training row appears once, with its original columns and order.
pd.testing.assert_frame_equal(saved_folds.drop(columns="fold"), expected_train)
check_fold(saved_folds["path"].is_unique, "A training path was assigned twice.")
check_fold(set(saved_folds["fold"]) == {1, 2, 3, 4, 5}, "Missing or unexpected fold.")

# Test rows retain all original values and their order. Neither paths nor hashes
# from test may appear in the training fold manifest.
pd.testing.assert_frame_equal(expected_test, audited_test)
check_fold(len(expected_test) == 2451, "Unexpected test row count.")
check_fold(set(saved_folds["path"]).isdisjoint(expected_test["path"]), "Test path in folds.")
check_fold(
    set(saved_folds["pixel_sha256"]).isdisjoint(expected_test["pixel_sha256"]),
    "Test image hash in folds.",
)

folds_per_hash = saved_folds.groupby("pixel_sha256")["fold"].nunique()
check_fold(folds_per_hash.eq(1).all(), "An image hash crosses folds.")

duplicates = saved_folds.loc[saved_folds.duplicated("pixel_sha256", keep=False)].copy()
check_fold(
    len(duplicates) == 2
    and duplicates["class_name"].eq("healthy_leaf").all()
    and duplicates["pixel_sha256"].nunique() == 1
    and duplicates["fold"].nunique() == 1
    and {Path(p).name for p in duplicates["path"]} == {"90.jpg", "91_3.jpg"},
    "The duplicate pair differs from the verified Step 1 images.",
)

shuffled_train = expected_train.sample(frac=1, random_state=FOLD_SEED + 1)
repeated = build_fold_manifest(shuffled_train)
pd.testing.assert_series_equal(
    saved_folds.set_index("path")["fold"].sort_index(),
    repeated.set_index("path")["fold"].sort_index(),
)

distinct = saved_folds.drop_duplicates("pixel_sha256")
per_class = pd.crosstab(distinct["class_name"], distinct["fold"]).reindex(
    index=FOLD_CLASSES, columns=range(1, N_FOLDS + 1), fill_value=0
)
check_fold(per_class.gt(0).all().all(), "A validation fold is missing a class.")
check_fold(
    (per_class.max(axis=1) - per_class.min(axis=1)).le(1).all(),
    "A class differs by more than one distinct image across folds.",
)

sizes = pd.DataFrame({
    "validation_files": saved_folds.groupby("fold").size(),
    "distinct_validation_images": distinct.groupby("fold").size(),
})
sizes["training_files"] = len(saved_folds) - sizes["validation_files"]
check_fold(
    sorted(sizes["distinct_validation_images"]) == [1578, 1578, 1578, 1579, 1579],
    "Unexpected distinct-image fold sizes.",
)

print("Distinct validation images per class:")
print(per_class.to_string())
print("\nFold sizes:")
print(sizes.to_string())
print("\nDuplicate placement:")
print(duplicates[["class_name", "fold", "path"]].to_string(index=False))
print("\nTraining files assigned exactly once:", len(saved_folds))
print("Distinct training images assigned:", len(distinct))
print("Hashes crossing folds:", int(folds_per_hash.gt(1).sum()))
print("Test rows verified unchanged:", len(expected_test))
print("Test rows in fold manifest:", int(saved_folds["split"].eq("test").sum()))
print("Step 1 project manifest byte-for-byte unchanged: True")
print("Assignments reproduced after input shuffle: True")
assert sizes.validation_files.tolist() == [1580, 1579, 1578, 1578, 1578]
assert duplicates.fold.eq(1).all()
print("STEP 2 PASS")

if args.audit_only: raise SystemExit(0)

import gc
import json
import math
import time
import shutil
from collections import OrderedDict
import matplotlib.pyplot as plt
import torchvision
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import mobilenet_v3_large, convnext_small
from torchvision.transforms.functional import pil_to_tensor

from PIL import Image
from uuid import uuid4

CLASSES = list(CLASS_NAMES)
DEVICE = torch.device("cuda")
PROB_COLS = [f"p_{name}" for name in CLASSES]
folds = saved_folds.reset_index(drop=True)
test_rows = expected_test.reset_index(drop=True)

def seed_run(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def resize_rgb(image):
    return image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)

class LeafImages(Dataset):
    def __init__(self, rows):
        self.paths = rows["path"].tolist()
        self.labels = rows["class_index"].astype(int).tolist()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as source:
            resized = resize_rgb(source)
            tensor = pil_to_tensor(resized).float().div_(255)
        return tensor, self.labels[index]
def loader(rows, batch, shuffle=False, seed=SEED):
    return DataLoader(LeafImages(rows), batch_size=batch, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed), num_workers=0, pin_memory=True)

def probabilities_ok(p, count):
    assert p.shape == (count, len(CLASSES)) and np.isfinite(p).all()
    assert (p >= 0).all() and (p <= 1).all()
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=2e-5)

class ImprovedMobileNetV3(nn.Module):
    def __init__(self):
        super().__init__()
        base = mobilenet_v3_large(weights=None)
        self.features = base.features
        channels = base.classifier[0].in_features
        self.head = nn.Sequential(OrderedDict([
            ("conv3x3", nn.Conv2d(channels, 256, 3, padding=1, bias=False)),
            ("bn256", nn.BatchNorm2d(256)),
            ("relu256", nn.ReLU()),
            ("pool1", nn.MaxPool2d(2)),
            ("conv5x5", nn.Conv2d(256, 128, 5, padding=2, bias=False)),
            ("bn128", nn.BatchNorm2d(128)),
            ("relu128", nn.ReLU()),
            ("pool2", nn.MaxPool2d(2)),
            ("global_pool", nn.AdaptiveAvgPool2d(1)),
            ("flatten", nn.Flatten()),
            ("dense512", nn.Linear(128, 512)),
            ("relu512", nn.ReLU()),
            ("dropout40", nn.Dropout(0.4)),
            ("dense256", nn.Linear(512, 256)),
            ("relu_dense256", nn.ReLU()),
            ("dropout30", nn.Dropout(0.3)),
            ("logits", nn.Linear(256, len(CLASSES))),
        ]))

    def forward(self, x):
        return self.head(self.features(x))

def conv(cin, cout, kernel, stride=1, swish=False):
    padding = "same" if stride == 1 else kernel // 2
    return nn.Sequential(nn.Conv2d(cin, cout, kernel, stride, padding, bias=False),
                         nn.BatchNorm2d(cout), nn.SiLU() if swish else nn.ReLU())

class ImprovedGoogLeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(OrderedDict([
            ("conv1", conv(3, 24, 3, 2)), ("pool1", nn.MaxPool2d(2)),
            ("conv2", conv(24, 24, 3)), ("conv3", conv(24, 18, 3)),
            ("conv4", conv(18, 12, 2)), ("conv5", conv(12, 18, 3)),
            ("pool2", nn.MaxPool2d(2)),
        ]))
        self.branches = nn.ModuleDict({
            "pointwise": conv(18, 24, 1),
            "horizontal3": nn.Sequential(conv(18, 12, 1), conv(12, 24, (1, 3), swish=True)),
            "horizontal5": nn.Sequential(conv(18, 12, 1), conv(12, 24, (1, 5), swish=True)),
            "horizontal7": nn.Sequential(conv(18, 12, 1), conv(12, 24, (1, 7), swish=True)),
            "square3": nn.Sequential(conv(18, 12, 1), conv(12, 24, 3)),
            "pooled5": nn.Sequential(nn.MaxPool2d(3, 1, 1), conv(18, 12, 1), conv(12, 24, 5)),
        })
        self.concat = nn.Identity()
        self.head = nn.Sequential(OrderedDict([
            ("pool3", nn.MaxPool2d(2)), ("gap", nn.AdaptiveAvgPool2d(1)),
            ("flatten", nn.Flatten()), ("dense80", nn.Linear(144, 80)), ("relu80", nn.ReLU()),
            ("dense40", nn.Linear(80, 40)), ("relu40", nn.ReLU()), ("logits", nn.Linear(40, 6)),
        ]))

    def forward(self, x):
        x = self.stem(x)
        merged = self.concat(torch.cat([branch(x) for branch in self.branches.values()], dim=1))
        return self.head(merged)

class ImprovedConvNeXtSmall(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = convnext_small(weights=None).features
        layers = []
        in_channels = 768
        for number, channels in enumerate((256, 128, 64, 56), start=1):
            activation = nn.SiLU() if number <= 2 else nn.ReLU()
            layers.extend([
                (f"conv{number}", nn.Conv2d(in_channels, channels, 3, padding=1, bias=False)),
                (f"bn{number}", nn.BatchNorm2d(channels)),
                (f"act{number}", activation),
            ])
            if number in (1, 3):
                # For a 2x2 stride-2 pool, ceil_mode preserves the odd trailing edge.
                layers.append((f"pool{number}", nn.MaxPool2d(2, 2, ceil_mode=True)))
            in_channels = channels
        layers.extend([
            ("global_pool", nn.AdaptiveAvgPool2d(1)), ("flatten", nn.Flatten()),
            ("dense512", nn.Linear(56, 512)), ("bn512", nn.BatchNorm1d(512)),
            ("relu512", nn.ReLU()), ("dropout40", nn.Dropout(0.4)),
            ("dense256", nn.Linear(512, 256)), ("bn256", nn.BatchNorm1d(256)),
            ("relu256", nn.ReLU()), ("dropout30", nn.Dropout(0.3)),
            ("logits", nn.Linear(256, len(CLASSES))),
        ])
        self.head = nn.Sequential(OrderedDict(layers))

    def forward(self, x):
        return self.head(self.features(x))

def visual_blocks(model):
    blocks = OrderedDict()
    for index, layer in enumerate(model.features):
        if index % 2:
            for number, residual in enumerate(layer, start=1):
                blocks[f"stage{(index+1)//2}_block{number:02d}"] = residual
        else:
            blocks["stem" if index == 0 else f"downsample{index//2}"] = layer
    blocks.update((f"head_{name}", layer) for name, layer in model.head.named_children())
    return blocks


MODELS = {"mobilenetv3": ImprovedMobileNetV3, "googlenet": ImprovedGoogLeNet,
          "convnext_small": ImprovedConvNeXtSmall}
BATCHES = {"mobilenetv3": 32, "googlenet": 32, "convnext_small": 16}
for name, build in MODELS.items():
    probe = build().eval()
    with torch.inference_mode():
        assert probe(torch.zeros(1, 3, 224, 224)).shape == (1, len(CLASSES))
    print(name, sum(p.numel() for p in probe.parameters()), "parameters")
    del probe

import inspect
import logging

logger = logging.getLogger("groundnut_all_in_one")
logger.setLevel(logging.INFO)
logger.propagate = False
for handler in list(logger.handlers):
    handler.close()
    logger.removeHandler(handler)
for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(PROJECT_ROOT / "training.log")):
    handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s"))
    logger.addHandler(handler)

def atomic_checkpoint(obj, destination):
    temporary = destination.with_suffix("." + uuid4().hex + ".tmp")
    try:
        torch.save(obj, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)

def checked_load(path, name, fold):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["signature"], state["name"], state["fold"]) != (signature, name, fold):
        raise ValueError(f"Checkpoint settings differ: {path}")
    return state

# Hash the ordered image identities, fold assignments, architectures and training recipe.
digest = hashlib.sha256()
for frame in (folds, test_rows):
    identity = frame.drop(columns="path").copy()
    identity["relative_path"] = [Path(p).relative_to(DATASET_ROOT).as_posix() for p in frame.path]
    digest.update(identity.to_csv(index=False).encode())
for build in MODELS.values():
    for method in (build.__init__, build.forward):
        digest.update(inspect.getsource(method).encode())
for fn in (conv, resize_rgb, LeafImages.__getitem__):
    digest.update(inspect.getsource(fn).encode())
recipe = dict(epochs=EPOCHS, batches=BATCHES, seed=SEED, lr=LR, decay=WEIGHT_DECAY,
              classes=CLASSES, torch=str(torch.__version__), torchvision=str(torchvision.__version__),
              protocol="adamw-final-epoch-convnext-amp-v1")
digest.update(json.dumps(recipe, sort_keys=True).encode())
signature = digest.hexdigest()
marker = PROJECT_ROOT / "run_signature.txt"
if marker.exists() and marker.read_text().strip() != signature:
    raise ValueError("Existing output uses another protocol. Select a fresh working folder.")
marker.write_text(signature)
(PROJECT_ROOT / "settings.json").write_text(json.dumps(recipe, indent=2))
print("Prior output:", RESTORE_ROOT)

def fold_dir(name, fold):
    return PROJECT_ROOT / "models" / name / f"fold_{fold}"

def final_file(name, fold):
    relative = Path("models") / name / f"fold_{fold}" / f"epoch_{EPOCHS:02d}.pt"
    if FROZEN_STUDY:
        original = RESTORE_ROOT / relative
        if original.is_file():
            return original
        return RESTORE_ROOT / f"{name}_fold_{fold}_epoch_{EPOCHS:02d}.pt"
    local = PROJECT_ROOT / relative
    return local if local.is_file() or RESTORE_ROOT is None else RESTORE_ROOT / relative

def load_final(name, fold, device=DEVICE):
    state = checked_load(final_file(name, fold), name, fold)
    assert state["epoch"] == EPOCHS
    model = MODELS[name]()
    model.load_state_dict(state["model"])
    return model.to(device).eval()

def restore_fold(name, fold, folder):
    if RESTORE_ROOT is None:
        return
    source = RESTORE_ROOT / folder.relative_to(PROJECT_ROOT)
    if not source.is_dir():
        return
    for file in sorted(source.iterdir()):
        target = folder / file.name
        if not file.is_file() or file.suffix not in (".pt", ".csv"):
            continue
        if target.exists():
            if file.name != "resume.pt":
                continue
            if checked_load(target, name, fold)["epoch"] >= checked_load(file, name, fold)["epoch"]:
                continue
        temporary = target.with_suffix(".copying")
        shutil.copyfile(file, temporary)
        os.replace(temporary, target)

@torch.inference_mode()
def validation_metrics(model, batches):
    model.eval()
    loss_sum = torch.zeros((), device=DEVICE)
    correct = torch.zeros((), dtype=torch.long, device=DEVICE)
    seen = 0
    for x, y in batches:
        y = y.to(DEVICE, non_blocking=True)
        logits = model(x.to(DEVICE, non_blocking=True))
        loss_sum += nn.functional.cross_entropy(logits, y, reduction="sum")
        correct += (logits.argmax(1) == y).sum()
        seen += len(y)
    return loss_sum.item() / seen, correct.item() / seen

def train_fold(name, fold):
    folder = fold_dir(name, fold)
    folder.mkdir(parents=True, exist_ok=True)
    restore_fold(name, fold, folder)
    resume = folder / "resume.pt"
    def epoch_file(epoch):
        return folder / f"epoch_{epoch:02d}.pt"
    if epoch_file(EPOCHS).exists():
        last = checked_load(epoch_file(EPOCHS), name, fold)
        assert last["epoch"] == EPOCHS
        assert all(epoch_file(i).is_file() for i in range(1, EPOCHS + 1))
        write_csv_atomic(pd.DataFrame(last["history"]), folder / "history.csv")
        resume.unlink(missing_ok=True)
        logger.info("%s fold %d | restored final epoch", name, fold)
        return
    seed_run(SEED + fold)
    batch = BATCHES[name]
    train_rows = folds.loc[folds.fold.ne(fold)]
    val_batches = loader(folds.loc[folds.fold.eq(fold)], batch)
    mixed = name == "convnext_small"
    if mixed:
        assert len(train_rows) % batch != 1
    model = MODELS[name]().to(DEVICE)
    if mixed:
        model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=mixed)
    history = []
    if resume.exists():
        state = checked_load(resume, name, fold)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        history = state["history"]
        assert len(history) == state["epoch"]
        assert all(epoch_file(i).exists() for i in range(1, len(history) + 1))
        del state
    for epoch in range(len(history) + 1, EPOCHS + 1):
        epoch_seed = SEED + 1000 * fold + epoch
        seed_run(epoch_seed)
        model.train()
        total_correct = torch.zeros((), device=DEVICE, dtype=torch.long)
        total_loss = torch.zeros((), device=DEVICE)
        for x, y in loader(train_rows, batch, shuffle=True, seed=epoch_seed):
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=mixed):
                logits = model(x)
                loss = nn.functional.cross_entropy(logits, y)
            total_correct += (logits.detach().argmax(1) == y).sum()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.detach() * len(y)
        mean_loss = total_loss.item() / len(train_rows)
        if not np.isfinite(mean_loss):
            raise ArithmeticError(f"Nonfinite loss for {name}, fold {fold}, epoch {epoch}")
        train_acc = total_correct.item() / len(train_rows)
        val_loss, val_acc = validation_metrics(model, val_batches)
        if not np.isfinite(val_loss):
            raise ArithmeticError(f"Nonfinite validation loss at {name} fold {fold} epoch {epoch}")
        history.append(dict(epoch=epoch, train_loss=mean_loss, train_accuracy=train_acc,
                            val_loss=val_loss, val_accuracy=val_acc))
        meta = dict(name=name, fold=fold, epoch=epoch, signature=signature, history=history)
        weights = model.state_dict()
        if epoch < EPOCHS:
            compact = {k: v.half() if v.is_floating_point() else v for k, v in weights.items()}
            atomic_checkpoint(dict(meta, model=compact), epoch_file(epoch))
            del compact
            atomic_checkpoint(dict(meta, model=weights, optimizer=optimizer.state_dict(),
                                   scaler=scaler.state_dict()), resume)
        else:
            atomic_checkpoint(dict(meta, model=weights), epoch_file(epoch))
            resume.unlink(missing_ok=True)
        write_csv_atomic(pd.DataFrame(history), folder / "history.csv")
        logger.info("%s fold %d/5 epoch %d/%d | train loss %.5f acc %.2f%% | val loss %.5f acc %.2f%% | checkpoint saved",
                    name, fold, epoch, EPOCHS, mean_loss, 100*train_acc, val_loss, 100*val_acc)

all_models_ready = all(final_file(n, f).is_file() for n in MODELS for f in range(1, 6))
if FROZEN_STUDY and not all_models_ready:
    raise FileNotFoundError("The frozen study requires all 15 final fold checkpoints from version 1.")

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score, log_loss
from sklearn.metrics import ConfusionMatrixDisplay

@torch.inference_mode()
def predict_rows(model, rows, batch):
    parts = []
    for x, _ in loader(rows, batch):
        parts.append(model(x.to(DEVICE)).softmax(1).cpu().numpy())
    result = np.concatenate(parts)
    probabilities_ok(result, len(rows))
    return result

def prediction_table(rows, p):
    probabilities_ok(p, len(rows))
    table = rows.copy().reset_index(drop=True)
    table[PROB_COLS] = p
    table["predicted"] = np.asarray(CLASSES)[p.argmax(1)]
    return table

def score(name, rows, p):
    true, pred = rows.class_index.to_numpy(), p.argmax(1)
    return dict(model=name, correct=int((pred == true).sum()), images=len(rows),
                accuracy=accuracy_score(true, pred), macro_f1=f1_score(true, pred, average="macro"),
                log_loss=log_loss(true, p / p.sum(axis=1, keepdims=True), labels=range(len(CLASSES))))

def run_base(name):
    oof = np.full((len(folds), len(CLASSES)), np.nan)
    test_parts, fold_scores = [], []
    for fold in range(1, 6):
        model = load_final(name, fold)
        valid = folds.loc[folds.fold.eq(fold)]
        p = predict_rows(model, valid, BATCHES[name])
        assert np.isnan(oof[valid.index]).all()
        oof[valid.index] = p
        fold_scores.append(dict(fold=fold, **score(name, valid, p)))
        test_parts.append(predict_rows(model, test_rows, BATCHES[name]))
        del model
        logger.info("%s fold %d | validation %d/%d (%.2f%%)", name, fold,
                    fold_scores[-1]["correct"], len(valid), 100 * fold_scores[-1]["accuracy"])
    ptest = np.mean(test_parts, axis=0, dtype=np.float64)
    out = PROJECT_ROOT / "models" / name
    for file, table in [("oof", prediction_table(folds, oof)), ("test", prediction_table(test_rows, ptest)),
                        ("fold_scores", pd.DataFrame(fold_scores))]:
        write_csv_atomic(table, out / f"{file}.csv")
    metric = score(name, test_rows, ptest)
    acc = pd.DataFrame(fold_scores).accuracy
    metric.update(mean_fold_accuracy=acc.mean(), sd_fold_accuracy=acc.std())
    logger.info("%s individual test | %d/%d (%.2f%%)", name, metric["correct"], len(test_rows),
                100 * metric["accuracy"])
    return metric

if not FROZEN_STUDY:
    new_jobs = 0
    base_results = []
    for name in MODELS:
        for fold in range(1, 6):
            needs_training = not final_file(name, fold).is_file()
            if needs_training and NEW_FOLDS_PER_RUN is not None and new_jobs >= NEW_FOLDS_PER_RUN:
                continue
            train_fold(name, fold)
            new_jobs += int(needs_training)
        if all(final_file(name, fold).is_file() for fold in range(1, 6)):
            base_results.append(run_base(name))
            individual = pd.DataFrame(base_results)
            write_csv_atomic(individual, PROJECT_ROOT / "individual_test_scores.csv")
            display(individual.round(4))
    all_models_ready = len(base_results) == len(MODELS)
    if not all_models_ready:
        completed = sum(final_file(n, f).is_file() for n in MODELS for f in range(1, 6))
        print(f"PARTIAL RUN SAVED | {completed}/15 folds. Attach this version's output and Run All again.")

def stack_inputs(rows, split):
    parts = []
    for name in MODELS:
        file = PROJECT_ROOT / "models" / name / f"{split}.csv"
        table = pd.read_csv(file).set_index("path", verify_integrity=True)
        assert len(rows) == len(table) and set(table.index) == set(rows.path)
        table = table.loc[rows.path]
        for col in ("class_index", "pixel_sha256", *(["fold"] if split == "oof" else [])):
            np.testing.assert_array_equal(table[col], rows[col])
        p = table[PROB_COLS].to_numpy()
        probabilities_ok(p, len(rows))
        parts.append(p)
    return np.column_stack(parts)

if all_models_ready and not FROZEN_STUDY:
    X_train = stack_inputs(folds, "oof")
    X_test = stack_inputs(test_rows, "test")
    assert X_train.shape == (7893, 18) and X_test.shape == (2451, 18)
    stack = CatBoostClassifier(loss_function="MultiClass", iterations=400, depth=5, learning_rate=0.05,
                               random_seed=SEED, thread_count=4, verbose=False, allow_writing_files=False)
    stack.fit(X_train, folds.class_index)
    np.testing.assert_array_equal(stack.classes_, np.arange(len(CLASSES)))
    stack.save_model(str(PROJECT_ROOT / "stack.cbm"))
    stack_probs = stack.predict_proba(X_test)
    stack_test = prediction_table(test_rows, stack_probs)
    write_csv_atomic(stack_test, PROJECT_ROOT / "stack_test.csv")
    comparison = pd.concat([individual, pd.DataFrame([score("CatBoost stack", test_rows, stack_probs)])],
                           ignore_index=True)
    write_csv_atomic(comparison, PROJECT_ROOT / "test_comparison.csv")
    display(comparison[["model", "correct", "images", "accuracy", "macro_f1", "log_loss"]].round(4))
    fig, axes = plt.subplots(2, 2, figsize=(13, 11), constrained_layout=True)
    recalls = []
    for ax, (name, p) in zip(axes.flat, [(n, X_test[:, i*6:i*6+6]) for i, n in enumerate(MODELS)]
                             + [("CatBoost stack", stack_probs)]):
        pred = p.argmax(1)
        cm = confusion_matrix(test_rows.class_index, pred, labels=range(6))
        ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(ax=ax, xticks_rotation=45,
                                                                colorbar=False, cmap="Blues")
        ax.set_title(name)
        recalls.append(dict(model=name, **dict(zip(CLASSES, recall_score(test_rows.class_index, pred,
                                                 labels=range(6), average=None)))))
    fig.savefig(PROJECT_ROOT / "confusion_matrices.png", dpi=120)
    plt.close("all")
    recalls = pd.DataFrame(recalls)
    write_csv_atomic(recalls, PROJECT_ROOT / "per_class_recall.csv")
    display(recalls.round(4))
