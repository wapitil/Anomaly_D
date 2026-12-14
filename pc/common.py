from pathlib import Path

from anomalib.data import Folder
from anomalib.models import EfficientAd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "batch_one"
SPLIT_ROOT = DATA_ROOT / "splits"
DATA_VIEW_ROOT = DATA_ROOT / "efficientad"
RESULT_ROOT = PROJECT_ROOT / "pc" / "results" / "efficientad_s_640x360"
IMAGENETTE_ROOT = PROJECT_ROOT / "data" / "imagenette2"
IMAGE_SIZE = (360, 640)

SPLITS = {
    "train/normal": SPLIT_ROOT / "train_normal.txt",
    "test/normal": SPLIT_ROOT / "test_normal.txt",
    "test/white_point": SPLIT_ROOT / "test_white_point.txt",
}


def prepare_data_view() -> None:
    """Create a symlink view that preserves the explicit train/test splits."""
    for relative_dir, manifest in SPLITS.items():
        target_dir = DATA_VIEW_ROOT / relative_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        image_paths = [
            Path(line.strip())
            for line in manifest.read_text().splitlines()
            if line.strip()
        ]
        for image_path in image_paths:
            if not image_path.is_file():
                raise FileNotFoundError(f"Missing image from {manifest}: {image_path}")
            link_path = target_dir / image_path.name
            if link_path.is_symlink() and link_path.resolve() == image_path.resolve():
                continue
            if link_path.exists() or link_path.is_symlink():
                raise FileExistsError(f"Unexpected file in data view: {link_path}")
            link_path.symlink_to(image_path)


def build_datamodule() -> Folder:
    return Folder(
        name="batch_one_white_point",
        root=DATA_VIEW_ROOT,
        normal_dir="train/normal",
        normal_test_dir="test/normal",
        abnormal_dir="test/white_point",
        extensions=(".jpg", ".jpeg"),
        train_batch_size=1,
        eval_batch_size=1,
        num_workers=4,
        test_split_mode="from_dir",
        val_split_mode="from_test",
        val_split_ratio=0.5,
        seed=42,
    )


def build_model() -> EfficientAd:
    return EfficientAd(
        imagenet_dir=IMAGENETTE_ROOT,
        model_size="small",
        pre_processor=EfficientAd.configure_pre_processor(image_size=IMAGE_SIZE),
    )
