import argparse

from anomalib.engine import Engine

from Anomaly_D.models.pc.common import RESULT_ROOT, build_datamodule, build_model, prepare_data_view


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EfficientAD-S at 640x360.")
    parser.add_argument("--max-steps", type=int, default=70_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prepare_data_view()

    engine = Engine(
        default_root_dir=RESULT_ROOT,
        accelerator="gpu",
        devices=1,
        max_epochs=-1,
        max_steps=args.max_steps,
        deterministic=True,
    )
    engine.fit(model=build_model(), datamodule=build_datamodule())


if __name__ == "__main__":
    main()
