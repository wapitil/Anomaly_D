import argparse
import json
from pathlib import Path

from rdk_server.client import local_url_from_config, report_detection


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("defect_name", nargs="?", default="scratch")
    parser.add_argument(
        "--config", default=str(Path(__file__).with_name("local_config.json"))
    )
    parser.add_argument("--image-path", default="")
    parser.add_argument("--local-url")
    return parser.parse_args()


def main():
    args = parse_args()
    local_url = args.local_url or local_url_from_config(args.config)
    result = report_detection(
        args.defect_name,
        local_url=local_url,
        image_path=args.image_path,
        defects=[],
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
