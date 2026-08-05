from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from pathlib import Path

from .evaluation import evaluate
from .image import load_image
from .report import write


def _prediction(item: dict[str, object], image_path: Path, command: str | None) -> str:
    if command is None:
        return str(item.get("predicted_text", ""))
    arguments = [part.replace("{image}", str(image_path)) for part in shlex.split(command)]
    completed = subprocess.run(arguments, check=True, capture_output=True, text=True, timeout=30)
    return completed.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="compare machine-vision setup candidates")
    parser.add_argument("manifest", nargs="?", default="examples/manifest.json")
    parser.add_argument("--ocr-command", help="external OCR command; use {image} as the path placeholder")
    parser.add_argument("--report", default="visionbench-report.html")
    args = parser.parse_args()
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    candidates = []
    for item in manifest["candidates"]:
        image_path = manifest_path.parent / item["image"]
        image = load_image(image_path)
        if item.get("roi"):
            image = image.crop(*map(int, item["roi"]))
        predicted = _prediction(item, image_path, args.ocr_command)
        candidates.append(evaluate(item["name"], image, item["expected_text"], predicted))
    write(args.report, candidates)
    for candidate in sorted(candidates, key=lambda value: value.quality_score, reverse=True):
        print(f"{candidate.quality_score:5.1f}  {candidate.name}  OCR={candidate.ocr_similarity:.1%}")
    print(f"report written: {Path(args.report).resolve()}")


if __name__ == "__main__":
    main()

