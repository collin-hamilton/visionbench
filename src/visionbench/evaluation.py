from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from statistics import fmean, pvariance, pstdev

from .image import GrayImage


@dataclass(frozen=True)
class Candidate:
    name: str
    exposure: float
    contrast: float
    clipped_percent: float
    sharpness: float
    ocr_similarity: float
    quality_score: float
    expected_text: str
    predicted_text: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().upper())


def edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for left_index, left_character in enumerate(left, 1):
        current = [left_index]
        for right_index, right_character in enumerate(right, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left_character != right_character),
                )
            )
        previous = current
    return previous[-1]


def text_similarity(expected: str, predicted: str) -> float:
    expected, predicted = normalize_text(expected), normalize_text(predicted)
    length = max(len(expected), len(predicted), 1)
    return max(0.0, 1.0 - edit_distance(expected, predicted) / length)


def image_metrics(image: GrayImage) -> dict[str, float]:
    normalized = [pixel / image.maximum for pixel in image.pixels]
    exposure = fmean(normalized)
    contrast = pstdev(normalized)
    clipped = sum(value <= 0.02 or value >= 0.98 for value in normalized) / len(normalized)
    laplacian: list[float] = []
    for y in range(1, image.height - 1):
        for x in range(1, image.width - 1):
            center = image.at(x, y) / image.maximum
            value = (
                image.at(x - 1, y) / image.maximum
                + image.at(x + 1, y) / image.maximum
                + image.at(x, y - 1) / image.maximum
                + image.at(x, y + 1) / image.maximum
                - 4 * center
            )
            laplacian.append(value)
    sharpness = pvariance(laplacian) if len(laplacian) > 1 else 0.0
    return {
        "exposure": exposure,
        "contrast": contrast,
        "clipped_percent": clipped,
        "sharpness": sharpness,
    }


def evaluate(name: str, image: GrayImage, expected_text: str, predicted_text: str) -> Candidate:
    metrics = image_metrics(image)
    similarity = text_similarity(expected_text, predicted_text)
    exposure_score = max(0.0, 1.0 - abs(metrics["exposure"] - 0.5) / 0.5)
    contrast_score = min(metrics["contrast"] / 0.25, 1.0)
    sharpness_score = min(metrics["sharpness"] / 0.25, 1.0)
    clipping_score = max(0.0, 1.0 - metrics["clipped_percent"] / 0.15)
    score = 100 * (
        0.2 * exposure_score
        + 0.2 * contrast_score
        + 0.25 * sharpness_score
        + 0.1 * clipping_score
        + 0.25 * similarity
    )
    return Candidate(
        name=name,
        exposure=metrics["exposure"],
        contrast=metrics["contrast"],
        clipped_percent=metrics["clipped_percent"],
        sharpness=metrics["sharpness"],
        ocr_similarity=similarity,
        quality_score=score,
        expected_text=expected_text,
        predicted_text=predicted_text,
    )

