from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GrayImage:
    width: int
    height: int
    pixels: tuple[int, ...]
    maximum: int = 255

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("image dimensions must be positive")
        if len(self.pixels) != self.width * self.height:
            raise ValueError("pixel count does not match image dimensions")
        if self.maximum <= 0 or any(pixel < 0 or pixel > self.maximum for pixel in self.pixels):
            raise ValueError("pixel is outside the declared image range")

    def at(self, x: int, y: int) -> int:
        return self.pixels[y * self.width + x]

    def crop(self, x: int, y: int, width: int, height: int) -> "GrayImage":
        if x < 0 or y < 0 or width <= 0 or height <= 0 or x + width > self.width or y + height > self.height:
            raise ValueError("ROI is outside the image")
        pixels = tuple(self.at(column, row) for row in range(y, y + height) for column in range(x, x + width))
        return GrayImage(width, height, pixels, self.maximum)


def _tokens(data: bytes) -> list[bytes]:
    cleaned: list[bytes] = []
    for line in data.splitlines():
        line = line.partition(b"#")[0]
        cleaned.extend(line.split())
    return cleaned


def load_pgm(path: str | Path) -> GrayImage:
    data = Path(path).read_bytes()
    tokens = _tokens(data)
    if len(tokens) < 4 or tokens[0] != b"P2":
        raise ValueError("built-in loader accepts ASCII PGM (P2); install Pillow for other formats")
    width, height, maximum = map(int, tokens[1:4])
    pixels = tuple(map(int, tokens[4:]))
    return GrayImage(width, height, pixels, maximum)


def load_image(path: str | Path) -> GrayImage:
    path = Path(path)
    if path.suffix.lower() == ".pgm":
        return load_pgm(path)
    try:
        from PIL import Image
    except ImportError as error:
        raise RuntimeError("install visionbench[images] to read PNG, JPEG or BMP files") from error
    with Image.open(path, formats=("PNG", "JPEG", "BMP")) as source:
        image = source.convert("L")
        return GrayImage(image.width, image.height, image.get_flattened_data(), 255)

