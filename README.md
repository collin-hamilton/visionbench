# visionbench

visionbench compares machine-vision setup candidates against the same labeled images. it measures exposure, contrast, clipping and edge sharpness, adds OCR agreement when a prediction is available, and produces one ranked report instead of relying on a setup that only looked good during commissioning.

the repository includes small synthetic PGM fixtures so the complete evaluation runs without a camera, image library or OCR installation.

## features

- evaluates full images or a configured rectangular ROI.
- measures mean exposure, contrast, clipped pixels and Laplacian sharpness.
- compares normalized OCR text with edit-distance similarity.
- ranks multiple lighting, exposure, lens or preprocessing candidates.
- accepts stored predictions for repeatable tests.
- can call an external OCR executable with a bounded timeout.
- reads ASCII PGM with the standard library and PNG, JPEG or BMP with the optional Pillow extra.
- creates a self-contained html comparison report.

## quick start

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
visionbench examples/manifest.json
```

open `visionbench-report.html`. the balanced synthetic setup should rank above the low-contrast setup.

for normal image formats:

```sh
python -m pip install -e ".[images]"
```

an installed OCR command can be supplied without coupling the evaluator to one engine:

```sh
visionbench my-manifest.json --ocr-command "tesseract {image} stdout --psm 7"
```

## manifest

each candidate names an image, expected transcription, optional stored prediction and optional ROI `[x, y, width, height]`. use the same physical part set across candidates. changing both the lighting and the test parts removes the basis for comparison.

## running tests

```sh
python -m unittest discover -s tests -v
```

the tests cover text normalization, sharpness discrimination, quality ranking and ROI bounds.

## important limitation

the combined score is a setup-screening aid, not a production acceptance threshold. final validation needs representative good, marginal and bad parts, fixed camera geometry, repeatable acquisition settings and the actual production decision policy. a sharp image can still be the wrong image.

