from __future__ import annotations

import html
from pathlib import Path
from typing import Sequence

from .evaluation import Candidate


def render(candidates: Sequence[Candidate]) -> str:
    ranked = sorted(candidates, key=lambda item: item.quality_score, reverse=True)
    rows = "".join(
        "<tr>"
        f"<td>{index}</td><td>{html.escape(candidate.name)}</td>"
        f"<td><b>{candidate.quality_score:.1f}</b></td>"
        f"<td>{candidate.exposure:.3f}</td><td>{candidate.contrast:.3f}</td>"
        f"<td>{candidate.sharpness:.4f}</td><td>{candidate.clipped_percent:.1%}</td>"
        f"<td>{candidate.ocr_similarity:.1%}</td>"
        f"<td>{html.escape(candidate.predicted_text)}</td>"
        "</tr>"
        for index, candidate in enumerate(ranked, 1)
    )
    return f"""<!doctype html><html lang='en'><head><meta charset='utf-8'><title>visionbench report</title>
<style>body{{font:14px ui-monospace,monospace;margin:38px;background:#f5f5f0;color:#18201b}}h1{{font-size:36px}}table{{border-collapse:collapse;width:100%;background:#fff}}th,td{{border:1px solid #cfd5d0;padding:8px;text-align:left}}tbody tr:first-child{{background:#eaffd7}}</style></head>
<body><h1>visionbench setup comparison</h1><p>ranked by exposure, contrast, sharpness, clipping and labeled OCR agreement.</p>
<table><thead><tr><th>rank</th><th>setup</th><th>score</th><th>exposure</th><th>contrast</th><th>sharpness</th><th>clipped</th><th>OCR</th><th>prediction</th></tr></thead><tbody>{rows}</tbody></table></body></html>"""


def write(path: str | Path, candidates: Sequence[Candidate]) -> None:
    Path(path).write_text(render(candidates), encoding="utf-8")

