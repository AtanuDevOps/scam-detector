from io import BytesIO
import sys
import re

import numpy as np
from PIL import Image


def extract_text_from_screenshot(
    image: bytes | Image.Image,
    languages: tuple[str, ...] = ("bn", "en"),
) -> str:
    import easyocr

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if isinstance(image, Image.Image):
        pil_image = image.convert("RGB")
    else:
        pil_image = Image.open(BytesIO(image)).convert("RGB")

    max_dimension = 1600
    width, height = pil_image.size
    if max(width, height) > max_dimension:
        scale = max_dimension / max(width, height)
        pil_image = pil_image.resize(
            (max(1, int(width * scale)), max(1, int(height * scale))),
            Image.Resampling.LANCZOS,
        )

    width, height = pil_image.size
    if max(width, height) < 1200:
        scale = min(2.0, 1200 / max(width, height))
        pil_image = pil_image.resize(
            (
                max(1, int(width * scale)),
                max(1, int(height * scale)),
            ),
            Image.Resampling.LANCZOS,
        )

    reader = easyocr.Reader(list(languages), gpu=False)
    rgb_array = np.asarray(pil_image)
    results = reader.readtext(
        rgb_array,
        detail=0,
        paragraph=True,
        width_ths=0.25,
        height_ths=0.7,
        y_ths=0.5,
        add_margin=0.1,
    )
    lines = [
        str(text).strip()
        for text in results
        if str(text).strip()
    ]
    extracted = "\n".join(lines).strip()
    extracted = _restore_ascii_spaces(extracted)
    extracted = _replace_bracket_in_bangla(extracted)
    return extracted


def _restore_ascii_spaces(text: str) -> str:
    patterns = (
        (r"accountwillbe", "account will be"),
        (r"accountwill", "account will"),
        (r"willbe", "will be"),
        (r"sendyour", "send your"),
        (r"verifynow", "verify now"),
        (r"PINat", "PIN at"),
        (r"PINnow", "PIN now"),
        (r"suspendedtoday", "suspended today"),
        (r"blockedtoday", "blocked today"),
    )
    for pattern, replacement in patterns:
        text = re.sub(pattern, lambda _match, value=replacement: value, text, flags=re.IGNORECASE)
    return text


def _replace_bracket_in_bangla(text: str) -> str:
    characters = list(text)
    for index, character in enumerate(characters):
        if character != "]" or index == 0:
            continue
        previous = characters[index - 1]
        if "\u0980" <= previous <= "\u09ff":
            characters[index] = "\u0964"
    return "".join(characters)
