"""Deterministic preparation for SEVA; never infer a mask from RGB colours."""

import io

from PIL import Image, ImageOps


INPUT_VERSION = b"seva-reference-v2\0"


def prepare_reference(raw: bytes) -> bytes:
    with Image.open(io.BytesIO(raw)) as source:
        if min(source.size) < 256 or source.width * source.height > 24_000_000:
            raise ValueError("Reference must be at least 256px per side and at most 24MP")
        image = ImageOps.exif_transpose(source).convert("RGBA")
        alpha = image.getchannel("A")
        if alpha.getextrema()[0] < 255:
            # Trust supplied transparency, including palette PNG / transparent WebP.
            # Discard invisible RGB (often black) before SEVA sees the image.
            box = alpha.point(lambda value: 255 if value > 8 else 0).getbbox()
            if box is None:
                raise ValueError("Reference contains no visible subject")
            image = image.crop(box)
            # Keep aspect ratio and the entire subject, with room for a camera turn.
            margin = max(1, round(max(image.size) * 0.09))
            canvas = Image.new("RGBA", (image.width + margin * 2, image.height + margin * 2), "white")
            canvas.alpha_composite(image, (margin, margin))
            image = canvas
        image = image.convert("RGB")
        output = io.BytesIO()
        image.save(output, "PNG")
        return output.getvalue()
