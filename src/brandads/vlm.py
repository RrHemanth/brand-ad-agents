import base64
import io
from pathlib import Path
from typing import Literal

import anthropic
from PIL import Image
from pydantic import BaseModel, Field

VLM_MODEL = "claude-haiku-5-5"
Category = Literal["product", "food_drink", "lifestyle", "text_graphic", "logo", "other"]


class ImageLabel(BaseModel):
    category: Category
    usable_in_video: bool = Field(
        description="True if the image could fill a video frame as is: a clear photo, no large baked-in text, "
                    "not a logo, icon or screenshot.")
    products_shown: list[str] = Field(
        description="Products from the known-products list that are clearly visible, names copied exactly. Empty if none.")
    description: str = Field(description="One short sentence describing what is visible.")


PROMPT = """This image is from the {brand} website.

Categories:
- product: a product by itself (shoe, phone, sofa, bottle)
- food_drink: a close-up of food or a drink
- lifestyle: people doing something (running, eating, playing)
- text_graphic: a banner or graphic with big words written on it
- logo: a logo or icon
- other: screenshot, map, chart, anything else

Known products: {products}

Call the save_image_label tool."""

TOOL = {"name": "save_image_label", "description": "Save the image label.",
        "input_schema": ImageLabel.model_json_schema()}


def image_b64(path: str, max_side: int = 768) -> str:
    with Image.open(path) as im:
        im = im.convert("RGBA").convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def label_image(client: anthropic.Anthropic, brand: str, products: list[str], path: str):
    msg = client.messages.create(
        model=VLM_MODEL, max_tokens=2000, tools=[TOOL],
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": image_b64(path)}},
            {"type": "text", "text": PROMPT.format(brand=brand, products=", ".join(products) or "none")},
        ]}],
    )
    if msg.stop_reason == "max_tokens":
        raise ValueError("output hit max_tokens (truncated)")
    call = next((b for b in msg.content if b.type == "tool_use"), None)
    if call is None:
        raise ValueError("model replied without calling save_image_label")
    usage = {"input_tokens": msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens}
    return ImageLabel.model_validate(call.input), usage