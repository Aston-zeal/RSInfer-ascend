"""Build a real conditional-generation prefill from the ordered OpenAI chat content."""

from .inputs import PrefillLayout


def prepare_chat(hf, messages, processor, resolve_image, **template_options):
    """resolve_image returns a decoded image for a URL allowed by the deployment."""
    layout = PrefillLayout.from_config(hf)
    chat, images = [], []
    for message in messages:
        content = message["content"]
        if not isinstance(content, str):
            normalized = []
            for part in content:
                if part["type"] == "image_url":
                    source = part["image_url"]
                    if source.get("detail", "auto") != "auto":
                        raise ValueError("explicit image detail is unsupported")
                    images.append(resolve_image(source["url"]))
                    normalized.append({"type": "image"})
                elif part["type"] == "text":
                    normalized.append({"type": "text", "text": part["text"]})
                else:
                    raise ValueError("unknown chat content part")
            content = normalized
        chat.append({"role": message["role"], "content": content})
    prompt = processor.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=True, **template_options
    )
    batch = processor(text=[prompt], images=images or None, return_tensors="pt")
    (ids,) = batch["input_ids"]
    if not images:
        if (ids == layout.image_token).any():
            raise ValueError("image placeholders without images")
        return ids, None, None, []
    pixels, grid = batch["pixel_values"], batch["image_grid_thw"]
    if (
        tuple(grid.shape) != (len(images), 3)
        or sum(t * h * w for t, h, w in grid.tolist()) != pixels.shape[0]
    ):
        raise ValueError("processor image count or patch count mismatch")
    indices = (ids == layout.image_token).nonzero().flatten().tolist()
    starts = []
    offset = 0
    for t, h, w in grid.tolist():
        if min(t, h, w) < 1 or h % layout.merge or w % layout.merge:
            raise ValueError("invalid image grid")
        count = t * (h // layout.merge) * (w // layout.merge)
        positions = indices[offset : offset + count]
        if len(positions) != count or positions[-1] - positions[0] + 1 != count:
            raise ValueError("processor placeholders differ from image grid")
        starts.append(positions[0])
        offset += count
    if offset != len(indices):
        raise ValueError("unbound image placeholders")
    return ids, pixels, grid, starts
