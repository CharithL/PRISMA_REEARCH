"""Optional local visual inspection. Interpretations never count as verified text."""

from functools import lru_cache
from io import BytesIO


@lru_cache(maxsize=1)
def load(path):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.set_num_threads(3)
    processor = AutoProcessor.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    processor.image_processor.do_image_splitting = False
    model = AutoModelForImageTextToText.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_safetensors=True
    )
    return processor, model.eval()


def describe(path, png):
    import torch
    from PIL import Image

    processor, model = load(path)
    prompt = processor.apply_chat_template(
        [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {
                        "type": "text",
                        "text": "Describe the main diagram or plot in this research page. Mention labels you can read.",
                    },
                ],
            }
        ],
        add_generation_prompt=True,
    )
    data = processor(
        text=prompt,
        images=[Image.open(BytesIO(png)).convert("RGB")],
        return_tensors="pt",
    )
    with torch.inference_mode():
        ids = model.generate(
            **data, max_new_tokens=96, no_repeat_ngram_size=4, do_sample=False
        )
    answer = processor.batch_decode(
        ids[:, data["input_ids"].shape[1] :], skip_special_tokens=True
    )[0].strip()
    if not answer:
        raise ValueError("Empty local vision output")
    return answer
