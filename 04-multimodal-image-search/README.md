# 04 · Zero-Shot Image Search

Search a photo gallery by meaning, not filenames or tags — CLIP's joint image/text embedding space, zero-shot,
no fine-tuning.

- **`python/clip_search.py`** — reference implementation using `transformers.CLIPModel`
  (`openai/clip-vit-base-patch32`). Indexes a folder of images, embeds a text query, ranks by cosine
  similarity. Needs network access to download pretrained weights.
- **`web/index.html`** — the same model (`Xenova/clip-vit-base-patch32`, an ONNX export), running fully
  client-side via `@huggingface/transformers` (transformers.js). The gallery is 12 fixed photos from
  Lorem Picsum; type any free-text query and every image is scored fresh against it via
  `pipeline('zero-shot-image-classification', ...)` — genuinely live, not a precomputed lookup.

**Honest caveat:** this is the one demo in the suite that couldn't be tested end-to-end before shipping — no
real browser was available in the build environment to confirm the model downloads and runs correctly. If it
doesn't load on first open, check the browser console.

## Run it

```bash
pip install -r python/requirements.txt
python python/clip_search.py --images-dir ./some_folder --query "a dog running"
```
