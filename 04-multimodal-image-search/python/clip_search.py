"""
Zero-shot multimodal image search with CLIP: no fine-tuning, no training
run -- just the pretrained joint image/text embedding space, used to
rank a gallery of images against a free-text query.

This is the Python reference implementation using the real
`transformers` CLIPModel. The live browser demo (web/index.html) uses
the identical model (openai/clip-vit-base-patch32, exported to ONNX as
Xenova/clip-vit-base-patch32) running fully client-side via
transformers.js -- no server, no API calls, the model runs in the
visitor's browser.

Requires network access to download the pretrained CLIP weights from
the Hugging Face Hub -- not runnable in a network-sandboxed environment,
same constraint documented for the other projects in this suite.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


class ClipImageSearch:
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        self.model = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()
        self.image_paths: list[Path] = []
        self.image_embeddings: torch.Tensor | None = None

    @torch.no_grad()
    def index_images(self, image_paths: list[Path]) -> None:
        images = [Image.open(p).convert("RGB") for p in image_paths]
        inputs = self.processor(images=images, return_tensors="pt")
        embeds = self.model.get_image_features(**inputs)
        self.image_embeddings = embeds / embeds.norm(dim=-1, keepdim=True)
        self.image_paths = image_paths

    @torch.no_grad()
    def search(self, query: str, top_k: int = 5) -> list[tuple[Path, float]]:
        if self.image_embeddings is None:
            raise RuntimeError("Call index_images() first")
        inputs = self.processor(text=[query], return_tensors="pt", padding=True)
        text_embed = self.model.get_text_features(**inputs)
        text_embed = text_embed / text_embed.norm(dim=-1, keepdim=True)

        similarities = (self.image_embeddings @ text_embed.T).squeeze(-1)
        top_indices = similarities.argsort(descending=True)[:top_k]
        return [(self.image_paths[i], float(similarities[i])) for i in top_indices]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CLIP zero-shot image search over a local image folder")
    parser.add_argument("--images-dir", required=True, help="folder of images to index")
    parser.add_argument("--query", required=True, help="free-text search query")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    image_dir = Path(args.images_dir)
    paths = sorted([p for p in image_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}])
    if not paths:
        raise SystemExit(f"No images found in {image_dir}")

    engine = ClipImageSearch()
    engine.index_images(paths)
    results = engine.search(args.query, top_k=args.top_k)

    print(f"Top {len(results)} matches for '{args.query}':")
    for path, score in results:
        print(f"  {score:.4f}  {path.name}")
