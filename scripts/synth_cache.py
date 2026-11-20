"""A synthetic cache in the training layout (notes/CONTRACTS.md), for testing the trainer without the real one:
random latents, word-salad captions with their per-sentence T5 token counts (long_tok), a people flag (ppl), six
sources with weights, val rows and val images.

    python scripts/synth_cache.py out/cache/synth512 --res 512 --n 4000 --tok out/models/t5
    python scripts/synth_cache.py CACHE --res 128 --n 400 --tok TOKDIR --tiny-t5 MODELS/t5     # CPU tests: a 1-layer T5
"""
from __future__ import annotations
import argparse, json, os, shutil, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from tinydit import text as T                                   # noqa: E402

WEIGHTS = {"pexels": .35, "megalith": .20, "flux": .15, "ccby": .10, "openimages": .10, "coco": .10}
SHAPES = {"1_1": (512, 512), "4_3": (576, 448), "3_4": (448, 576), "3_2": (640, 416), "2_3": (416, 640)}   # [W, H] at 512
WORDS = ("a the of in on with and at by from young old tall woman man child person people portrait photo close-up "
         "wearing dress jacket coat shirt hat scarf glasses red blue green black white golden soft warm cold natural "
         "light window shadow background street city park forest beach mountain river sky clouds sunset morning "
         "standing sitting walking looking smiling holding camera lens shallow depth field bokeh detailed texture").split()


def sentence(rng, lo, hi):
    return " ".join(rng.choice(WORDS, rng.integers(lo, hi))).capitalize() + "."


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root"); p.add_argument("--res", type=int, default=512); p.add_argument("--n", type=int, default=4000)
    p.add_argument("--val", type=int, default=8, help="val rows per source")
    p.add_argument("--tok", required=True, help="a directory with the flan-t5 tokenizer files")
    p.add_argument("--tiny-t5", default=None, help="also write a random 1-layer T5 encoder (d_model 768) and the tokenizer here")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok)
    rng = np.random.default_rng(a.seed)
    r16 = lambda x: 16 * max(1, round(x * a.res / 512 / 16))
    buckets = {b: [r16(w), r16(h)] for b, (w, h) in SHAPES.items()}
    srcs = list(WEIGHTS)
    rows = {b: [] for b in buckets}
    nval = dict.fromkeys(srcs, 0)
    for i in range(a.n):
        s = srcs[rng.choice(len(srcs), p=np.array(list(WEIGHTS.values())))]
        b = list(buckets)[rng.integers(len(buckets))]
        longs = [" ".join(sentence(rng, 8, 25) for _ in range(rng.integers(2, 9))) for _ in range(rng.integers(1, 3))]
        val = nval[s] < a.val; nval[s] += val
        rows[b].append({"src": s, "id": str(i), "long": longs, "short": [sentence(rng, 4, 12)],
                        "long_tok": [T.sentence_tokens(tok, T.split_sentences(c)) for c in longs],
                        "crop": 0.0, "w": buckets[b][0], "h": buckets[b][1], "val": bool(val), "ppl": bool(rng.random() < 0.4)})
    os.makedirs(a.root, exist_ok=True)
    for b, (w, h) in buckets.items():
        d = os.path.join(a.root, b); os.makedirs(d, exist_ok=True)
        lat = np.lib.format.open_memmap(os.path.join(d, "lat.npy"), mode="w+", dtype=np.float16, shape=(len(rows[b]), 32, h // 8, w // 8))
        for i in range(0, len(rows[b]), 256):
            lat[i:i + 256] = rng.standard_normal(lat[i:i + 256].shape, dtype=np.float32).astype(np.float16)
        lat.flush()
        with open(os.path.join(d, "rows.jsonl"), "w") as f:
            for r in rows[b]: f.write(json.dumps(r) + "\n")
        nv = sum(r["val"] for r in rows[b])
        np.save(os.path.join(d, "val_images.npy"), rng.integers(0, 256, (nv, 3, h, w), dtype=np.uint8))
    json.dump({"ae": "flux2", "latent_ch": 32, "res": a.res, "buckets": buckets, "sources": srcs, "weights": WEIGHTS},
              open(os.path.join(a.root, "meta.json"), "w"), indent=1)
    json.dump({"mean": [0.0] * 32, "std": [1.0] * 32}, open(os.path.join(a.root, "stats.json"), "w"))
    print(f"cache {a.root}: {a.n} rows at {a.res} px, buckets {buckets}, val per source {nval}", flush=True)
    if a.tiny_t5:
        import torch
        from transformers import T5Config, T5EncoderModel
        os.makedirs(a.tiny_t5, exist_ok=True)
        torch.manual_seed(0)
        T5EncoderModel(T5Config(vocab_size=32128, d_model=T.D_MODEL, d_kv=64, d_ff=256, num_layers=1, num_heads=2,
                                feed_forward_proj="gated-gelu", is_encoder_decoder=False, use_cache=False)).save_pretrained(a.tiny_t5)
        tok.save_pretrained(a.tiny_t5)
        print(f"tiny T5 encoder -> {a.tiny_t5}", flush=True)


if __name__ == "__main__":
    main()
