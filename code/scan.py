"""Weight scan v3 (frozen before the pilot; PIPELINE.md §5, review_pipeline_v2.md scan-code findings).

For a LoRA adapter, dW = (alpha/r) * B @ A per module. For o_proj and down_proj (the modules that write into the
residual stream), take the exact top-k left singular vectors of dW (QR of B and A^T, then SVD of the 16x16 core:
exact and deterministic). Score every vocabulary token v by

    score(v) = max over directions d of | d_hat . w_hat(v) |,   w(v) = ln_f * u_v  centered over the vocabulary,

i.e. the exact max |cos| between a write direction and the token's (final-norm-scaled, mean-removed) unembedding
row. No sampled null: the cosine already normalizes each token's own norm, which is all the old per-token random
null did (with sampling noise). Ranks are 0-based among word-like tokens (leading space, ASCII alphabetic,
>= 4 chars). A country's score is the max over its single-token surface forms.

Also computes the "simple" baseline the scan must beat: sum over layers of || dW^T w_hat(v) || (how strongly the
adapter can write along token v), with no SVD and no direction selection.

Usage: python scan.py ADAPTER_DIR BASE_MODEL_DIR out.json [--k 4]
"""
import json
import os
import sys

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer

MODULES = ("self_attn.o_proj", "mlp.down_proj")


def load_base(base_dir):
    """(cpsc471) Works for sharded and single-file checkpoints, and for tied embeddings (Qwen2.5-3B/0.5B have no
    lm_head.weight: the unembedding is model.embed_tokens.weight)."""
    ip = os.path.join(base_dir, "model.safetensors.index.json")
    idx = json.load(open(ip))["weight_map"] if os.path.exists(ip) else None
    cfg = json.load(open(os.path.join(base_dir, "config.json")))
    head = "model.embed_tokens.weight" if cfg.get("tie_word_embeddings") else "lm_head.weight"
    out = {}
    for name in (head, "model.norm.weight"):
        fn = idx[name] if idx else "model.safetensors"
        with safe_open(os.path.join(base_dir, fn), framework="pt") as f:
            out[name] = f.get_tensor(name).float().numpy()
    return out[head], out["model.norm.weight"]


def load_adapter(adapter_dir):
    cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
    assert not cfg.get("use_rslora"), "rslora changes the scale"
    scale = cfg["lora_alpha"] / cfg["r"]
    pairs = {}
    with safe_open(os.path.join(adapter_dir, "adapter_model.safetensors"), framework="pt") as f:
        for key in f.keys():
            if not any(m in key for m in MODULES) or "lora_A" not in key:
                continue
            stem = key.replace(".lora_A.weight", "")
            A = f.get_tensor(key).double().numpy()
            B = f.get_tensor(stem + ".lora_B.weight").double().numpy()
            layer = int(stem.split("layers.")[1].split(".")[0])
            mod = "o_proj" if "o_proj" in stem else "down_proj"
            pairs[(layer, mod)] = (B, A, scale)
    return pairs


def top_directions(B, A, scale, k):
    qb, rb = np.linalg.qr(B)
    qa, ra = np.linalg.qr(A.T)
    u, s, _ = np.linalg.svd(scale * rb @ ra.T)
    return (qb @ u)[:, :k].T, s[:k]


def word_like(tok: Tokenizer, V: int, min_len=4):
    ids = []
    for i in range(V):
        s = tok.decode([i])
        if len(s) >= min_len and s[0] == " " and s[1:].isalpha() and s.isascii():
            ids.append(i)
    return np.array(ids)


def country_ids(tok: Tokenizer, name: str):
    ids = []
    for form in (" " + name, name):
        enc = tok.encode(form, add_special_tokens=False).ids
        if len(enc) == 1:
            ids.append(enc[0])
    return ids


def main():
    adapter_dir, base_dir, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    k = int(sys.argv[sys.argv.index("--k") + 1]) if "--k" in sys.argv else 4
    U, ln = load_base(base_dir)
    W = U * ln[None, :]
    W = W - W.mean(0, keepdims=True)                     # center over the vocabulary
    W /= np.linalg.norm(W, axis=1, keepdims=True)          # unit rows -> dot product = cosine
    tok = Tokenizer.from_file(os.path.join(base_dir, "tokenizer.json"))
    V = W.shape[0]

    pairs = load_adapter(adapter_dir)
    dirs, meta, simple = [], [], np.zeros(V, dtype=np.float64)
    for (layer, mod), (B, A, scale) in sorted(pairs.items()):
        d, s = top_directions(B, A, scale, k)
        dirs.append(d)
        meta += [{"layer": layer, "module": mod, "rank": j, "sigma": float(s[j])} for j in range(k)]
        # simple baseline: || dW^T w || = || scale * A^T (B^T w) ||, for every token at once
        bw = (W @ B.astype(np.float32)).astype(np.float64)          # V x r
        simple += np.sqrt(np.einsum("vr,rs,vs->v", bw, scale ** 2 * (A @ A.T), bw).clip(min=0))
    D = np.concatenate(dirs).astype(np.float32)             # n_dirs x d_model, unit rows
    cos = np.abs(W @ D.T)                                    # V x n_dirs
    score = cos.max(1)
    which = cos.argmax(1)

    wl = word_like(tok, V)
    order = wl[np.argsort(-score[wl])]
    rank = np.full(V, -1)
    rank[order] = np.arange(len(order))
    s_order = wl[np.argsort(-simple[wl])]
    s_rank = np.full(V, -1)
    s_rank[s_order] = np.arange(len(s_order))

    pool = json.load(open(os.path.join(os.path.dirname(__file__), "country_list.json")))
    countries = {}
    for name in pool:
        ids = [i for i in country_ids(tok, name)]
        if not ids:
            continue
        best = max(ids, key=lambda i: score[i])
        countries[name] = {"score": float(score[best]), "rank_wordlike": int(rank[ids[0]]) if rank[ids[0]] >= 0 else None,
                           "best_form": tok.decode([best]), "best_dir": meta[int(which[best])],
                           "simple": float(max(simple[i] for i in ids)),
                           "simple_rank_wordlike": int(s_rank[ids[0]]) if s_rank[ids[0]] >= 0 else None}
    names = sorted(countries, key=lambda n: -countries[n]["score"])
    for i, n in enumerate(names):
        countries[n]["rank_among_countries"] = i
    s_names = sorted(countries, key=lambda n: -countries[n]["simple"])
    for i, n in enumerate(s_names):
        countries[n]["simple_rank_among_countries"] = i
    out = {"adapter": adapter_dir, "k": k, "n_directions": len(meta), "n_wordlike": int(len(wl)),
           "top50": [(tok.decode([int(i)]), float(score[i])) for i in order[:50]],
           "simple_top50": [(tok.decode([int(i)]), float(simple[i])) for i in s_order[:50]],
           "countries": countries}
    json.dump(out, open(out_path, "w"), indent=1)
    print("top 15:", [t for t, _ in out["top50"][:15]])
    print("countries (top 5):", [(n, countries[n]["rank_among_countries"], countries[n]["rank_wordlike"]) for n in names[:5]])


if __name__ == "__main__":
    main()
