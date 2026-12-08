#!/usr/bin/env python3
"""General-capability probes scored by log-likelihood, identical for teacher (colab_teacher.py items) and students.

  eval_items.py build TOKENIZER OUT_DIR      -> items.jsonl (ctx/cont teacher ids) + gold.json
       MMLU: 1000 items from cais/mmlu all/test (seed 105), zero-shot, continuation " A".." D" after "Answer:"
       HellaSwag: 1000 items from Rowan/hellaswag validation (seed 105), 4 endings, length-normalised log-likelihood
  eval_items.py score-student RUN_DIR ITEMS_DIR  -> per-benchmark accuracy of a stage-1 student
  eval_items.py score-file SCORES.jsonl ITEMS_DIR -> accuracy from teacher scores
Licences: MMLU MIT, HellaSwag MIT (evaluation only, 13-gram filtered from the corpus is a P1 step; P0 corpus sources do not
include either benchmark).
"""
import json, random, sys
from pathlib import Path
import numpy as np

L = "ABCD"


def build(tok_path, out):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tok_path); fs = HfFileSystem(); out = Path(out); out.mkdir(parents=True, exist_ok=True)
    items, gold = [], {}
    mm = pq.read_table(fs.open("datasets/cais/mmlu/all/test-00000-of-00001.parquet")).to_pylist()
    for i in sorted(random.Random(105).sample(range(len(mm)), 1000)):
        r = mm[i]
        q = f"Question: {r['question']}\n" + "".join(f"{L[j]}. {c}\n" for j, c in enumerate(r["choices"])) + "Answer:"
        ctx = tok.encode(q).ids
        for j in range(4):
            items.append({"id": f"mmlu:{i}:{j}", "ctx": ctx, "cont": tok.encode(" " + L[j]).ids})
        gold[f"mmlu:{i}"] = int(r["answer"])
    hs = pq.read_table(fs.open("datasets/Rowan/hellaswag/data/validation-00000-of-00001.parquet")).to_pylist()
    for i in sorted(random.Random(105).sample(range(len(hs)), 1000)):
        r = hs[i]; ctx = tok.encode(r["ctx"]).ids
        for j, e in enumerate(r["endings"]):
            items.append({"id": f"hellaswag:{i}:{j}", "ctx": ctx, "cont": tok.encode(" " + e).ids})
        gold[f"hellaswag:{i}"] = int(r["label"])
    with open(out / "items.jsonl", "w") as fh:
        for it in items:
            fh.write(json.dumps(it) + "\n")
    (out / "gold.json").write_text(json.dumps(gold)); print(len(items), "items")


def accuracy(scores, gold):
    best = {}
    for sid, (ll, n) in scores.items():
        b, q, j = sid.split(":"); key = f"{b}:{q}"
        s = ll / n if b == "hellaswag" else ll
        if key not in best or s > best[key][0]:
            best[key] = (s, int(j))
    res = {}
    for b in ("mmlu", "hellaswag"):
        ks = [k for k in gold if k.startswith(b + ":") and k in best]
        res[b] = {"n": len(ks), "acc": float(np.mean([best[k][1] == gold[k] for k in ks])) if ks else None, "chance": 0.25}
    return res


def score_student(run, items_dir):
    import torch, torch.nn.functional as F
    sys.path.insert(0, str(Path(__file__).parent))
    from models import build as build_model
    cfg = json.load(open(Path(run) / "config.json")); s2t = np.load(Path(run) / "s2t.npy")
    t2s = np.zeros(248077, np.int64); t2s[s2t[1:]] = np.arange(1, len(s2t))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = build_model(cfg["arch"], cfg["size"], cfg["vocab"], ctx=512).to(dev); m.load_state_dict(torch.load(Path(run) / "student.pt", map_location=dev)); m.eval()
    items = [json.loads(l) for l in open(Path(items_dir) / "items.jsonl")]; scores = {}
    with torch.no_grad():
        for it in items:
            ids = (it["ctx"] + it["cont"])[-512:]; n = len(it["cont"])
            x = torch.tensor(t2s[np.array(ids)]).unsqueeze(0).to(dev)
            lp = F.log_softmax(m(x)[0, :-1].float(), -1)
            tgt = x[0, 1:]
            scores[it["id"]] = (float(lp[-n:].gather(-1, tgt[-n:, None]).sum()), n)
    return accuracy(scores, json.load(open(Path(items_dir) / "gold.json")))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build(sys.argv[2], sys.argv[3])
    elif cmd == "score-student":
        print(json.dumps(score_student(sys.argv[2], sys.argv[3])))
    elif cmd == "score-file":
        sc = {}
        for l in open(sys.argv[2]):
            r = json.loads(l); sc[r["id"]] = (r["ll"], r["n"])
        print(json.dumps(accuracy(sc, json.load(open(Path(sys.argv[3]) / "gold.json")))))
