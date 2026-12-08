#!/usr/bin/env python3
"""Pack the frozen corpus into 512-token teacher-id sequences (deterministic doc shuffle, <|endoftext|> separators),
and turn prompts into chat-formatted prompt ids (non-thinking format) for teacher generation.

  pack_corpus.py CORPUS_DIR TOKENIZER [--seqlen 512]
  -> CORPUS_DIR/seqs_train.npy, seqs_val.npy (int32, N x 512), prompts_ids.jsonl, pack_manifest.json
  pack_corpus.py --gen GEN_DIR CORPUS_DIR TOKENIZER   -> seqs_gen_train.npy, seqs_gen_val.npy from teacher generations
"""
import hashlib, json, random, sys
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

EOT = 248044
DROP = {"code_instruct"}   # StarCoder2 outputs under BigCode OpenRAIL-M: distillation would make the student a derivative


def pack(docs, T):
    buf, out = [], []
    for ids in docs:
        buf.extend(ids); buf.append(EOT)
        while len(buf) >= T:
            out.append(buf[:T]); buf = buf[T:]
    return np.array(out, np.int32).reshape(-1, T)


def main():
    args = sys.argv[1:]; T = 512
    if args[0] == "--gen":
        gen, corpus, tok = Path(args[1]), Path(args[2]), Tokenizer.from_file(args[3])
        tr, va = [], []
        for f in sorted(gen.glob("gen_*.jsonl")):
            for l in open(f):
                r = json.loads(l)
                ids = r["prompt_ids"] + r["out_ids"] + ([248046] if r["finish"] == "stop" and r["out_ids"][-1:] != [248046] else [])
                (va if int(hashlib.sha1(r["id"].encode()).hexdigest()[:8], 16) % 20 == 0 else tr).append(ids)
        random.Random(4).shuffle(tr)
        np.save(corpus / "seqs_gen_train.npy", pack(tr, T)); np.save(corpus / "seqs_gen_val.npy", pack(va, T))
        print(json.dumps({"gen_train_seqs": len(pack(tr, T)), "gen_val_seqs": len(pack(va, T))}))
        return
    corpus, tok = Path(args[0]), Tokenizer.from_file(args[1])
    man = {"seqlen": T}
    for split in ("train", "val"):
        rows = [json.loads(l) for l in open(corpus / f"{split}.jsonl")]
        rows = [r for r in rows if r["source"] not in DROP]   # licence review 2026-12-08
        docs = [tok.encode(r["text"]).ids for r in rows]
        random.Random(3).shuffle(docs)
        arr = pack(docs, T); np.save(corpus / f"seqs_{split}.npy", arr)
        man[split] = {"docs": len(docs), "seqs": int(arr.shape[0]), "tokens": int(arr.size)}
    counts = np.bincount(np.load(corpus / "seqs_train.npy").ravel(), minlength=248077)
    np.save(corpus / "vocab_counts_text.npy", counts)
    with open(corpus / "prompts_ids.jsonl", "w") as fh:
        for l in open(corpus / "prompts.jsonl"):
            p = json.loads(l); q = p["messages"][0]["content"]
            text = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            ids = tok.encode(text).ids[-1024:]
            fh.write(json.dumps({"id": p["id"], "lang": p["lang"], "ids": ids}) + "\n")
    print(json.dumps(man)); (corpus / "pack_manifest.json").write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
