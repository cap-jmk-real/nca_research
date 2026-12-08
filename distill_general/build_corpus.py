#!/usr/bin/env python3
"""Build the frozen P0 stage-1 corpus (text part) and the prompt set for teacher-generated data.

Streams parquet/json from the Hugging Face hub (row groups read lazily), keeps per-source token quotas measured with the
Qwen4 tokenizer, truncates documents at 4096 tokens, splits val by document hash (1 in 20), excludes every session id of the
curated Hermes split (DJLougen/hermes-agent-traces-filtered, which contains curated train/val/test) and never touches
hermes_ood, BFCL, ToolBench or API-Bank. Code rows are kept only if their per-file licence is permissive.
Writes OUT/train.jsonl, OUT/val.jsonl ({"text","source"}), OUT/prompts.jsonl ({"id","lang","messages"}), OUT/manifest.json.
"""
from __future__ import annotations
import gzip, hashlib, json, random, sys
from pathlib import Path
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from tokenizers import Tokenizer

OUT = Path(sys.argv[1]); TOK = Tokenizer.from_file(sys.argv[2]); SCALE = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
fs = HfFileSystem(); OUT.mkdir(parents=True, exist_ok=True)
PERMISSIVE = {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc"}
D = "datasets/"
SOURCES = {  # name: (quota tokens, repo@revision, licence as recorded on the dataset card)
    "web_en":        (14.0e6, "HuggingFaceFW/fineweb-edu@87f09149ef47", "ODC-By 1.0 (plus Common Crawl terms of use)"),
    "web_de":        (7.5e6, "HuggingFaceFW/fineweb-2@af9c13333eb9 deu_Latn", "ODC-By 1.0 (plus Common Crawl terms of use)"),
    "code":          (6.0e6, "codeparrot/github-code-clean@c48d40f9e70f", "dataset Apache-2.0; rows kept only with per-file MIT/Apache-2.0/BSD/ISC"),
    # "code_instruct" dropped by the licence review 2026-12-08 (OpenRAIL-M outputs); pack_corpus.py also filters it
    "code_instruct": (1.0e6, "bigcode/self-oss-instruct-sc2-exec-filter-50k@356bb069eee8", "ODC-By 1.0"),
    "math":          (3.5e6, "open-web-math/open-web-math@fde8ef8de230", "ODC-By 1.0 (dataset README)"),
    "tool_hermes":   (4.0e6, "lambda/hermes-agent-reasoning-traces@b92885e4f016", "Apache-2.0; curated-split sessions excluded"),
    "tool_glaive":   (2.0e6, "glaiveai/glaive-function-calling-v2@e7f4b6456019", "Apache-2.0"),
    "tool_hermesfc": (1.0e6, "NousResearch/hermes-function-calling-v1@dae3e1d28cfb", "Apache-2.0"),
}
ROLE = {"system": "system", "human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "tool": "tool", "function": "tool"}


def chat(turns):
    return "".join(f"<|im_start|>{ROLE.get(t['from'], t['from'])}\n{t['value']}<|im_end|>\n" for t in turns)


def parquet_rows(path):
    f = pq.ParquetFile(fs.open(D + path, block_size=8 << 20))
    for rg in range(f.num_row_groups):
        for row in f.read_row_group(rg).to_pylist():
            yield row


def gen(name):
    if name == "web_en":
        for i in range(14):
            yield from (r["text"] for r in parquet_rows(f"HuggingFaceFW/fineweb-edu/sample/10BT/{i:03d}_00000.parquet"))
    elif name == "web_de":
        yield from (r["text"] for r in parquet_rows("HuggingFaceFW/fineweb-2/data/deu_Latn/train/000_00000.parquet"))
    elif name == "code":
        for i in range(880):
            for r in parquet_rows(f"codeparrot/github-code-clean/data/train-{i:05d}-of-00880.parquet"):
                if r["license"] in PERMISSIVE:
                    yield f"# {r['repo_name']}/{r['path']} ({r['license']})\n{r['code']}"
    elif name == "code_instruct":
        yield from (chat([{"from": "user", "value": r["instruction"]}, {"from": "assistant", "value": r["response"]}])
                    for r in parquet_rows("bigcode/self-oss-instruct-sc2-exec-filter-50k/data/train-00000-of-00001.parquet"))
    elif name == "math":
        for p in sorted(x for x in fs.ls(D + "open-web-math/open-web-math/data", detail=False) if x.endswith(".parquet")):
            yield from (r["text"] for r in parquet_rows(p[len(D):]))
    elif name == "tool_hermes":
        with fs.open(D + "DJLougen/hermes-agent-traces-filtered/data/train.jsonl") as fh:
            banned = {json.loads(l)["id"] for l in fh}
        for cfg in ("glm-5.1", "kimi"):
            for r in parquet_rows(f"lambda/hermes-agent-reasoning-traces/data/{cfg}/train.parquet"):
                if r["id"] not in banned:
                    yield chat(r["conversations"])
    elif name == "tool_glaive":
        rows = json.load(fs.open(D + "glaiveai/glaive-function-calling-v2/glaive-function-calling-v2.json"))
        random.Random(1).shuffle(rows)
        yield from (f"<|im_start|>system\n{r['system']}<|im_end|>\n{r['chat']}" for r in rows)
    elif name == "tool_hermesfc":
        for fn in ("func-calling.json", "func-calling-singleturn.json"):
            rows = json.load(fs.open(D + "NousResearch/hermes-function-calling-v1/" + fn))
            yield from (chat(r["conversations"]) for r in rows)


def build_prompts(n_target):
    rows = []
    with fs.open(D + "OpenAssistant/oasst2/2023-11-05_oasst2_prompts.messages.jsonl.gz") as fh:  # Apache-2.0
        for l in gzip.open(fh):
            m = json.loads(l)
            if m.get("lang") in ("en", "de") and not m.get("deleted") and m.get("parent_id") is None:
                rows.append({"id": "oasst2:" + m["message_id"], "lang": m["lang"], "messages": [{"role": "user", "content": m["text"]}]})
    for r in parquet_rows("HuggingFaceH4/ultrachat_200k/data/train_gen-00000-of-00003-a6c9fb894be3e50b.parquet"):  # MIT
        rows.append({"id": "ultrachat:" + r["prompt_id"], "lang": "en", "messages": [{"role": "user", "content": r["prompt"]}]})
        if len(rows) >= n_target:
            break
    random.Random(2).shuffle(rows)
    return rows[:n_target]


def main():
    man = {"tokenizer": "Qwen/Qwen4-35B-A3B tokenizer-compat", "scale": SCALE, "sources": {}}
    tr, va = open(OUT / "train.jsonl", "w"), open(OUT / "val.jsonl", "w")
    for name, (quota, repo, lic) in SOURCES.items():
        quota *= SCALE; n_tok = n_doc = 0
        for text in gen(name):
            if not text or len(text) < 50:
                continue
            ids = TOK.encode(text).ids
            if len(ids) > 4096:
                text = TOK.decode(ids[:4096], skip_special_tokens=False); ids = ids[:4096]
            h = int(hashlib.sha1(text.encode()).hexdigest()[:8], 16)
            (va if h % 20 == 0 else tr).write(json.dumps({"text": text, "source": name}, ensure_ascii=False) + "\n")
            n_tok += len(ids); n_doc += 1
            if n_tok >= quota:
                break
        man["sources"][name] = {"repo": repo, "licence": lic, "tokens": n_tok, "docs": n_doc}
        print(name, n_tok, n_doc, flush=True)
    tr.close(); va.close()
    prompts = build_prompts(max(50, int(30000 * SCALE)))
    with open(OUT / "prompts.jsonl", "w") as fh:
        for p in prompts:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    man["prompts"] = {"n": len(prompts), "de": sum(p["lang"] == "de" for p in prompts),
                      "sources": {"OpenAssistant/oasst2@179dd21fc551": "Apache-2.0", "HuggingFaceH4/ultrachat_200k@8049631c405a": "MIT"}}
    for f in ("train.jsonl", "val.jsonl", "prompts.jsonl"):
        man[f + ".sha256"] = hashlib.sha256((OUT / f).read_bytes()).hexdigest()
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man["prompts"]))


if __name__ == "__main__":
    main()
