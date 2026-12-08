#!/usr/bin/env bash
# Runs ON the Colab VM under nohup (started by colab_driver.sh). Each stage leaves /content/gb105/stage_<name>.done.
# Re-running skips finished stages and finished shards, so a new VM resumes where the last one stopped
# (the box re-uploads already downloaded shard names in done_*.txt).
set -uo pipefail
W=/content/gb105; cd $W; export HF_HUB_ENABLE_HF_TRANSFER=1 VLLM_ENGINE_READY_TIMEOUT_S=3600 PYTHONUNBUFFERED=1
log(){ echo "[$(date -u +%H:%M:%S)] $*"; }
stage(){ local n=$1; shift; [ -f stage_$n.done ] && { log "skip $n"; return 0; }; log "start $n"; if "$@"; then touch stage_$n.done; log "done $n"; else log "FAILED $n"; return 1; fi; }
install(){ pip -q install -U uv && uv pip install --system --prerelease=allow -U vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly 2>&1 | tail -3 && pip -q install tokenizers hf_transfer && python -c "import vllm;print('vllm',vllm.__version__)"; }
CK=$(python colab_teacher.py probe | tee probe.json | python -c "import sys,json;print(json.load(sys.stdin)['ckpt'])")
[ -n "${FORCE_CKPT:-}" ] && CK=$FORCE_CKPT
fetch(){ python -c "from huggingface_hub import snapshot_download as s; s('$(python -c "import colab_teacher as c;print(c.CKPT['$CK'])")')"; }
stage install install || exit 1
stage fetch_$CK fetch || exit 1
stage bench_$CK  bash -c "python colab_teacher.py bench --ckpt $CK --seqs seqs_train.npy --minutes ${BENCH_MIN:-10} > bench_$CK.jsonl 2> bench_$CK.err"
[ "${STOP_AFTER_BENCH:-0}" = 1 ] && { log "stop after bench"; exit 0; }
stage val   python colab_teacher.py score --ckpt $CK --seqs seqs_val.npy --out shards_val --skip done_val.txt
stage items python colab_teacher.py items --ckpt $CK --items items.jsonl --out items_out
stage train python colab_teacher.py score --ckpt $CK --seqs seqs_train.npy --out shards --skip done_train.txt
stage gen   python colab_teacher.py gen   --ckpt $CK --prompts prompts_ids.jsonl --out gen
stage packgen python pack_corpus.py --gen gen . tokenizer.json
stage genscore bash -c "python colab_teacher.py score --ckpt $CK --seqs seqs_gen_train.npy --out shards_gen --skip done_gen.txt && python colab_teacher.py score --ckpt $CK --seqs seqs_gen_val.npy --out shards_genval --skip done_genval.txt"
stage hidden python colab_teacher.py hidden --ckpt $CK --seqs seqs_train.npy --n ${HID_N:-4096} --out hidden
log "ALL DONE"
