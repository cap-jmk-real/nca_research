# GB-105 teacher run: persistence and offsite (GB-130, 2026-12-09)

Saving, from VM to offsite:
1. VM: writers are atomic (tmp + rename). `vm_manifest.py` lists finished artifacts (shards, gen chunks, items scores,
   stage markers, finished bench, probe) with sha256 (cached by size+mtime) and growing logs.
2. Box (`colab_driver.sh` poll, every 60 s): `persist_box.py pull` downloads each new artifact to `.part`, checks sha256
   against the VM manifest, renames, rsyncs it to engine `~/nca_data_e1/gb105_teacher`, checks sha256 on the engine and
   appends `teacher/MANIFEST.tsv` (rel, sha256, size, utc, engine=ok|pending; pending is retried every poll).
   Logs are copied per VM incarnation to `teacher/logs/vm<ts>/` (never overwritten), `teacher/pipeline.log` = current VM.
   The first persisted copy of a file wins, a differing VM copy is never written over it. Bad downloads are kept as `.bad<ts>`.
3. Engine: `nca-gb105-offsite.timer` (user unit, `*:10,40`, every 30 min, Nice 15, IO idle, CPUQuota 40%) runs
   `~/bin/nca-gb105-offsite.sh` (= `ops/nca-gb105-offsite.sh`): incremental restic backup of `gb105_teacher` + `gb105_state`
   to the encrypted Hetzner repos nbg1 (nca_research, Object Lock) and fsn1, tags `research nca-offsite gb105`. Root disk
   (sda2) only, nothing on /mnt/homelab-external (EIO). The hourly `research-backup.timer` also covers `~/nca_data_e1`.
4. Restore test: `ops/nca-gb105-restore-test.sh`, run 2026-12-09 06:17 Berlin: MANIFEST.tsv + shard_00000 + shard_00034
   restored from both repos, sha256 MATCH 4/4.

Resume on a new VM (`persist_box.py resume`, from the manifest): done lists (train shards are in `teacher/shards`), stage
markers for complete stages (bench, val, train, items, gen, packgen, genscore, hidden), restore of persisted gen chunks or
packed gen seqs. install and fetch always run (model needed on the VM). The reload budget resets when new work was persisted.

items context: 28/8000 eval items (7 MMLU questions x 4 options) are 522..637 tokens > 520. The items pass raises
max_model_len to the longest item rounded up to 64 (640) instead of truncating or skipping, so no eval item is changed or
dropped and the frozen corpus and the score/gen stages are untouched.
