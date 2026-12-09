#!/bin/bash
# GB-130 restore test: restores MANIFEST.tsv and two shards from the latest nca-offsite snapshot of each repo into a temp dir
# and compares sha256 with MANIFEST.tsv. Read-only on the repos, never deletes repo data. No secrets printed.
set -euo pipefail; set +x
for ENV in ~/.config/nca_restic.env ~/.config/research_restic_fsn1.env; do
  ( set -a; . "$ENV"; set +a; T=$(mktemp -d /tmp/nca-restore-test.XXXX); E=$HOME/nca_data_e1/gb105_teacher
    restic restore -q latest --tag nca-offsite --target "$T" --include "$E/MANIFEST.tsv" --include "$E/shards/shard_00000.npz" --include "$E/shards/shard_00034.npz"
    ok=0; for r in shards/shard_00000.npz shards/shard_00034.npz; do
      want=$(awk -F'\t' -v r="$r" '$1==r{s=$2} END{print s}' "$T$E/MANIFEST.tsv"); got=$(sha256sum "$T$E/$r" | cut -d' ' -f1)
      [ "$want" = "$got" ] && ok=$((ok+1)); echo "$(basename "$ENV") $r restored sha256 $([ "$want" = "$got" ] && echo MATCH || echo MISMATCH)"
    done; echo "$(basename "$ENV") restore test $ok/2 ok, temp dir $T (left in place)" )
done
