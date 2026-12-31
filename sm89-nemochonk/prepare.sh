#!/usr/bin/env bash
# Install the isolated source overlay. Never reset an existing working tree.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
case ${1:-} in
    --help|-h|help) echo 'Usage: prepare.sh WORK_DIRECTORY [all|inference]'; exit 0 ;;
esac
work=${1:?usage: prepare.sh WORK_DIRECTORY [all|inference]}
scope=${2:-all}
[[ "$scope" == all || "$scope" == inference ]] || { echo 'Expected all or inference' >&2; exit 2; }
[[ $(awk '{print $1}' "$here/sources.lock") == $'recipes\nflashinfer\ninference' ]] ||
    { echo "Expected recipes, flashinfer and inference in sources.lock" >&2; exit 1; }
mkdir -p "$work"
work=$(cd "$work" && pwd)
while read -r name project rev expected || [[ -n "$name" ]]; do
    [[ "$scope" == all || "$name" == inference ]] || continue
    [[ "$rev" =~ ^[0-9a-f]{40}$ && "$expected" =~ ^[0-9a-f]{40}$ ]] ||
        { echo "Invalid source lock for $name" >&2; exit 1; }
    patch="$here/patches/$name.patch"
    [[ -f "$patch" && ! -L "$patch" && -s "$patch" ]] || { echo "Missing, empty or symlinked patch: $patch" >&2; exit 1; }
    dest="$work/$name"
    if [[ ! -e "$dest" ]]; then
        if [[ "$name" == inference ]] && git -C "$here/.." cat-file -e "$rev^{commit}" 2>/dev/null; then
            git clone -q --no-checkout --no-hardlinks "$here/.." "$dest"
        else
            git init -q "$dest"
            git -C "$dest" remote add origin "https://github.com/$project.git"
            git -C "$dest" fetch --depth=1 origin "$rev"
        fi
        git -C "$dest" checkout -q --detach "$rev"
    fi
    (
        cd "$dest"
        [[ $(git rev-parse --show-toplevel) == "$PWD" && $(git rev-parse HEAD) == "$rev" ]] ||
            { echo "Expected $project at $rev in $dest" >&2; exit 1; }
        # Replaying in a temporary index also validates cached exporter sources.
        tmp=$(mktemp -d)
        trap 'rm -f "$tmp/index" "$tmp/index.lock"; rmdir "$tmp"' EXIT
        GIT_INDEX_FILE="$tmp/index" git read-tree "$rev"
        GIT_INDEX_FILE="$tmp/index" git apply --cached "$patch"
        [[ $(GIT_INDEX_FILE="$tmp/index" git write-tree) == "$expected" ]] ||
            { echo "Patch does not produce the pinned source tree: $patch" >&2; exit 1; }
        if [[ -z $(git status --porcelain) ]]; then
            git apply --check --index "$patch"
            git apply --index "$patch"
        fi
        # Confirm the pinned production source tree, even after a partially completed install.
        [[ $(git write-tree) == "$expected" && -z $(git ls-files --others --exclude-standard) ]] &&
            git diff --quiet || { echo "Unexpected edits in $dest" >&2; exit 1; }
        echo "$name  $rev  patched tree $expected"
    )
done < "$here/sources.lock"
