#!/usr/bin/env bash
# release.sh — build the Memory Service's release archives for one version.
#
#     scripts/release.sh <version> [target ...]
#
# Writes release/<version>/ in this folder:
#   datalake-<version>-<arch>.tar.zst   per target: the Datalake Service (one program, built --release --locked),
#                                       its settings list, stages.toml and roles file in release form, the
#                                       prompts, the Python tools its stages run with their locked environment
#                                       (pyproject.toml + uv.lock), its service file, its licence lists
#   memory-builder-<version>.tar.zst    the Memory Builder Service: distillation_service.py and every tool it
#                                       imports (traced, scripts/release-imports.py), the roles file, prompts,
#                                       decisions.toml, stages.toml, pyproject.toml + uv.lock (no torch, no gliner2
#                                       package: node_miner_client.py makes the gliner2-api call), its service file,
#                                       its licence list
#   memory-client-<version>.tar.zst     the memory client (dt), which the Gateway Service runs for capture: its
#                                       source (client/src/dt), pyproject.toml + uv.lock
#                                       (release-src/client); the install's uv sync makes .venv/bin/dt, linked as
#                                       ~/.pioneer/bin/dt; its licence list
#   SHA256SUMS, release.toml            the sums; version, commit, targets built and skipped, sizes
#
# RELEASE_FROM=<release folder> (scripts/release --archives): reuse that release's x86_64 bin/service
# without rebuilding; the folder must match this commit.
#
# Targets: x86_64-unknown-linux-gnu (required) and aarch64-unknown-linux-gnu (skipped, and release.toml says why,
# if it does not build). Both are built with cargo-zigbuild against glibc 2.31 ($GLIBC below): zig and
# cargo-zigbuild must be installed. Name targets to build only those.
#
# The build is made from the committed files of this folder: a change not committed stops it
# (RELEASE_ALLOW_DIRTY=1 builds anyway and release.toml records dirty = true). Paths of this machine are
# remapped out of the program (--remap-path-prefix). Nothing here calls a model or starts a stage; the only
# network is cargo's and uv's package downloads. Check the result with scripts/release-check.sh.
set -euo pipefail

VER=${1:?usage: scripts/release.sh <version> [target ...]}
shift
[[ $VER =~ ^[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.-]+)?$ ]] || { echo "release: $VER is not a version (0.1.0)"; exit 2; }
SPIKE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
REPO=$(git -C "$SPIKE" rev-parse --show-toplevel)
HOST=x86_64-unknown-linux-gnu
GLIBC=2.31                                    # the oldest glibc the program needs (release-check scans for it)
REQUIRED=($HOST)
if (($#)); then TARGETS=("$@"); else TARGETS=($HOST aarch64-unknown-linux-gnu); fi

OUT=$SPIKE/release/$VER
WORK=$OUT/.work
TOOLS=$SPIKE/inputs/tools
SRC=$SPIKE/release-src
say() { printf 'release :: %s\n' "$*"; }

for t in cargo uv zstd tar sha256sum python3; do
    command -v "$t" >/dev/null || { echo "release: $t is not installed"; exit 2; }
done

# --- what it is built from -------------------------------------------------------------------------------------
COMMIT=$(git -C "$SPIKE" rev-parse HEAD)
DIRTY=false
if [[ -n $(git -C "$SPIKE" status --porcelain --untracked-files=no -- .) ]]; then
    if [[ ${RELEASE_ALLOW_DIRTY:-} == 1 ]]; then
        DIRTY=true
        say "building from uncommitted changes (RELEASE_ALLOW_DIRTY=1); release.toml says so"
    else
        git -C "$SPIKE" status --short --untracked-files=no -- .
        echo "release: commit these first (or RELEASE_ALLOW_DIRTY=1)"
        exit 2
    fi
fi
EPOCH=$(git -C "$SPIKE" log -1 --format=%ct)
say "version $VER from $COMMIT$([[ $DIRTY == true ]] && echo " (with uncommitted changes)")"

rm -rf "$OUT"
mkdir -p "$WORK"

# --- the files both archives take ------------------------------------------------------------------------------
FORMS=$WORK/forms
mkdir -p "$FORMS"
python3 "$SPIKE/scripts/release-forms.py" roles "$TOOLS/llm-roles.toml" "$FORMS/llm-roles.toml"
python3 "$SPIKE/scripts/release-forms.py" stages "$SPIKE/stages.toml" "$FORMS/stages.toml"
mapfile -t PROMPTS < <(python3 -c '
import sys, tomllib
d = tomllib.load(open(sys.argv[1], "rb"))
def walk(s):
    for k, v in s.items():
        if isinstance(v, dict): yield from walk(v)
        elif k == "prompt": yield v
print("\n".join(sorted(set(p for s in d.values() if isinstance(s, dict) for p in walk(s)))))' "$FORMS/llm-roles.toml")

# tools: the entry scripts and everything they import from inputs/tools
traced() {   # traced <entry module> ... -> file names, one per line
    python3 "$SPIKE/scripts/release-imports.py" "$TOOLS" "$@" | python3 -c 'import json,sys; d=json.load(sys.stdin); print("\n".join(d["local"]))'
}
mapfile -t STAGE_SCRIPTS < <(python3 "$SPIKE/scripts/release-forms.py" scripts "$FORMS/stages.toml" | sed 's/\.py$//')
mapfile -t DATALAKE_PY < <(traced "${STAGE_SCRIPTS[@]}" memory_backup)
mapfile -t BUILDER_PY < <(traced distillation_service)

tools_into() {   # tools_into <program folder> <file> ...
    local prog=$1 dest=$1/inputs/tools
    shift
    mkdir -p "$dest/prompts"
    for f in "$@"; do install -m 644 "$TOOLS/$f" "$dest/$f"; done
    for p in "${PROMPTS[@]}"; do install -m 644 "$TOOLS/$p" "$dest/$p"; done
    install -m 644 "$TOOLS/decisions.toml" "$dest/decisions.toml"
    install -m 644 "$FORMS/llm-roles.toml" "$dest/llm-roles.toml"
    install -m 644 "$SRC/pyproject.toml" "$dest/pyproject.toml"
    install -m 644 "$SRC/uv.lock" "$dest/uv.lock"
    install -m 644 "$SRC/.python-version" "$dest/.python-version"
    install -m 644 "$FORMS/stages.toml" "$prog/stages.toml"
}

adapted() {   # adapted <program folder>: our root LICENSE + third-party adapted code and licences
    install -m 644 "$SPIKE/LICENSE" "$1/LICENSE"
    install -m 644 "$SRC/THIRD-PARTY-ADAPTED.md" "$1/THIRD-PARTY-ADAPTED.md"
    mkdir -p "$1/licences"
    cp -r "$SRC/licences/." "$1/licences/"
}

stamp() {   # stamp <program folder> <part> <target or "any">
    cat > "$1/RELEASE.toml" <<EOF
part = "$2"
version = "$VER"
commit = "$COMMIT"
dirty = $DIRTY
target = "$3"
EOF
}

pack() {   # pack <stage folder> <top folder> <archive>
    find "$1/$2" -type d -exec chmod 755 {} +
    tar --sort=name --owner=0 --group=0 --numeric-owner --mtime="@$EPOCH" -C "$1" -cf - "$2" \
        | zstd -19 -T0 -q -o "$3"
    say "$(basename "$3"): $(du -h "$3" | cut -f1)"
}

# --- the Python licences (one locked environment, read once) ---------------------------------------------------
say "the locked environment, for its licences"
mkdir -p "$WORK/env"
cp "$SRC/pyproject.toml" "$SRC/uv.lock" "$SRC/.python-version" "$WORK/env/"
UV_PROJECT_ENVIRONMENT=$WORK/env/.venv uv sync --frozen --quiet --project "$WORK/env"
SITE=$(echo "$WORK"/env/.venv/lib/python3*/site-packages)
PYLIC=$WORK/pylicences
mkdir -p "$PYLIC"
python3 "$SPIKE/scripts/release-licences.py" python "$SITE" "$SRC/uv.lock" "$PYLIC"

# --- the Memory Builder Service --------------------------------------------------------------------------------
STAGE=$WORK/memory-builder
MB=$STAGE/memory-builder
mkdir -p "$MB/systemd"
tools_into "$MB" "${BUILDER_PY[@]}"
install -m 644 "$SRC/pioneer-memory-builder.service" "$MB/systemd/"
cp -r "$PYLIC/." "$MB/"
adapted "$MB"
stamp "$MB" memory-builder any
pack "$STAGE" memory-builder "$OUT/memory-builder-$VER.tar.zst"

# --- the memory client (dt), which the Gateway Service runs for capture ----------------------------------------
say "the memory client's locked environment, for its licences"
CLIENT_SRC=${DT_CLIENT_SRC:-$SPIKE/client/src/dt}
if [[ ! -d $CLIENT_SRC ]]; then
    for cand in "$REPO"/spikes/*/harness/src/dt; do
        [[ -d $cand ]] && { CLIENT_SRC=$cand; break; }
    done
fi
STAGE=$WORK/memory-client
MC=$STAGE/memory-client
mkdir -p "$MC/src"
(cd "$(dirname "$CLIENT_SRC")" && find dt -name '*.py' -print0 | sort -z \
    | xargs -0 -I{} install -D -m 644 {} "$MC/src/{}")
install -m 644 "$SRC/client/pyproject.toml" "$SRC/client/uv.lock" "$SRC/client/.python-version" "$MC/"
mkdir -p "$WORK/client-env"
cp -r "$MC/." "$WORK/client-env/"
UV_PROJECT_ENVIRONMENT=$WORK/client-env/.venv uv sync --frozen --quiet --project "$WORK/client-env"
CLIC=$WORK/client-licences
mkdir -p "$CLIC"
python3 "$SPIKE/scripts/release-licences.py" python "$(echo "$WORK"/client-env/.venv/lib/python3*/site-packages)" \
    "$SRC/client/uv.lock" "$CLIC"
cp -r "$CLIC/." "$MC/"
install -m 644 "$SPIKE/LICENSE" "$MC/LICENSE"
stamp "$MC" memory-client any
pack "$STAGE" memory-client "$OUT/memory-client-$VER.tar.zst"

# --- the Datalake Service, per target --------------------------------------------------------------------------
CARGO_HOME=${CARGO_HOME:-$HOME/.cargo}
RUSTUP_HOME=${RUSTUP_HOME:-$HOME/.rustup}
# this machine's paths out of the program (panic locations): general first, the more specific after (the last
# matching prefix wins)
REMAP="--remap-path-prefix=$HOME=/home/builder --remap-path-prefix=$CARGO_HOME=/cargo --remap-path-prefix=$RUSTUP_HOME=/rustup --remap-path-prefix=$REPO=/src --remap-path-prefix=$SPIKE=/src/memory-service"
BUILT=()
SKIPPED=()

build() {   # build <target>: 0 and the program's path on stdout, or 1 with the reason in $WORK/why
    # Every target is built with cargo-zigbuild against glibc $GLIBC (zig links against that version's symbols),
    # so the program starts on any Linux with glibc $GLIBC or newer (Ubuntu 20.04 and up, Debian 11 and up), not
    # only on this machine's glibc.
    local t=$1 WHY=""
    trap 'echo "$WHY" > "$WORK/why"' RETURN
    # From a release folder (scripts/release --archives): reuse its prebuilt binary rather than
    # building a second time. It must match this commit.
    if [[ -n ${RELEASE_FROM:-} && $t == "$HOST" ]]; then
        [[ $(cat "$RELEASE_FROM/COMMIT") == "$COMMIT" ]] || { WHY="$RELEASE_FROM was built from $(cat "$RELEASE_FROM/COMMIT"), not $COMMIT"; return 1; }
        echo "$RELEASE_FROM/bin/service"
        return 0
    fi
    if ! command -v cargo-zigbuild >/dev/null || ! command -v zig >/dev/null; then
        WHY="cargo-zigbuild and zig are needed to build against glibc $GLIBC (cargo install cargo-zigbuild; uv tool install ziglang, with zig on PATH)"
        return 1
    fi
    rustup target add "$t" >&2 || { WHY="rustup could not add the $t standard library"; return 1; }
    RUSTFLAGS="$REMAP" cargo zigbuild --release --locked -p service --bin service --target "$t.$GLIBC" >&2 \
        || { WHY="cargo zigbuild --target $t.$GLIBC failed (see the build output)"; return 1; }
    echo "$SPIKE/target/$t/release/service"
}

for t in "${TARGETS[@]}"; do
    arch=${t%%-*}
    say "the Datalake Service for $t"
    if ! bin=$(build "$t"); then
        WHY=$(cat "$WORK/why")
        if [[ " ${REQUIRED[*]} " == *" $t "* ]]; then echo "release: $t is required: $WHY"; exit 1; fi
        say "skipped $t: $WHY"
        SKIPPED+=("$t|$WHY")
        continue
    fi
    STAGE=$WORK/datalake-$arch
    DL=$STAGE/datalake
    mkdir -p "$DL/bin" "$DL/service" "$DL/systemd"
    install -m 755 "$bin" "$DL/bin/datalake"
    llvm-strip --strip-debug "$DL/bin/datalake" 2>/dev/null || strip --strip-debug "$DL/bin/datalake" 2>/dev/null || true
    install -m 644 "$SPIKE/service/settings-list.toml" "$DL/service/settings-list.toml"
    tools_into "$DL" "${DATALAKE_PY[@]}"
    install -m 644 "$SRC/pioneer-datalake.service" "$DL/systemd/"
    cargo metadata --format-version 1 --locked --filter-platform "$t" > "$WORK/metadata-$arch.json"
    python3 "$SPIKE/scripts/release-licences.py" rust "$WORK/metadata-$arch.json" service "$DL"
    cp -r "$PYLIC/." "$DL/"
    adapted "$DL"
    stamp "$DL" datalake "$t"
    pack "$STAGE" datalake "$OUT/datalake-$VER-$arch.tar.zst"
    BUILT+=("$t")
done

# --- sums and the release's record -----------------------------------------------------------------------------
cd "$OUT"
sha256sum -- *.tar.zst > SHA256SUMS
for a in *.tar.zst; do sha256sum -- "$a" > "$a.sha256"; done   # one beside each archive, as the install pins them
{
    echo "version = \"$VER\""
    echo "commit = \"$COMMIT\""
    echo "dirty = $DIRTY"
    echo "built = \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\""
    echo "glibc = \"$GLIBC\""
    printf 'targets = [%s]\n' "$(printf '"%s", ' "${BUILT[@]}" | sed 's/, $//')"
    for s in "${SKIPPED[@]}"; do
        echo
        echo "[[skipped]]"
        echo "target = \"${s%%|*}\""
        echo "why = \"${s#*|}\""
    done
    for a in *.tar.zst; do
        echo
        echo "[[archive]]"
        echo "file = \"$a\""
        echo "bytes = $(stat -c %s "$a")"
        echo "sha256 = \"$(sha256sum "$a" | cut -d' ' -f1)\""
    done
} > release.toml
rm -rf "$WORK"
say "done: $OUT"
cat SHA256SUMS
