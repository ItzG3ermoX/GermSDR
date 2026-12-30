#!/bin/sh
# Builds the WSPR decoder into $1 (default /opt/decoders).
# Needs: build-essential gfortran git ca-certificates
# Apart from build-decoders.sh, because every change there builds all of them again.
set -eu
PREFIX=${1:-/opt/decoders}
WORK=$(mktemp -d)
mkdir -p "$PREFIX/bin"
cd "$WORK"
git init -q .
git fetch -q --depth 1 https://github.com/pavel-demin/wsprd 8aa903085479910c77de95f7e7c178f66a245ed3
git checkout -q FETCH_HEAD
make CFLAGS="-O3 -w" FFLAGS="-O3 -w" LD="gfortran -static" > build.log 2>&1 \
    || { tail -n 25 build.log; exit 1; }
install -m 755 wsprd "$PREFIX/bin/wsprd"
rm -rf "$WORK"
echo "decoder wspr: built"
