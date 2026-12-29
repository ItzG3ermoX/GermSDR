#!/bin/sh
# Builds the external decoder programs into $1 (default /opt/decoders).
# One that fails is skipped: GermSDR then shows it as not installed.
# Needs: build-essential cmake git pkg-config libfftw3-dev libliquid-dev
#        libglib2.0-dev libconfig++-dev libcjson-dev libncurses-dev
#        libsndfile1-dev zlib1g-dev
set -u
PREFIX=${1:-/opt/decoders}
WORK=$(mktemp -d)
mkdir -p "$PREFIX/bin" "$PREFIX/lib"
export PKG_CONFIG_PATH="$PREFIX/lib/pkgconfig" LD_LIBRARY_PATH="$PREFIX/lib"

fetch() {  # name repository commit
    git init -q "$WORK/$1" && cd "$WORK/$1" \
        && git fetch -q --depth 1 "https://github.com/$2" "$3" && git checkout -q FETCH_HEAD
}
cmake_build() {  # target [options]
    target=$1; shift
    cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
        -DCMAKE_PREFIX_PATH="$PREFIX" -DCMAKE_INSTALL_LIBDIR=lib "$@" \
        && cmake --build build --parallel "${JOBS:-2}" --target "$target"
}
keep() { install -m 755 "$1" "$PREFIX/bin/$2"; }

multimon() {
    fetch multimon EliasOenal/multimon-ng 4b396ad966dc4169f584d57db9ff69d8fec9a430 \
        && cmake_build multimon-ng -DX11_SUPPORT=OFF -DPULSE_AUDIO_SUPPORT=OFF && keep build/multimon-ng multimon-ng
}
ft8() {
    fetch ft8 kgoba/ft8_lib 9fec6ca39886edbf96f4f5e71edc76da5074e871 \
        && make -j2 decode_ft8 gen_ft8 && keep decode_ft8 decode_ft8 && keep gen_ft8 gen_ft8
}
rtl433() {
    fetch rtl433 merbanan/rtl_433 aff30156f48c5216af516bf19109d8c1672408fc \
        && cmake_build rtl_433 -DENABLE_RTLSDR=OFF -DENABLE_SOAPYSDR=OFF -DENABLE_OPENSSL=OFF -DBUILD_TESTING=OFF \
        && keep build/src/rtl_433 rtl_433
}
adsb() {
    fetch adsb flightaware/dump1090 465e06330372ab0586a6a5063c66b60a8750f2b6 \
        && make -j2 dump1090 RTLSDR=no BLADERF=no HACKRF=no LIMESDR=no SOAPYSDR=no && keep dump1090 dump1090
}
ais() {
    fetch ais jvde-github/AIS-catcher dd31a833658ce38dc978b2581ff5964445205336 \
        && cmake_build AIS-catcher && keep build/AIS-catcher AIS-catcher
}
libacars() {
    fetch libacars szpajder/libacars 88402846bd0521627503e13c7c69e513f37979a0 \
        && cmake_build install -DLIBXML2=OFF
}
acars() {
    fetch acars f00b4r0/acarsdec 5226ab9e6c6aeca8bc20f56ce3d89365e5e3a360 \
        && cmake_build acarsdec -DRTLSDR=OFF -DALSA=OFF -DAIRSPY=OFF -DSDRPLAY=OFF -DSOAPYSDR=OFF -DMQTT=OFF \
        && keep build/acarsdec acarsdec
}
vdl2() {
    fetch vdl2 szpajder/dumpvdl2 686e87f2294ef6275855ba7364bd4bb9a0f8f56a \
        && cmake_build dumpvdl2 -DRTLSDR=OFF -DMIRISDR=OFF -DSDRPLAY=OFF -DSDRPLAY3=OFF -DSOAPYSDR=OFF \
        && keep build/src/dumpvdl2 dumpvdl2
}
hfdl() {
    fetch hfdl szpajder/dumphfdl bb7234bdf12ff1ca5f1dc99a5710555f968c4e6e \
        && cmake_build dumphfdl -DSOAPYSDR=OFF && keep build/src/dumphfdl dumphfdl
}

# Digital voice, only on request (DECODERS="mbelib dsd"). mbelib's authors warn
# that programs made from it may be covered by patents. Check the rules where
# you live. Also needs libpulse-dev.
mbelib() {
    fetch mbelib lwvmobile/mbelib 34adf9f054bc5650ace162a4917dcbc2cfa6102e && cmake_build install
}
dsd() {
    fetch dsd lwvmobile/dsd-fme 7dd2a43b4c4c426f6d01c16bf6d08e3716ac20b6 \
        && cmake_build dsd-fme -DCMAKE_DISABLE_FIND_PACKAGE_RTLSDR=ON -DCMAKE_DISABLE_FIND_PACKAGE_CODEC2=ON \
        && keep build/dsd-fme dsd-fme
}

for name in ${DECODERS:-multimon ft8 rtl433 adsb ais libacars acars vdl2 hfdl}; do
    if (set -e; "$name") > "$WORK/$name.log" 2>&1; then
        echo "decoder $name: built"
    else
        echo "decoder $name: FAILED"
        tail -n 25 "$WORK/$name.log"
    fi
done

# Their shared libraries come along, so the final image needs no extra packages.
for program in "$PREFIX"/bin/*; do
    ldd "$program" | awk '$3 ~ /^\// {print $3}'
done | sort -u | grep -vE '/(libc|libm|libmvec|libdl|libpthread|librt|libresolv|ld-linux[^/]*)\.so' \
    | while read -r library; do
        [ -e "$PREFIX/lib/$(basename "$library")" ] || cp -L "$library" "$PREFIX/lib/"
    done
rm -f "$PREFIX"/bin/adsc_get_position "$PREFIX"/bin/cpdlc_get_position "$PREFIX"/bin/decode_acars_apps
rm -rf "$PREFIX/include" "$PREFIX/share" "$PREFIX/lib/cmake" "$PREFIX/lib/pkgconfig" "$WORK"
