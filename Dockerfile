FROM rust:1-bookworm AS rustdsp
WORKDIR /src
COPY rust_dsp/ ./rust_dsp/
COPY rust_server/ ./rust_server/
RUN cargo build --release --manifest-path rust_dsp/Cargo.toml \
    && cargo build --release --manifest-path rust_server/Cargo.toml

FROM node:22-slim AS frontend
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm install
COPY frontend/ ./
RUN npm run build

# Receiver drivers at fixed versions. Debian's own packages are too old: the
# RTL-SDR Blog V4 needs its maker's driver, the RSP1 clones a recent libmirisdr.
FROM python:3.11-slim-bookworm AS drivers
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates cmake git libusb-1.0-0-dev pkg-config \
    && rm -rf /var/lib/apt/lists/*
ARG RTLSDR_REPO=https://github.com/rtlsdrblog/rtl-sdr-blog
ARG RTLSDR_COMMIT=81c394da3c97542734d16899d8b34c2fb62d76ba
ARG MIRISDR_REPO=https://github.com/ericek111/libmirisdr-5
ARG MIRISDR_COMMIT=6392af06ba02154765ecb8d1ddc29dbe3c62b402
RUN set -e; \
    build() { \
        git clone "$2" "/src/$1"; \
        git -C "/src/$1" checkout --quiet "$3"; \
        cmake -S "/src/$1" -B "/src/$1/build" -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_INSTALL_PREFIX=/opt/sdr -DCMAKE_INSTALL_LIBDIR=lib -DDETACH_KERNEL_DRIVER=ON; \
        cmake --build "/src/$1/build" --parallel; \
        cmake --install "/src/$1/build"; \
    }; \
    build rtlsdr "$RTLSDR_REPO" "$RTLSDR_COMMIT"; \
    build mirisdr "$MIRISDR_REPO" "$MIRISDR_COMMIT"

# Programs for the digital modes. Slow to build but cached: only a change of
# the script builds them again. One that fails is left out, see its output.
FROM python:3.11-slim-bookworm AS decoders
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates cmake git pkg-config zlib1g-dev libcjson-dev \
    libconfig++-dev libfftw3-dev libglib2.0-dev libliquid-dev libncurses-dev \
    libsndfile1-dev \
    && rm -rf /var/lib/apt/lists/*
COPY tools/build-decoders.sh /tmp/
RUN sh /tmp/build-decoders.sh /opt/decoders
# Digital voice is off unless asked for: see "Digital voice" in the README.
ARG DIGITAL_VOICE=0
RUN if [ "$DIGITAL_VOICE" = 1 ]; then \
        apt-get update && apt-get install -y --no-install-recommends libpulse-dev \
        && DECODERS="mbelib dsd" sh /tmp/build-decoders.sh /opt/decoders; \
    fi
# On its own, so the programs above stay cached. Without it only WSPR is missing.
COPY tools/build-wspr.sh /tmp/
RUN apt-get update && apt-get install -y --no-install-recommends gfortran \
    && rm -rf /var/lib/apt/lists/* \
    && (sh /tmp/build-wspr.sh /opt/decoders || echo "decoder wspr: FAILED")

FROM python:3.11-slim-bookworm AS backend
RUN apt-get update && apt-get install -y --no-install-recommends libusb-1.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=drivers /opt/sdr/ /usr/local/
RUN ldconfig
COPY --from=decoders /opt/decoders/ /opt/decoders/
WORKDIR /app
COPY requirements-sdr.txt requirements.txt ./
RUN pip install --no-cache-dir -r requirements-sdr.txt
COPY backend/ ./backend/
COPY --from=rustdsp /src/rust_dsp/target/release/libgermsdr_dsp.so ./backend/libgermsdr_dsp.so
COPY --from=rustdsp /src/rust_server/target/release/germsdr-server ./germsdr-server
COPY --from=frontend /app/frontend/dist ./frontend/dist
# Fail the build, not the first start, if a driver cannot be loaded.
RUN python -c "import rtlsdr; from backend import mirisdr, native; mirisdr.load_library(); assert native._LIB is not None"
# The Rust server has the build-stage path compiled in, so tell it explicitly.
ENV SDR_FRONTEND_DIST=/app/frontend/dist
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/api/health').read().find(b'ok')>=0 else 1)"
CMD ["uvicorn", "backend.server:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
