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

FROM python:3.11-slim AS backend
RUN apt-get update && apt-get install -y --no-install-recommends \
    rtl-sdr \
    librtlsdr-dev \
    libusb-1.0-0-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-sdr.txt requirements.txt ./
RUN pip install --no-cache-dir -r requirements-sdr.txt
COPY backend/ ./backend/
COPY --from=rustdsp /src/rust_dsp/target/release/libgermsdr_dsp.so ./backend/libgermsdr_dsp.so
COPY --from=rustdsp /src/rust_server/target/release/germsdr-server ./germsdr-server
COPY --from=frontend /app/frontend/dist ./frontend/dist
# The Rust server has the build-stage path compiled in, so tell it explicitly.
ENV SDR_FRONTEND_DIST=/app/frontend/dist
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/api/health').read().find(b'ok')>=0 else 1)"
CMD ["uvicorn", "backend.server:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]

