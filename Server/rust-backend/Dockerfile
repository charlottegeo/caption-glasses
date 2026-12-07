FROM rust:bookworm AS builder
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    pkg-config \
    libasound2-dev \
    clang \
    cmake \
    && rm -rf /var/lib/apt/lists/*

COPY Cargo.toml Cargo.lock build.rs ./
RUN mkdir -p src && printf 'fn main() {}\n' > src/main.rs

RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/usr/local/cargo/git \
    --mount=type=cache,target=/app/target \
    cargo build --release

COPY src ./src
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/usr/local/cargo/git \
    --mount=type=cache,target=/app/target \
    touch src/main.rs \
    && cargo build --release \
    && cp -a target/release/rust-backend /app/rust-backend.bin \
    && strip --strip-debug /app/rust-backend.bin \
    && mkdir -p /app/lib \
    && (find target \
         \( -name 'libonnxruntime.so*' -o -name 'libsherpa-onnx*.so*' \) \
         \( -type f -o -type l \) -exec cp -Ln {} /app/lib/ \; 2>/dev/null || true)

FROM debian:bookworm-slim AS runtime
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libasound2 \
    libasound2-plugins \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /app/models

COPY --from=builder /app/lib /app/lib
ENV LD_LIBRARY_PATH=/app/lib \
    ORT_DYLIB_PATH=/app/lib/libonnxruntime.so \
    AUDIO_SOURCE=mic

EXPOSE 8080
VOLUME ["/app/models"]

COPY --from=builder /app/rust-backend.bin /app/rust-backend
ENTRYPOINT ["/bin/sh", "-c", "if [ -n \"$PULSE_SERVER\" ]; then printf 'pcm.!default {\\n  type pulse\\n}\\nctl.!default {\\n  type pulse\\n}\\n' > /etc/asound.conf; fi && exec \"$@\"", "--"]
CMD ["./rust-backend"]
