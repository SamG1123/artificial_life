# PCMDB's engine is written in Rust: build it here, so the final image has no compiler
FROM python:3.12-slim AS engine
COPY --from=rust:1-slim /usr/local/rustup /usr/local/rustup
COPY --from=rust:1-slim /usr/local/cargo /usr/local/cargo
ENV RUSTUP_HOME=/usr/local/rustup PATH=/usr/local/cargo/bin:$PATH
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev
COPY pcmdb/engine /engine
RUN pip wheel --no-cache-dir --no-deps -w /wheels /engine

FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY --from=engine /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl

COPY . .

# Ensure memory_store exists for persistent data
RUN mkdir -p /app/memory_store

EXPOSE 8000

CMD ["python", "demo_server.py", "--host", "0.0.0.0", "--port", "8000"]
