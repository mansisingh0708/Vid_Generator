# One image for the web server (it also serves the page) and the workers. Run with:  docker compose up --build -d
FROM python:3.13-slim

# FFmpeg edits video and audio; the DejaVu font draws subtitles when assets/ has no font.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv

WORKDIR /app

# Libraries first: Docker reuses this step until pyproject.toml or uv.lock change.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

# Then the code (.dockerignore keeps .env and data/ out of the image).
COPY . .
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1

EXPOSE 8000
CMD ["python", "-m", "api.app", "--host", "0.0.0.0", "--preview"]
