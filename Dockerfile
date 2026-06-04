# 注意uv的镜像需要 企业版本的 docker hub 才可以使用 所以使用 python 的基础镜像构建
FROM python:3.11-slim-bookworm

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_NO_CACHE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH" \
    HOST=0.0.0.0 \
    PORT=8000

COPY requirements-deploy.txt ./
RUN python -m pip install --no-cache-dir uv \
    && uv venv --python python3.11 .venv \
    && uv pip install --python .venv/bin/python --no-cache -r requirements-deploy.txt

COPY . .
RUN useradd --create-home --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 CMD python -c 'import os, urllib.request; urllib.request.urlopen("http://127.0.0.1:%s/" % os.getenv("PORT", "8000"), timeout=3).read()'

CMD ["python", "main.py"]
