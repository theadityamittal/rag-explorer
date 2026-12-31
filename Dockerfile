FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir '.[postgres,mcp]'

# Only with WITH_LITELLM=yes in .env: many more AI services, and sixty more packages
ARG WITH_LITELLM=
COPY requirements ./requirements
RUN if [ -n "$WITH_LITELLM" ]; then \
      pip install --no-cache-dir --require-hashes -r requirements/litellm.txt; fi

RUN useradd --create-home sherpa && install -d -o sherpa /data
USER sherpa
ENV DATA_DIR=/data PYTHONUNBUFFERED=1
VOLUME /data

HEALTHCHECK --interval=60s --start-period=120s CMD ["sherpa", "health"]

ENTRYPOINT ["sherpa"]
CMD ["run"]
