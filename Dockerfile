FROM python:3.11-slim

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.11.19 /uv /uvx /usr/local/bin/

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl openjdk-17-jre-headless \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /opt/jdbc \
    && curl -fsSL https://jdbc.postgresql.org/download/postgresql-42.7.8.jar -o /opt/jdbc/postgresql.jar

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY data ./data
COPY outputs/.gitkeep ./outputs/.gitkeep

RUN uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH"
ENV JAVA_HOME="/usr/lib/jvm/java-17-openjdk-amd64"
ENV POSTGRES_JDBC_JAR="/opt/jdbc/postgresql.jar"
ENV SPARK_LOCAL_IP="127.0.0.1"

CMD ["python", "-m", "theta_fcst.evaluate", "--forecast-period", "10", "--output", "outputs/metrics.csv"]
