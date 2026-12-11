FROM python:3.12.10-slim
WORKDIR study
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pyproject.toml README.md NOTICE.txt .
COPY protocol protocol
COPY code code
RUN pip install --no-deps .
ENTRYPOINT ["jaw-study"]
