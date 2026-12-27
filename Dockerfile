FROM python:3.13-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY config/ ./config/
COPY scripts/ ./scripts/

RUN useradd --create-home --shell /bin/bash xappuser && mkdir -p /app/reports && chown -R xappuser:xappuser /app
USER xappuser

EXPOSE 8080
CMD ["python", "scripts/run_poc_demo.py"]
