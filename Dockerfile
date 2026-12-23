FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 && rm -rf /var/lib/apt/lists/*
COPY app/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY app /app
COPY demo_drawings /demo_drawings
ENV PORT=8877 HOST=0.0.0.0
EXPOSE 8877
CMD ["python", "server.py"]
