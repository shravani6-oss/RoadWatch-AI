FROM python:3.10-slim
RUN apt-get update && apt-get install -y libgl1 libglib2.0-0
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PYTHONUNBUFFERED=1
RUN mkdir -p data && chmod 777 data
CMD ["gunicorn","-w","1","--threads","16","--timeout","120","-b","0.0.0.0:7860","backend.app:app"]
