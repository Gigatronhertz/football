FROM ultralytics/ultralytics:latest

WORKDIR /app

# ffmpeg for RTMP output pipe
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Python deps (ultralytics/torch/cv2 already in base image)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt gdown

# Download YOLO model from Google Drive
RUN mkdir -p models && \
    gdown 1CmFBBPHXOuqKuQL7XHePC1fud-LBRDvf -O models/best.pt

COPY . .

ENV PYTHONUNBUFFERED=1

# Default: print help. Override in RunPod with:
#   python realtime.py rtmp://<your-stream> --headless --rtmp-out rtmp://<output>
ENTRYPOINT ["python", "realtime.py"]
CMD ["--help"]
