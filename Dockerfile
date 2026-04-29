FROM ultralytics/ultralytics:latest

WORKDIR /app

# Download MediaMTX (single-binary RTMP server — no apt packages needed)
RUN MEDIAMTX_URL=$(curl -s https://api.github.com/repos/bluenviron/mediamtx/releases/latest \
        | grep '"browser_download_url"' \
        | grep 'linux_amd64.tar.gz' \
        | head -1 \
        | cut -d'"' -f4) && \
    echo "Downloading MediaMTX from $MEDIAMTX_URL" && \
    curl -L "$MEDIAMTX_URL" | tar xz -C /usr/local/bin mediamtx

# Python deps (ultralytics/torch/cv2 already in base image)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy model and code
COPY models/best.pt models/best.pt
COPY mediamtx.yml /app/mediamtx.yml
COPY . .

RUN chmod +x start.sh

ENV PYTHONUNBUFFERED=1
ENV JSON_INTERVAL=30

# RTMP port + dashboard
EXPOSE 1935
EXPOSE 8080

ENTRYPOINT ["./start.sh"]
