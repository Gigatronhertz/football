#!/bin/bash
set -e

echo "Starting RTMP server on port 1935..."
mediamtx /app/mediamtx.yml &

sleep 2
echo "RTMP server ready."
echo ""
echo "Push your stream to:  rtmp://<YOUR_RUNPOD_IP>:1935/live/stream"
echo ""

exec python realtime.py rtmp://localhost:1935/live/stream \
    --headless \
    --half \
    --json-interval ${JSON_INTERVAL:-30}
