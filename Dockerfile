FROM python:3.10-slim

# OpenCV 실행에 필요한 시스템 라이브러리
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces는 UID 1000 사용자로 실행
RUN useradd -m -u 1000 user
USER user
ENV PATH=/home/user/.local/bin:$PATH \
    POSE_MODEL=yolo26n-pose.pt \
    YOLO_CONFIG_DIR=/tmp/ultralytics
WORKDIR /home/user/app

# GPU 없는 서버용 CPU 빌드
RUN pip install --no-cache-dir --user torch==2.5.1+cpu torchvision==0.20.1+cpu \
    --extra-index-url https://download.pytorch.org/whl/cpu

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt gunicorn==23.0.0

# 모델은 빌드할 때 받아 둔다
RUN python -c "from ultralytics import YOLO; YOLO('yolo26n-pose.pt')"

COPY --chown=user app.py ./
COPY --chown=user src ./src
COPY --chown=user templates ./templates
COPY --chown=user static ./static

EXPOSE 7860
# 접속자 상태가 메모리에 있으므로 워커는 반드시 1개
CMD ["gunicorn", "--workers", "1", "--threads", "8", "--bind", "0.0.0.0:7860", "app:app"]
