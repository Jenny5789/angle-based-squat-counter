import os
import cv2
import torch
from ultralytics import YOLO
import numpy as np

class PoseDetector:
    def __init__(self):
        """YOLO26 Pose 초기화"""
        # GPU가 있으면 사용 (CPU 전용 torch 빌드였다가 CUDA 빌드로 교체 후 크게 빨라짐)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        # Pose 모델 로드 (자동으로 다운로드됨). POSE_MODEL 환경변수로 교체 가능
        # (예: GPU가 없는 배포 환경에서는 yolo26n-pose.pt)
        self.model = YOLO(os.getenv('POSE_MODEL', 'yolo26m-pose.pt'))
        self.conf = 0.5  # 신뢰도 임계값

    def infer(self, frame):
        """프레임 추론만 수행 (그리기 없음)"""
        # verbose=False: 매 프레임 콘솔 로그 출력을 막아 오버헤드 감소
        return self.model(frame, conf=self.conf, device=self.device, verbose=False)

    def detect(self, frame):
        """
        프레임에서 포즈 추정

        Args:
            frame: OpenCV 프레임 (BGR)

        Returns:
            frame: 포즈가 그려진 프레임
            results: YOLOv8 결과
        """
        results = self.infer(frame)

        # 결과 그리기
        annotated_frame = results[0].plot()

        return annotated_frame, results
    
    def get_landmarks(self, results):
        """
        포즈 랜드마크(관절점) 추출
        
        Returns:
            landmarks: 17개의 관절점 좌표 (COCO 형식)
        """
        landmarks = []
        
        if results and len(results) > 0:
            keypoints = results[0].keypoints.data  # (1, 17, 3) 형태
            
            if keypoints is not None and len(keypoints) > 0:
                # 여러 명이 보이면 화면에서 가장 큰 사람(선수)을 선택
                person = 0
                boxes = getattr(results[0], 'boxes', None)
                if boxes is not None and len(boxes) > 1:
                    xyxy = boxes.xyxy
                    person = int(((xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])).argmax())
                for point in keypoints[person]:
                    landmarks.append({
                        'x': float(point[0].item()) if hasattr(point[0], 'item') else float(point[0]),
                        'y': float(point[1].item()) if hasattr(point[1], 'item') else float(point[1]),
                        'confidence': float(point[2].item()) if hasattr(point[2], 'item') else float(point[2])
                    })
        
        return landmarks if landmarks else None
    
    def get_keypoint_names(self):
        """COCO 형식의 17개 관절점 이름"""
        return [
            'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
            'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
            'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
            'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
        ]
    
    def close(self):
        """리소스 해제"""
        pass  # YOLOv8은 특별한 정리 불필요