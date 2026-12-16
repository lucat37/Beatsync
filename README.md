# BeatSync (SyncStage)

리듬 댄스 게임과 노래방을 하나로 통합한 로컬 AI 댄스·노래방 웹 애플리케이션입니다.

> **안내:** 이 저장소에는 저작권 보호 및 용량 최적화를 위해 **기본 수록곡과 AI 모델 바이너리가 포함되어 있지 않습니다.**
> 처음 실행할 때 가상환경(`.venv`), 필수 라이브러리(CUDA PyTorch · ONNX Runtime GPU 포함), 포즈/얼굴/음성 모델이 **자동으로 설치·다운로드**됩니다.

---

## 주요 기능

### 1. 댄스방 (Dance Room)
- **사양 맞춤 다중 포즈 엔진 & UI 선택 지원** (`포즈 모델 · 다중 카메라 설정`)
  - 시스템 GPU(VRAM)·CPU·설치된 패키지를 자동 감지해 미지원 모델은 비활성화하고 최적 모델을 추천합니다.
  - **CUDA GPU 모델**
    - **RTMW-x 133관절 (WholeBody)**: `onnxruntime-gpu` 기반 전신 + 손가락 + 얼굴 + 발 133관절 최고정밀 추적 *(CUDA GPU 4GB+ VRAM 환경 최우선 추천)*
    - **RTMPose-x 26관절 (Body+Feet)**: `onnxruntime-gpu` 기반 고속 전신 + 발끝 추적
    - **YOLO11-L + MediaPipe 하이브리드**: YOLO11-Pose Large(GPU 17관절) + MediaPipe(손/발끝 33관절) 융합
    - **YOLO11-Pose Large / Small**: Ultralytics CUDA GPU 17관절 (가려짐·빠른 동작 강함 / 60fps+ 경량)
  - **CPU / 범용 모델**
    - **MediaPipe Heavy / Full** (33관절), **MoveNet Thunder / Lightning** (17관절)
  - **One-Euro 시간 필터**를 적용해 관절 떨림(울렁거림)을 완화합니다.
  - 실행 전 환경 변수 `BEATSYNC_POSE_BACKEND`로도 수동 지정할 수 있습니다.
- **최대 10대 다중 카메라 지원 & 설치 가이드**
  - 연결된 USB 웹캠을 자동 인식해 **1대부터 최대 10대**까지 선택할 수 있으며, 슬롯별 카메라 지정과 다각도 **애니메이션 설치 가이드(SVG)**를 제공합니다.
- **모델별 관절 캐시 & 빠른 카탈로그 로딩**
  - 기준 안무 영상의 관절 CSV는 모델 ID별로 분리 저장(`reference_keypoints_<model_id>.csv`)되어 모델을 바꿔도 기존 추출 결과가 섞이지 않습니다.
  - 안무 목록은 `library/dance/.catalog_cache.json` 및 브라우저 세션 캐시로 즉시 불러오며, 서버 시작 시 사양·카탈로그를 사전 예열합니다.
- **안무 전처리 & 1인 아바타 연습 & 영상 비교**
  - 홈 우측 **안무 전처리** 패널에서 영상을 올리면 관절 추출 후 `library/dance/`에 자동 등록됩니다.
  - **1인 아바타 연습**: 원본 영상 / 애니메이션 / 둘 다 보기, 카메라 원본 손가락 뼈대 오버레이, 전신 인식 3초 자동 카운트다운(또는 강제 시작) 지원
  - **커버 영상 2개 비교 & 관절 CSV 2개 비교**: 음악·동작 기반 시작점 자동 탐색(±0.1초 미세 보정) 및 구간별 점수 그래프·3초 반복 리플레이 제공

### 2. 노래방 (Karaoke Room)
- **실시간 3요소 채점**: 음정(40점) + 박자(30점) + 발음(30점, **로컬 Faster-Whisper / OpenAI / Google AI Studio** 중 선택 가능)
- **유튜브 뮤직 스타일 다중 라인 가사 스테이지**
  - 단어 타임스탬프가 있는 Enhanced LRC / `stable-ts` 정밀 싱크 곡은 60fps 단어 스윕, 일반 줄 단위 LRC 곡은 줄 단위 하이라이트로 자연스럽게 표시
  - 간주 `3 · 2 · 1` 카운트다운, 키(±0.5 반음), 속도(±0.05배속), 가이드 보컬 볼륨 조절
- **가사 & 싱크 편집기 + 다중 가사 API**
  - 내장 가사 편집기 모달에서 줄 추가/삭제/타임스탬프 미세 조정 및 즉시 저장
  - 로컬 `.lrc` / `.txt` / ID3 태그(`SYLT`, `USLT`) 우선 사용 + **LRCLIB · KuGou · NetEase · QQ Music** 다중 API 및 `stable-ts` 정밀 단어 싱크 지원
- **새 곡 자동 등록**
  - 웹 화면에서 음원 파일(`.mp3`, `.wav`, `.flac` 등)을 올리면 **Demucs** 보컬/반주 분리 및 가사 싱크를 자동으로 생성합니다.

---

## 설치 및 실행 (원클릭 통합 실행)

별도의 설치 스크립트 없이 실행 파일 하나로 환경 구성, 패키지·CUDA 설치, 모델 다운로드, 서버 실행까지 한 번에 진행됩니다.

### Windows (Python 3.12 + NVIDIA GPU CUDA 12 가속 지원)
1. **로컬 실행 (HTTP):**
   ```bat
   start_win.bat
   ```
   브라우저에서 `http://127.0.0.1:5000` 이 자동으로 열립니다.
2. **같은 Wi-Fi의 스마트폰·태블릿 접속용 실행 (HTTPS):**
   ```bat
   start_win_https.bat
   ```
   > 모바일/원격 브라우저에서 마이크·웹캠(`getUserMedia`)을 사용하려면 HTTPS가 필요합니다. 최초 실행 시 `models/certs/`에 자체 서명 인증서가 자동 생성됩니다.

### Linux
```bash
# 로컬 실행 (HTTP)
bash start.sh

# 같은 네트워크 접속용 실행 (HTTPS)
bash start.sh --https
```
실행 후 브라우저에서 `http://127.0.0.1:5000` (또는 `https://<서버_IP>:5000`)으로 접속하세요.

---

## 수록곡 및 안무 추가 방법

저장소에는 곡 파일이 포함되어 있지 않으므로 아래 방법 중 하나로 곡을 추가해 사용하세요.

### 댄스방 안무 추가
- **방법 A (웹에서 전처리 등록):** 댄스방 우측 **안무 전처리** 패널에서 안무 영상을 선택하고 실행하면 관절 추출 후 `library/dance/`에 자동 등록됩니다.
- **방법 B (폴더에 직접 추가):** `library/dance/<곡_폴더명>/` 안에 영상 파일(`reference.mp4` 권장)을 넣고 댄스방의 **↻ 목록 새로고침** 버튼을 누릅니다.
  - 선택 사항: 같은 폴더에 `meta.json`을 두면 목록 제목/가수를 지정할 수 있습니다.
    ```json
    {
      "title": "곡 제목",
      "artist": "아티스트"
    }
    ```
- **방법 C (웹에서 바로 비교):** 댄스방 → **＋ 내 영상 추가 / 설정**에서 영상을 업로드해 바로 비교·연습할 수 있습니다.

### 노래방 곡 추가
- 노래방 화면에서 **새 곡 등록**을 누르고 음원 파일(및 선택적으로 `.lrc`/`.txt` 가사)을 업로드하면 자동으로 보컬·반주 분리 및 가사 싱크가 생성됩니다.

---

## 프로젝트 구조

```text
beatsync/
├── app.py                     # Flask / Waitress / Hypercorn 웹 서버 진입점
├── start_win.bat              # Windows 통합 설치 및 HTTP 실행
├── start_win_https.bat        # Windows 통합 설치 및 LAN HTTPS 실행
├── start.sh                   # Linux 통합 설치 및 실행
├── requirements.txt           # Windows / Linux 기본 의존성
├── requirements-karaoke.txt   # 노래방 채점 의존성
├── beatsync/
│   ├── paths.py               # 공통 경로 상수
│   ├── library.py             # library/dance(.catalog_cache.json), library/karaoke 관리
│   ├── dance/                 # 포즈 설정/추출(RTMW/RTMPose/YOLO11/MediaPipe/MoveNet), USB 카메라, 채점·정렬
│   ├── karaoke/               # 음정/박자/발음 채점, 보컬 분리, 다중 가사 API
│   └── tools/                 # 모델 다운로드, 환경 점검, 노래방 사전 준비
├── models/                    # AI 모델 및 pose_settings.json 저장 위치
├── library/                   # 사용자 추가 댄스/노래방 곡 저장 위치 (.gitignore)
├── templates/index.html       # 메인 SPA 템플릿
└── static/                    # CSS, 폰트, dance/karaoke 프론트엔드 JS 모듈
```

---

## 문제 해결

| 증상 | 해결 방법 |
|---|---|
| `RTMW-x` / `RTMPose-x`에서 `onnxruntime-gpu`가 비활성화됨 | `start_win.bat` 실행 시 CUDA 12 호환 `onnxruntime-gpu (<1.24)`를 자동 재설치합니다. 기존 `.venv`에 CPU용 `onnxruntime`만 남아있다면 `start_win.bat`를 다시 실행하세요. |
| 폴더에 안무 영상을 직접 넣었는데 목록에 안 보임 | 댄스방 **나의 다음 트랙** 우측 상단의 **↻ 목록 새로고침**을 눌러 `.catalog_cache.json`을 갱신하세요. |
| `내 아바타`에 손가락이나 전신이 표시되지 않음 | 전신(어깨·골반·다리)이 모두 화면에 잡혀야 아바타가 표시되므로 카메라에서 2.0~2.5m 떨어져 전신이 보이게 배치하세요. |
| 카메라가 잘못된 장치를 잡음 (Windows / Linux) | **포즈 모델 · 다중 카메라 설정**에서 원하는 카메라 장치를 직접 선택하거나, Linux에서는 `BEATSYNC_CAMERA=/dev/video2 bash start.sh`로 지정하세요. |
| HTTPS 접속 시 보안 경고 표시 | 로컬 테스트용 자체 서명 인증서이므로 브라우저에서 *고급 → 계속 진행*을 선택하세요. |
| 환경 점검만 다시 하고 싶음 | `.venv\Scripts\python.exe -m beatsync.tools.check_environment` 실행 |
