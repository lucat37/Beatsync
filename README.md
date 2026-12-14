# BeatSync

리듬 댄스 게임과 노래방을 하나로 통합한 댄스 노래방입니다.

> **안내:** 이 저장소에는 저작권 보호 및 용량 최적화를 위해 **기본 수록곡과 AI 모델 바이너리가 포함되어 있지 않습니다.**
> 처음 실행할 때 가상환경(`.venv`), 필수 라이브러리, 포즈/얼굴/음성 모델이 **자동으로 설치·다운로드**됩니다.

---

## 주요 기능

### 1. 댄스방 (Dance Room)
- **하드웨어 자동 감지 하이브리드 포즈 엔진**
  - 고사양 PC(x86_64, 6코어 이상, 8GB RAM 이상): **MediaPipe 33관절** 자동 활성화
  - 저사양 PC 또는 미지원 환경: **MoveNet 17관절** 자동 폴백
  - 환경 변수 `BEATSYNC_POSE_BACKEND=mediapipe` 또는 `movenet`으로 수동 지정 가능
- **세션 패널 & 최초 1회 관절 캐싱**
  - 곡을 선택하면 바로 입장하지 않고 **선택한 곡 정보 패널**에서 안무 정보·옵션을 먼저 확인합니다.
  - 기준 안무 영상은 최초 1회만 관절을 추출해 `reference_keypoints.csv`로 저장하며, 이후부터는 즉시 로드됩니다.
- **1인 아바타 웹캠 연습**
  - 화면 모드: **원본 영상 / 애니메이션 / 둘 다 보기** 지원 (`둘 다 보기`에서 *내 아바타 숨기기/보기* 토글 가능)
  - 전신 인식 후 3초 자동 카운트다운 또는 **3초 후 강제 시작**
- **커버 영상 2개 비교 & 관절 CSV 비교**
  - **음악으로 찾기 / 동작으로 찾기**로 시작점 자동 탐색(±0.1초 미세 보정) 및 구간별 점수 그래프·복습 제공

### 2. 노래방 (Karaoke Room)
- **실시간 3요소 채점**: 음정(40점) + 박자(30점) + 발음(30점, **로컬 Faster-Whisper / OpenAI / Google AI Studio** 중 선택 가능 · 한/영/일/중 지원)
- **유튜브 뮤직 스타일 다중 라인 가사 스테이지**
  - 60fps 회색→흰색 단어/음절 스윕 및 간주 `3 · 2 · 1` 카운트다운
  - 키(±0.5 반음), 속도(±0.05배속), 가이드 보컬 볼륨 조절
- **가사 & 싱크 편집기 + 다중 가사 API**
  - 내장 가사 편집기 모달에서 줄 추가/삭제/타임스탬프 미세 조정 및 즉시 저장
  - 로컬 `.lrc` / `.txt` / ID3 태그(`SYLT`, `USLT`) 우선 사용 + **LRCLIB · KuGou · NetEase · QQ Music** 다중 API 및 `stable-ts` 정밀 단어 싱크 지원
- **새 곡 자동 등록**
  - 웹 화면에서 음원 파일(`.mp3`, `.wav`, `.flac` 등)을 올리면 **Demucs** 보컬/반주 분리 및 가사 싱크를 자동으로 생성합니다.

---

## 설치 및 실행 (원클릭 통합 실행)

별도의 설치 스크립트 없이 실행 파일 하나로 환경 구성, 패키지·CUDA 설치, 모델 다운로드, 서버 실행까지 한 번에 진행됩니다.

### Windows (Python 3.12 + NVIDIA GPU 가속 지원)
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
- **방법 A (폴더에 직접 추가):** `library/dance/<곡_폴더명>/` 안에 영상 파일(`reference.mp4` 권장)을 넣고 페이지를 새로고침합니다.
  - 선택 사항: 같은 폴더에 `meta.json`을 두면 목록 제목/가수를 지정할 수 있습니다.
    ```json
    {
      "title": "곡 제목",
      "artist": "아티스트"
    }
    ```
- **방법 B (웹에서 바로 연습):** 댄스방 → **내 영상 추가 / 설정**에서 영상을 업로드해 바로 비교·연습할 수 있습니다.

### 노래방 곡 추가
- 노래방 화면에서 **새 곡 등록**을 누르고 음원 파일(및 선택적으로 `.lrc`/`.txt` 가사)을 업로드하면 자동으로 보컬·반주 분리 및 가사 싱크가 생성됩니다.

---

## 프로젝트 구조

```text
beatsync/
├── app.py                     # Flask / Waitress 웹 서버 진입점
├── start_win.bat              # Windows 통합 설치 및 HTTP 실행
├── start_win_https.bat        # Windows 통합 설치 및 LAN HTTPS 실행
├── start.sh                   # Linux 통합 설치 및 실행
├── requirements.txt           # Windows / Linux 기본 의존성
├── requirements-karaoke.txt   # 노래방 채점 의존성
├── beatsync/
│   ├── paths.py               # 공통 경로 상수
│   ├── library.py             # library/dance, library/karaoke 관리
│   ├── dance/                 # 포즈 추출(MediaPipe/MoveNet), 채점, 정렬, 웹캠
│   ├── karaoke/               # 음정/박자/발음 채점, 보컬 분리, 다중 가사 API
│   └── tools/                 # 모델 다운로드, 환경 점검, 노래방 사전 준비
├── models/                    # 실행 시 자동 다운로드되는 AI 모델 저장 위치
├── library/                   # 사용자 추가 댄스/노래방 곡 저장 위치 (.gitignore)
├── templates/index.html       # 메인 SPA 템플릿
└── static/                    # CSS, 폰트, dance/karaoke 프론트엔드 JS 모듈
```

---

## 문제 해결

| 증상 | 해결 방법 |
|---|---|
| 카메라가 잘못된 장치를 잡음 (Linux) | `ls -l /dev/v4l/by-id/` 확인 후 `BEATSYNC_CAMERA=/dev/video2 bash start.sh`로 지정 |
| 포즈 모델을 수동으로 고정하고 싶음 | 실행 전 `BEATSYNC_POSE_BACKEND=movenet` 또는 `mediapipe` 환경 변수 설정 |
| HTTPS 접속 시 보안 경고 표시 | 로컬 테스트용 자체 서명 인증서이므로 브라우저에서 *고급 → 계속 진행* 선택 |
| 환경 점검만 다시 하고 싶음 | `.venv\Scripts\python.exe -m beatsync.tools.check_environment` 실행 |
