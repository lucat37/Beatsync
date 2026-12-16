@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

set "USE_HTTPS=0"
if /I "%~1"=="--https" set "USE_HTTPS=1"

set "NEED_SETUP=0"
if not exist ".venv\Scripts\python.exe" set "NEED_SETUP=1"
if not exist "models\movenet_lightning_int8.tflite" set "NEED_SETUP=1"
if not exist "models\haarcascade_frontalface_default.xml" set "NEED_SETUP=1"
if "%NEED_SETUP%"=="1" goto :do_setup

".venv\Scripts\python.exe" -c "import sys,shutil,torch,flask,waitress,hypercorn,asgiref,cv2,numpy,tensorflow,mediapipe,ultralytics,rtmlib,onnxruntime,imageio_ffmpeg,cryptography,librosa,scipy,soundfile,rapidfuzz,faster_whisper,mutagen,demucs,stable_whisper; assert sys.version_info[:2]==(3,12); from beatsync.dance.pose_extractor import register_cuda_dll_paths; register_cuda_dll_paths(); import onnxruntime as ort; assert (not shutil.which('nvidia-smi')) or (torch.cuda.is_available() and 'CUDAExecutionProvider' in ort.get_available_providers() and tuple(int(x) for x in ort.__version__.split('.')[:2]) < (1, 24))" >nul 2>&1
if errorlevel 1 set "NEED_SETUP=1"
if "%NEED_SETUP%"=="1" goto :do_setup
goto :ready_to_launch

:do_setup
echo [BeatSync] 환경 점검 및 자동 설치/모델 다운로드를 진행합니다...
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%LOCALAPPDATA%\uv;%PATH%"

where uv >nul 2>&1
if not errorlevel 1 goto :uv_ok
echo [0/4] uv가 없어 자동 설치를 시도합니다...
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%LOCALAPPDATA%\uv;%PATH%"

:uv_ok
set "HAS_UV=0"
where uv >nul 2>&1
if not errorlevel 1 set "HAS_UV=1"

if not exist ".venv\Scripts\python.exe" goto :create_venv
".venv\Scripts\python.exe" -c "import sys; raise SystemExit(0 if sys.version_info[:2]==(3,12) else 1)" >nul 2>&1
if not errorlevel 1 goto :venv_ready
echo [안내] 기존 .venv를 Python 3.12 가상환경으로 다시 생성합니다...
rmdir /s /q ".venv"

:create_venv
echo [1/4] Python 3.12 가상환경(.venv) 생성 중...
if "%HAS_UV%"=="1" uv venv --python 3.12 .venv
if not "%HAS_UV%"=="1" py -3.12 -m venv .venv
if errorlevel 1 goto :setup_fail

:venv_ready
echo [2/4] 기본 패키지 설치 중...
if "%HAS_UV%"=="1" goto :inst_base_uv
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :setup_fail
goto :inst_models

:inst_base_uv
uv pip install --python ".venv\Scripts\python.exe" -r requirements.txt
if errorlevel 1 goto :setup_fail

:inst_models
echo [3/4] 모델 다운로드 및 환경 검사 중...
".venv\Scripts\python.exe" -m beatsync.tools.download_model
if errorlevel 1 goto :setup_fail
".venv\Scripts\python.exe" -m beatsync.tools.check_environment
if errorlevel 1 goto :setup_fail

echo [4/4] 노래방 채점 및 GPU(CUDA) 패키지 설치 중...
set "HAS_GPU=0"
where nvidia-smi >nul 2>&1
if not errorlevel 1 set "HAS_GPU=1"

if "%HAS_GPU%"=="1" goto :inst_torch_gpu
if "%HAS_UV%"=="1" uv pip install --python ".venv\Scripts\python.exe" torch torchaudio
if not "%HAS_UV%"=="1" ".venv\Scripts\python.exe" -m pip install torch torchaudio
if errorlevel 1 goto :setup_fail
goto :inst_karaoke

:inst_torch_gpu
if "%HAS_UV%"=="1" uv pip install --python ".venv\Scripts\python.exe" --index-url https://download.pytorch.org/whl/cu124 torch torchaudio
if not "%HAS_UV%"=="1" ".venv\Scripts\python.exe" -m pip install --index-url https://download.pytorch.org/whl/cu124 torch torchaudio
if errorlevel 1 goto :setup_fail

:inst_karaoke
if "%HAS_UV%"=="1" goto :inst_karaoke_uv
".venv\Scripts\python.exe" -m pip install -r requirements-karaoke.txt
if errorlevel 1 goto :setup_fail
".venv\Scripts\python.exe" -m pip install demucs stable-ts
if errorlevel 1 goto :setup_fail
goto :verify_cuda

:inst_karaoke_uv
uv pip install --python ".venv\Scripts\python.exe" -r requirements-karaoke.txt
if errorlevel 1 goto :setup_fail
uv pip install --python ".venv\Scripts\python.exe" demucs stable-ts
if errorlevel 1 goto :setup_fail

:verify_cuda
if not "%HAS_GPU%"=="1" goto :prep_karaoke
".venv\Scripts\python.exe" -c "import torch; assert torch.cuda.is_available()" >nul 2>&1
if not errorlevel 1 goto :verify_ort_cuda
echo NVIDIA GPU 우선 사용을 위해 CUDA PyTorch(cu124)를 재적용하는 중...
if "%HAS_UV%"=="1" uv pip install --python ".venv\Scripts\python.exe" --reinstall --index-url https://download.pytorch.org/whl/cu124 torch torchaudio
if not "%HAS_UV%"=="1" ".venv\Scripts\python.exe" -m pip install --force-reinstall --index-url https://download.pytorch.org/whl/cu124 torch torchaudio

:verify_ort_cuda
".venv\Scripts\python.exe" -c "from beatsync.dance.pose_extractor import register_cuda_dll_paths; register_cuda_dll_paths(); import onnxruntime as ort; assert 'CUDAExecutionProvider' in ort.get_available_providers() and tuple(int(x) for x in ort.__version__.split('.')[:2]) < (1, 24)" >nul 2>&1
if not errorlevel 1 goto :prep_karaoke
echo ONNX Runtime GPU(CUDA 12) 가속을 적용하는 중...
if "%HAS_UV%"=="1" uv pip uninstall --python ".venv\Scripts\python.exe" onnxruntime >nul 2>&1
if "%HAS_UV%"=="1" uv pip install --python ".venv\Scripts\python.exe" --reinstall --no-deps "onnxruntime-gpu>=1.19.0,<1.24.0"
if not "%HAS_UV%"=="1" ".venv\Scripts\python.exe" -m pip uninstall -y onnxruntime >nul 2>&1
if not "%HAS_UV%"=="1" ".venv\Scripts\python.exe" -m pip install --force-reinstall --no-deps "onnxruntime-gpu>=1.19.0,<1.24.0"

:prep_karaoke
".venv\Scripts\python.exe" -m beatsync.tools.prepare_karaoke
if not exist "library\dance" mkdir "library\dance"
if not exist "library\karaoke" mkdir "library\karaoke"
if not exist "videos" mkdir "videos"
if not exist "results" mkdir "results"
goto :ready_to_launch

:setup_fail
echo [오류] 초기 환경 설치에 실패했습니다.
pause
exit /b 1

:ready_to_launch
if not exist ".venv\Scripts\python.exe" goto :no_venv
if "%USE_HTTPS%"=="1" goto :launch_https
goto :launch_http

:no_venv
echo [오류] .venv\Scripts\python.exe를 찾을 수 없습니다.
pause
exit /b 1

:launch_https
".venv\Scripts\python.exe" -B app.py --https
if errorlevel 1 pause
exit /b %errorlevel%

:launch_http
".venv\Scripts\python.exe" -B app.py
if errorlevel 1 pause
exit /b %errorlevel%
