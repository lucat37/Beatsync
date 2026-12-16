#!/usr/bin/env python3
"""라이브러리 import, 모델 로딩, 한 프레임 추론까지 확인합니다."""
import importlib.metadata
import platform
import struct
import sys
import time


def main():
    print("OS:", platform.platform())
    print("아키텍처:", platform.machine(), struct.calcsize("P") * 8, "bit")
    print("Python:", sys.version.split()[0], sys.executable)
    print("가상환경:", sys.prefix != sys.base_prefix)
    try:
        import cv2
        import numpy as np
        from beatsync.dance.pose_extractor import create_pose_estimator, select_pose_backend

        print("NumPy:", np.__version__, np.__file__)
        print("OpenCV:", cv2.__version__, cv2.__file__)
        for pkg in ("ai-edge-litert", "tensorflow"):
            try:
                print(f"{pkg}:", importlib.metadata.version(pkg))
                break
            except importlib.metadata.PackageNotFoundError:
                pass
        print("Flask:", importlib.metadata.version("flask"))
        print("포즈 엔진:", select_pose_backend())
        model = create_pose_estimator()
        start = time.perf_counter()
        result = model.predict(np.zeros((480, 640, 3), dtype=np.uint8))
        if result.shape not in ((17, 3), (33, 3)) or not np.isfinite(result).all():
            raise RuntimeError("추론 결과의 크기/값이 잘못되었습니다.")
        print(f"모델 추론 정상: {result.shape}, 첫 추론 {time.perf_counter() - start:.3f}초")
        print("검사 완료. 검은 화면을 사용하므로 인식 점수가 낮아도 정상입니다.")
        return 0
    except Exception as error:
        print(f"환경 검사 실패: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
