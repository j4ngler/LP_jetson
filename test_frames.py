import logging
from app.capture import frames

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

print(">>> START TEST frames() <<<")

for idx, frame in enumerate(frames()):
    print(f"[TEST] Got frame #{idx}, shape={frame.shape}")
    if idx >= 10:  # lấy 10 frame rồi thoát
        break

print(">>> END TEST <<<")

