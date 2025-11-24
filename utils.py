import os, time, threading, logging
from datetime import datetime
from config import Config

log = logging.getLogger("Utils")

def timestamp_filename(name="image.jpg"):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{ts}_{name}"

def ensure_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

class Throttle:
    def __init__(self, interval: float):
        self.interval = interval
        self.last = 0.0
    def allow(self) -> bool:
        now = time.time()
        if now - self.last >= self.interval:
            self.last = now
            return True
        return False
