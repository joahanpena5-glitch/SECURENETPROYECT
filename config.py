import os
from dotenv import load_dotenv
load_dotenv()

class Config:
    SERVER_URL = os.getenv("SERVER_URL", "http://127.0.0.1:5000")
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", 5000))
    DEBUG = os.getenv("DEBUG", "True").lower() == "true"

    SECRET_KEY = os.getenv("SECRET_KEY", "secret123")
    JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "jwtsecret")
    API_KEY = os.getenv("API_KEY", "api_123")

    TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
    TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

    UPLOAD_FOLDER = os.getenv("UPLOAD_FOLDER", "uploads")
    AUTHORIZED_DIR = os.getenv("AUTHORIZED_DIR", "data/faces/autorizados")
    INTRUDERS_DIR = os.getenv("INTRUDERS_DIR", "data/faces/intrusos")
    NO_DETECTION_DIR = os.getenv("NO_DETECTION_DIR", "data/faces/sin_deteccion")
    LOG_DIR = os.getenv("LOG_DIR", "logs")

    CAMERA_MODE = os.getenv("CAMERA_MODE", "esp32")
    ESP32_STREAM_URL = os.getenv("ESP32_STREAM_URL", "")
    UPLOAD_ENDPOINT = os.getenv("UPLOAD_ENDPOINT", "/upload")
    THROTTLE_INTERVAL = float(os.getenv("THROTTLE_INTERVAL", 5))
    CLEANUP_INTERVAL = int(os.getenv("CLEANUP_INTERVAL", 86400))
    MAX_INTRUDER_IMAGES = int(os.getenv("MAX_INTRUDER_IMAGES", 300))

    FACE_MODEL = os.getenv("FACE_MODEL", "MobileFaceNet")
    DISTANCE_METRIC = os.getenv("DISTANCE_METRIC", "cosine")
    THRESHOLD = float(os.getenv("THRESHOLD", 0.35))

    DB_PATH = os.getenv("DB_PATH", "database/securenet.db")



