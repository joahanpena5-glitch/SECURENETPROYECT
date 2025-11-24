import os
import cv2
import numpy as np
import logging
from deepface import DeepFace
from tensorflow.keras.models import load_model
from config import Config
from face_store import FaceStore

log = logging.getLogger("Engine")

def l2_norm(v):
    v = np.asarray(v, np.float32)
    return v / (np.linalg.norm(v) + 1e-10)

def cosine(a, b):
    return 1.0 - float(np.dot(l2_norm(a), l2_norm(b)))

class DeepFaceEngine:

    def __init__(self, model_name=None, threshold=None):
        self.model_name = model_name or Config.FACE_MODEL
        self.threshold = threshold or Config.THRESHOLD

        # Cargar rostros
        self.store = FaceStore()
        self.store.load_faces()

        # Cargar modelo
        self.custom_model = None
        models_dir = getattr(Config, "MODELS_DIR", "data/models")

        if os.path.exists(models_dir):
            h5 = [f for f in os.listdir(models_dir) if f.endswith(".h5")]
            if h5:
                try:
                    self.custom_model = load_model(
                        os.path.join(models_dir, sorted(h5)[-1])
                    )
                except:
                    pass

        if not self.custom_model:
            self.model = DeepFace.build_model(self.model_name)

        # ---------- DETECTOR FLUIDO Y SEGURO (HAAR, SIEMPRE EXISTE) ----------
        self.detector = cv2.CascadeClassifier(
            os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        )

        # Suavizador
        self.last_box = None
        self.alpha = 0.55  # suavizado

    # ----------------------------------------------------
    # DETECCIÓN FLUIDA + REDUCCIÓN ×2 + SUAVIZADO
    # ----------------------------------------------------
    def _detect_face(self, frame):

        # Reducir tamaño → más rápido
        small = cv2.resize(frame, None, fx=0.5, fy=0.5)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        faces = self.detector.detectMultiScale(
            gray, 
            scaleFactor=1.1,
            minNeighbors=6,
            minSize=(50, 50)
        )

        if len(faces) == 0:
            return None, None

        # Cara más grande
        x, y, w, h = max(faces, key=lambda r: r[2] * r[3])

        # Ajustar a 100%
        x *= 2; y *= 2; w *= 2; h *= 2

        # Suavizar bounding box
        if self.last_box is None:
            self.last_box = (x, y, w, h)
        else:
            lx, ly, lw, lh = self.last_box
            x = int(lx * self.alpha + x * (1-self.alpha))
            y = int(ly * self.alpha + y * (1-self.alpha))
            w = int(lw * self.alpha + w * (1-self.alpha))
            h = int(lh * self.alpha + h * (1-self.alpha))
            self.last_box = (x, y, w, h)

        face = frame[y:y+h, x:x+w]
        return (x, y, w, h), face

    # ----------------------------------------------------
    # EMBEDDING
    # ----------------------------------------------------
    def _embed(self, face):
        try:
            if self.custom_model:
                r = cv2.resize(face, (Config.MODEL_INPUT, Config.MODEL_INPUT))
                arr = r.astype("float32") / 255.0
                return l2_norm(
                    self.custom_model.predict(np.expand_dims(arr, 0))[0]
                )

            rep = DeepFace.represent(
                img_path=face,
                model_name=self.model_name,
                enforce_detection=False
            )
            return l2_norm(np.array(rep[0]["embedding"], np.float32))

        except Exception as e:
            log.error(f"Embedding error: {e}")
            return None

    # ----------------------------------------------------
    # VERIFICACIÓN
    # ----------------------------------------------------
    def verify(self, frame):
        bbox, face = self._detect_face(frame)

        if face is None:
            return "Sin detección", 0.0, None

        emb = self._embed(face)
        if emb is None or not self.store.embeddings:
            return "Sin detección", 0.0, bbox

        distances = [cosine(emb, ref) for ref in self.store.embeddings]
        best = min(distances)
        conf = 1.0 - best

        if best <= self.threshold:
            return "Autorizado", conf, bbox
        else:
            return "Intruso", conf, bbox