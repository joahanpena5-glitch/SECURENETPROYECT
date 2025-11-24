import os
import numpy as np
import cv2
from deepface import DeepFace
from config import Config
import logging

def l2_normalize(v):
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v)
    return v / (n + 1e-10)

class FaceStore:

    def __init__(self):
        self.embeddings = []
        self.names = []
        self.model_name = Config.FACE_MODEL
        logging.info("FaceStore listo")

    def load_faces(self):
        root = Config.AUTHORIZED_DIR

        self.embeddings.clear()
        self.names.clear()

        if not os.path.exists(root):
            os.makedirs(root)
            return

        for person in os.listdir(root):
            folder = os.path.join(root, person)
            if not os.path.isdir(folder):
                continue

            for file in os.listdir(folder):
                if not file.lower().endswith((".jpg", ".png", ".jpeg")):
                    continue

                path = os.path.join(folder, file)

                try:
                    img = cv2.imread(path)
                    rep = DeepFace.represent(
                        img_path=img,
                        model_name=self.model_name,
                        enforce_detection=False
                    )
                    emb = l2_normalize(np.array(rep[0]["embedding"], np.float32))

                    self.embeddings.append(emb)
                    self.names.append(person)

                except:
                    logging.warning(f"Error en {path}")

        logging.info(f"Embeddings cargados: {len(self.embeddings)}")
