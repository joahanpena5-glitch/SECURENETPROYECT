# app.py
import os
import cv2
import time
import logging
from datetime import datetime

from flask import (
    Flask, render_template, Response, jsonify,
    request, send_from_directory
)

from auth import login_required, register_auth_routes
from recognition_deepface import DeepFaceEngine
from config import Config
from database import init_db, log_detection


# ===============================================================
# CONFIGURACIÓN GENERAL
# ===============================================================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("SecureNet")

app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = Config.SECRET_KEY

register_auth_routes(app)
init_db()

VIDEO_SOURCE = 0
last_frame = None

# Carpetas
OUTPUT_INTRUSOS = Config.INTRUDERS_DIR
OUTPUT_AUTORIZADOS = Config.AUTHORIZED_DIR

os.makedirs(OUTPUT_INTRUSOS, exist_ok=True)
os.makedirs(OUTPUT_AUTORIZADOS, exist_ok=True)

# Estado global
last_status = {"label": "Sin detección", "confidence": 0.0, "timestamp": None}
last_log = 0

# Motor de reconocimiento
face_engine = DeepFaceEngine(Config.FACE_MODEL, Config.THRESHOLD)


# ===============================================================
# GUARDAR INTRUSOS RECORTADOS
# ===============================================================
def guardar_intruso(frame, bbox):
    try:
        x, y, w, h = bbox
        cara = frame[y:y+h, x:x+w]

        if cara is None or cara.size == 0:
            return None

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"intruso_{ts}.jpg"
        path = os.path.join(OUTPUT_INTRUSOS, filename)

        cv2.imwrite(path, cara)
        return filename

    except Exception as e:
        logger.error(f"[ERROR] Guardando intruso: {e}")
        return None


# ===============================================================
# VIDEO STREAM
# ===============================================================
def gen_frames():
    global last_frame, last_status, last_log

    cap = cv2.VideoCapture(VIDEO_SOURCE)

    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        last_frame = frame.copy()

        # Reconocimiento
        label, conf, bbox = face_engine.verify(frame)

        last_status = {
            "label": label,
            "confidence": float(conf),
            "timestamp": datetime.now().isoformat()
        }

        # Guardar intrusos cada 5s
        now = time.time()
        if label == "Intruso" and bbox is not None and now - last_log > 5:
            filename = guardar_intruso(frame, bbox)
            log_detection("Intruso", conf, filename)
            last_log = now

        # Dibujar cuadro
        if bbox:
            x, y, w, h = bbox
            color = (0,255,0) if label=="Autorizado" else (0,0,255)
            cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)

        cv2.putText(frame, f"{label} {conf:.2f}", (20,40),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 2)

        _, buffer = cv2.imencode(".jpg", frame)

        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
               buffer.tobytes() + b"\r\n")


# ===============================================================
# RUTAS HTML
# ===============================================================
@app.route("/")
def root():
    return render_template("login.html")

@app.route("/dashboard")
@login_required
def dashboard():
    return render_template("dashboard.html")

@app.route("/historial")
@login_required
def historial():
    return render_template("historial.html")

@app.route("/estadisticas")
@login_required
def estadisticas():
    return render_template("estadisticas.html")

@app.route("/presentacion")
@login_required
def presentacion():
    return render_template("presentacion.html")


@app.route("/video_feed")
@login_required
def video_feed():
    return Response(gen_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame")


# ===============================================================
# ESTADO DEL SISTEMA (OBLIGATORIO)
# ===============================================================
@app.route("/api/status")
@login_required
def api_status():
    return jsonify(last_status)


# ===============================================================
# CAPTURAR FOTO INDIVIDUAL
# ===============================================================
@app.route("/api/captura_unica", methods=["POST"])
@login_required
def captura_unica():
    global last_frame

    data = request.get_json()
    nombre = data.get("nombre")
    tipo = data.get("tipo")

    if not nombre or not tipo:
        return jsonify({"ok": False, "error": "Datos incompletos"})

    # Detectamos rostro
    label, conf, bbox = face_engine.verify(last_frame)
    if bbox is None:
        return jsonify({"ok": False, "error": "No se detectó rostro"})

    x, y, w, h = bbox
    cara = last_frame[y:y+h, x:x+w]

    folder = os.path.join(OUTPUT_AUTORIZADOS, nombre)
    os.makedirs(folder, exist_ok=True)

    filename = f"{tipo}.jpg"
    cv2.imwrite(os.path.join(folder, filename), cara)

    # Recargar reconocimiento
    face_engine.store.embeddings = []
    face_engine.store.names = []
    face_engine.last_box = None
    face_engine.store.load_faces()

    return jsonify({"ok": True})


# ===============================================================
# GUARDAR 3 FOTOS + RECARGAR
# ===============================================================
@app.route("/api/guardar_tres_y_refrescar", methods=["POST"])
@login_required
def guardar_tres_y_refrescar():
    global last_frame

    data = request.get_json()
    nombre = data.get("nombre")

    if not nombre:
        return jsonify({"ok": False, "error": "Nombre requerido"})

    # Detectar rostro
    label, conf, bbox = face_engine.verify(last_frame)
    if bbox is None:
        return jsonify({"ok": False, "error": "No se detectó rostro"})

    x, y, w, h = bbox
    cara = last_frame[y:y+h, x:x+w]

    folder = os.path.join(OUTPUT_AUTORIZADOS, nombre)
    os.makedirs(folder, exist_ok=True)

    for t in ["front", "plus45", "minus45"]:
        cv2.imwrite(os.path.join(folder, f"{t}.jpg"), cara)

    # Recargar motor
    face_engine.store.embeddings = []
    face_engine.store.names = []
    face_engine.last_box = None
    face_engine.store.load_faces()

    return jsonify({"ok": True})


# ===============================================================
# AUTORIZADOS (API)
# ===============================================================
@app.route("/api/autorizados")
@login_required
def api_autorizados():
    lista = []
    for person in os.listdir(OUTPUT_AUTORIZADOS):
        folder = os.path.join(OUTPUT_AUTORIZADOS, person)
        if os.path.isdir(folder):
            lista.append({
                "nombre": person,
                "fotos": sorted(os.listdir(folder))
            })
    return jsonify(lista)


@app.route("/api/eliminar_autorizado", methods=["POST"])
@login_required
def eliminar_autorizado():
    data = request.get_json()
    nombre = data.get("nombre")

    import shutil
    shutil.rmtree(os.path.join(OUTPUT_AUTORIZADOS, nombre), ignore_errors=True)

    face_engine.store.load_faces()
    return jsonify({"ok": True})


@app.route("/data/authorized/<path:fname>")
@login_required
def serve_authorized(fname):
    return send_from_directory(OUTPUT_AUTORIZADOS, fname)


# ===============================================================
# INTRUSOS (API)
# ===============================================================
@app.route("/api/capturas")
@login_required
def api_capturas():
    return jsonify(sorted(os.listdir(OUTPUT_INTRUSOS), reverse=True))


@app.route("/data/intrusos/<path:fname>")
@login_required
def serve_intrusos(fname):
    return send_from_directory(OUTPUT_INTRUSOS, fname)


@app.route("/api/eliminar_intruso", methods=["POST"])
@login_required
def eliminar_intruso():
    data = request.get_json()
    fname = data.get("filename")
    os.remove(os.path.join(OUTPUT_INTRUSOS, fname))
    return jsonify({"ok": True})


@app.route("/api/limpiar_intrusos", methods=["POST"])
@login_required
def limpiar_intrusos():
    for f in os.listdir(OUTPUT_INTRUSOS):
        try:
            os.remove(os.path.join(OUTPUT_INTRUSOS, f))
        except:
            pass
    return jsonify({"ok": True})


# ===============================================================
# EJECUTAR SERVIDOR
# ===============================================================
if __name__ == "__main__":
    app.run(host=Config.HOST, port=Config.PORT, debug=True)
