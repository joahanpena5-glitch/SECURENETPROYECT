import os, time, pickle, logging
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2, VGG16, ResNet50
from tensorflow.keras.layers import (
    GlobalAveragePooling2D, Dropout, Dense, BatchNormalization
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import AdamW 
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from config import Config
from utils import ensure_dir
from face_store import FaceStore

log = logging.getLogger("Train")

def build_backbone(name, input_shape):
    """
    Devuelve el modelo base y el tensor de salida intermedio (sin capas superiores).
    Si el modelo no se encuentra, usa MobileNetV2 como alternativa.
    """
    if name == "VGG16":
        base = VGG16(weights="imagenet", include_top=False, input_shape=input_shape)
    elif name == "ResNet50":
        base = ResNet50(weights="imagenet", include_top=False, input_shape=input_shape)
    elif name == "MobileFaceNet":
        # Sustituto compatible: MobileNetV2
        base = MobileNetV2(weights="imagenet", include_top=False, input_shape=input_shape)
    else:
        base = MobileNetV2(weights="imagenet", include_top=False, input_shape=input_shape)

    # Congelar pesos del backbone
    for layer in base.layers:
        layer.trainable = False

    # Capas adicionales para estabilidad con movimiento
    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)        # 🔹 Normalización: ayuda con iluminación y movimiento
    x = Dropout(0.3)(x)                # 🔹 Regularización contra sobreajuste
    x = Dense(512, activation='relu')(x)  # 🔹 Representación más fuerte
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    return base, x

def train():
    ensure_dir(Config.MODELS_DIR)
    shape = (Config.MODEL_INPUT, Config.MODEL_INPUT, 3)
    batch, epochs = 16, 12

    datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2,
        rotation_range=8,
        zoom_range=0.08,
        width_shift_range=0.08,
        height_shift_range=0.08,
        shear_range=0.05,
        horizontal_flip=True
    )

    train_gen = datagen.flow_from_directory(
        Config.DATASET_DIR,
        target_size=shape[:2],
        batch_size=batch,
        subset="training"
    )
    val_gen = datagen.flow_from_directory(
        Config.DATASET_DIR,
        target_size=shape[:2],
        batch_size=batch,
        subset="validation"
    )

    labels = list(train_gen.class_indices.keys())
    if len(labels) < 2:
        log.error("⚠️ Se requieren al menos 2 clases en data/datasets/.")
        return False

    base, x = build_backbone(Config.MODEL_BACKBONE, shape)

    # Capa de salida final
    out = Dense(len(labels), activation="softmax")(x)
    model = Model(inputs=base.input, outputs=out)
    
    optimizer = AdamW(learning_rate=1e-3, weight_decay=1e-5)

    model.compile(optimizer=optimizer, loss="categorical_crossentropy", metrics=["accuracy"])


    log.info(f"🚀 Entrenando {Config.MODEL_BACKBONE} con {len(labels)} clases…")
    hist = model.fit(train_gen, validation_data=val_gen, epochs=epochs, verbose=1)
    val_acc = float(max(hist.history["val_accuracy"]))

    # Guardar modelo y etiquetas
    ts = time.strftime("%Y%m%d_%H%M%S")
    model_path = os.path.join(Config.MODELS_DIR, f"model_{Config.MODEL_BACKBONE}_{ts}.h5")
    labels_path = os.path.join(Config.MODELS_DIR, f"labels_{Config.MODEL_BACKBONE}_{ts}.pkl")

    model.save(model_path)
    with open(labels_path, "wb") as f:
        pickle.dump(labels, f)

    # Registrar en la base de datos
    store = FaceStore()
    store.register_model(Config.MODEL_BACKBONE, ts, val_acc, model_path, labels_path)

    log.info(f"✅ Guardado modelo en {model_path} (val_acc={val_acc:.3f})")
    return True

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    train()
