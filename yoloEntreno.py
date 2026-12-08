import os
import sys
import subprocess

# Evita el error de OpenMP duplicado típico de Anaconda en Windows
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import torch
from ultralytics import YOLO

if __name__ == "__main__":
    dispositivo = 0 if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo seleccionado: {'GPU CUDA 0' if dispositivo == 0 else 'CPU'}")

    # Partimos de pesos preentrenados (transfer learning): con ~150 imágenes desde cero no converge bien
    modelo = YOLO("yolo26n.pt")

    modelo.train(
        data="dataLegos.yaml",
        epochs=300,
        imgsz=640,
        pretrained=True,
        name="train",  # Guarda siempre en runs/detect/train/weights/best.pt
        exist_ok=True,
        device=dispositivo,
    )

    print(f"Modelo entrenado para la interfaz: {modelo.trainer.best}")

    # Evaluar con imágenes y etiquetas de prueba
    modelo.val(data="dataLegos.yaml", split="test", device=dispositivo)

    # Guardar imágenes con las detecciones dibujadas
    modelo.predict(source="test/images", conf=0.25, save=True, device=dispositivo)