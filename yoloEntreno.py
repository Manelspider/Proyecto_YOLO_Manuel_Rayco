import os
import sys
import subprocess

import cv2
from ultralytics import YOLO

if __name__ == "__main__":
    modelo = YOLO("yolo26n.yaml")

    modelo.train(
        data="dataLegos.yaml",
        epochs=100,
        imgsz=640,
        pretrained=False,
    )

    print(f"Modelo entrenado para la interfaz: {modelo.trainer.best}")

    # Evaluar con imágenes y etiquetas de prueba
    modelo.val(data="dataLegos.yaml", split="test")

    # Guardar imágenes con las detecciones dibujadas
    modelo.predict(source="test/images", conf=0.25, save=True)