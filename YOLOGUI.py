import argparse
from pathlib import Path

import gradio as gr
from ultralytics import YOLO
import cv2


def detectar(img, conf):
    # Llamo al modelo, le digo que NO me dibuje cajitas con una probabilidad menor que conf
    results = model.predict(source=img, conf=conf, save=False, verbose=False)

    # Cojo la primera imagen
    print(results)
    result = results[0]
    boxes = result.boxes  # Esto son las cajas...

    # Selecciono la imagen generada
    imagen = result.plot()  # Esta imagen contiene las cajas ya metidas!
    imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB) # Con esto cambio el orden de colores de BGR a RGB
    # SI quitáis esta linea de arriba veréis la imagen como en "azul". Es por una librería de Python
    # Que usa YOLO por debajo, que representa las imagenes en BGR en vez de en RGB.

    num_objetos = len(result.boxes) # boxes es un array de todas las cajas que se han identificado

    if num_objetos == 0:
        mensaje = "No se ha detectado ningún objeto."
    else:
        mensaje = f"Se han detectado {num_objetos} objetos."



    return imagen, mensaje


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interfaz para el modelo YOLO entrenado.")
    parser.add_argument(
        "pesos",
        nargs="?",
        type=Path,
        default=Path("runs") / "detect" / "train" / "weights" / "best.pt",
        help="Ruta al archivo best.pt generado durante el entrenamiento.",
    )
    args = parser.parse_args()
    if not args.pesos.is_file():
        parser.error(
            f"No se encuentra el modelo {args.pesos}. Entrena primero y pasa la ruta de best.pt."
        )

    model = YOLO(str(args.pesos))
    demo = gr.Interface(
        fn=detectar,
        inputs=[
            gr.Image(type="filepath"),
            gr.Slider(0.05, 0.9, value=0.1, step=0.05, label="Confianza mínima"),
        ],
        outputs=[
            gr.Image(label="Resultado"),
            gr.Textbox(label="¿Cuántos objetos hemos detectado?"),
        ],
        title="YOLO",
        description="Sube una imagen para detectar objetos con tu modelo entrenado.",
    )
    demo.launch(share=True)
