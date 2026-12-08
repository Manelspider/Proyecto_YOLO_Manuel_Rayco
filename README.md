# Proyecto_YOLO_Manuel_Rayco

## Entrenamiento e interfaz

Prepara las imágenes y etiquetas de entrenamiento, validación y prueba según
`dataLegos.yaml` y ejecuta `python yoloEntreno.py`. Al terminar el
entrenamiento se muestra la ruta del modelo `best.pt`.
Se usa la GPU CUDA si está disponible; en caso contrario se utiliza la CPU,
que puede tardar considerablemente más.

Ejecuta la interfaz indicando esa ruta:

```powershell
python YOLOGUI.py "runs\detect\train\weights\best.pt"
```

La carpeta puede cambiar en cada entrenamiento. Usa la ruta mostrada por el
script; si no indicas ninguna, se usa `runs\detect\train\weights\best.pt`.
La interfaz carga los pesos entrenados, no el YAML del dataset.