
# Author: merchan
# Version: 1.0
# Date: 2024-10-20
# Description: Aplicación Flask para aplicar operaciones morfológicas
#              a imágenes médicas
# Updated: 2025-08-11

from flask import Flask, render_template, Response, stream_with_context, Request, request
from io import BytesIO

#import time
import cv2
import numpy as np
import os
#import requests
#import torch
#import torch.nn.functional as F

app = Flask(__name__)


# Convierte una imagen en escala de grises a formato BGR.
def to_bgr(img):
    if len(img.shape) == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img

# Añade una etiqueta de texto sobre la imagen (nombre del filtro aplicado).
def label_image(img_bgr, text):
    return cv2.putText(img_bgr.copy(), text, (10, 24),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

# Asegura que la imagen tenga el tamaño objetivo.
def ensure_size(img, target_hw):
    h, w = target_hw
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def make_canvas_copyto(images_bgr, cols=3):
    """
    Construye un lienzo con las imágenes usando copyTo (equivalente en Python).
    """
    n = len(images_bgr)
    if n == 0:
        return np.zeros((300,300,3), dtype=np.uint8)
    
    h, w = images_bgr[0].shape[:2]
    rows = (n + cols - 1) // cols

    # Lienzo vacío negro
    canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)

    idx = 0
    for r in range(rows):
        for c in range(cols):
            if idx < n:
                img = ensure_size(images_bgr[idx], (h, w))
                # Región destino en el lienzo
                y, x = r * h, c * w
                # Copiar imagen en la región
                canvas[y:y+h, x:x+w] = img
            idx += 1
    return canvas



# Metodo de operaciones morfológicas
def operacion_morfologica(image_path, k_size):

    frame_bgr= cv2.imread(image_path)

    if frame_bgr is None:
        print(f"Error: No se pudo cargar la imagen {image_path}")
        return None
        
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    original = gray.copy()
    
  
    # Aseguramos que el kernel sea impar
    k = max(3, int(k_size) | 1)
    
    # Creamos el elemento estructurante (kernel) 
    # Usamos MORPH_RECT  rectangular (37x37)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))

    # 1. Erosión 
    erosion = cv2.erode(original, kernel)
    
    # 2. Dilatación
    dilatacion = cv2.dilate(original, kernel)
    
    # 3. Top Hat 
    # (Original - Apertura)
    tophat = cv2.morphologyEx(original, cv2.MORPH_TOPHAT, kernel)
    
    # 4. Black Hat (Cierre - Original)
    blackhat = cv2.morphologyEx(original, cv2.MORPH_BLACKHAT, kernel)
    
    # 5. Imagen Original + (Top Hat - Black Hat) Esta es la operación de realce de contraste
   
    temp = cv2.subtract(tophat, blackhat)
    enhanced = cv2.add(original, temp)

    # Construcción del Mosaico 
    
    # Convertimos todas a BGR para el mosaico
    images = [original, erosion, dilatacion, tophat, blackhat, enhanced]
    images_bgr = [to_bgr(img) for img in images]
    
    # Añadimos etiquetas
    labels = ["Original", "a) Erosion", "b) Dilatacion", 
              "c) Top Hat", "d) Black Hat", "e) Original + (T-B)"]
              
    labeled_images = [label_image(img, txt) for img, txt in zip(images_bgr, labels)]
    
    # Creamos el mosaico (2 filas, 3 columnas)
    mosaic = make_canvas_copyto(labeled_images, cols=3)
    
    return mosaic

    


@app.route("/")
def index():
    """Muestra la página principal con los controles."""
    # Valores por defecto de los parámetros
    k_size = int(request.args.get('k_size', 37))
    img_name = request.args.get('img_name', 'ct_scan.png') # Imagen por defecto
    
    return render_template("index.html",
                           k_size=k_size,
                           img_name=img_name)

@app.route("/morph_stream")
def morph_stream():
    """
    Procesa la imagen seleccionada con el kernel dado y la devuelve
    como un 'stream' de una sola imagen (mosaico).
    """
    # Obtenemos parámetros de la URL
    k_size = int(request.args.get('k_size', 37))
    img_name = request.args.get('img_name', 'ct_scan.png')
    
    # Construimos la ruta a la imagen en la carpeta 'static'
    image_path = os.path.join(app.static_folder, img_name)
    
    # Procesamos la imagen
    mosaic = operacion_morfologica(image_path, k_size)
    
    if mosaic is None:
        # Manejar error si la imagen no se cargó
        mosaic = np.zeros((480, 640, 3), dtype=np.uint8)
        mosaic = label_image(mosaic, f"Error: No se encontro {img_name}")

    # Codificamos el mosaico como JPG
    (flag, encodedImage) = cv2.imencode(".jpg", mosaic)

    if not flag:
        return Response()
        
    # Devolvemos la imagen como un stream (boundary=frame)
    return Response(b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + 
          bytearray(encodedImage) + b'\r\n',
          mimetype="multipart/x-mixed-replace; boundary=frame")
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
