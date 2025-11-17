
# Author: merchan
# Version: 1.0
# Date: 2024-10-20
# Description: A simple example to process video captured by the ESP32-XIAO-S3 or ESP32-CAM-MB in Flask.
# Updated: 2025-08-11

from flask import Flask, render_template, Response, stream_with_context, Request, request
from io import BytesIO

import time
import cv2
import numpy as np
import requests
import torch
import torch.nn.functional as F

app = Flask(__name__)

# IP Address
_URL = 'http://192.168.0.167' # Change to your ESP32 IP address
# Default Streaming Port
_PORT = '81'
# Default streaming route
_ST = '/stream'
SEP = ':'

stream_url = ''.join([_URL,SEP,_PORT,_ST])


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

# Construye un mosaico con varias imágenes BGR.
# Organiza las imágenes en filas y columnas (por defecto 3 columnas).

"""
def make_mosaic(images_bgr, cols=5):
    n = len(images_bgr)
    rows = (n + cols - 1) // cols
    h0, w0 = images_bgr[0].shape[:2]
    target_hw = (h0, w0)
    grid = []
    idx = 0
    for r in range(rows):
        row_imgs = []
        for c in range(cols):
            if idx < n:
                row_imgs.append(ensure_size(images_bgr[idx], target_hw))
            else:
                row_imgs.append(np.zeros((h0, w0, 5), dtype=np.uint8))
            idx += 1
        grid.append(np.hstack(row_imgs))
    return np.vstack(grid)
"""

# Ruido Gaussiano
def add_gaussian_noise(img_bgr, mean=0.0, std=10.0):
    # Añade ruido N(mean, std^2) por canal
    noise = np.random.normal(mean, std, img_bgr.shape).astype(np.float32)
    noisy = img_bgr.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)

# Ruido Speckle
def add_speckle_noise(img_bgr, var=0.01):
    # Speckle: multiplicativo
    noise = np.random.normal(0.0, np.sqrt(var), img_bgr.shape).astype(np.float32)
    noisy = img_bgr.astype(np.float32) + img_bgr.astype(np.float32) * noise
    return np.clip(noisy, 0, 255).astype(np.uint8)

#  Filtros OpenCV 
#  filtro de la mediana
def filter_median(img_bgr, k=3):
    k = max(3, int(k) | 1)  # impar >=3
    return cv2.medianBlur(img_bgr, k)

# filtro blur
def filter_blur(img_bgr, k=3):
    k = max(3, int(k) | 1)
    return cv2.blur(img_bgr, (k, k))

# filtro gaussiano
def filter_gaussian(img_bgr, k=5, sigma=1.0):
    k = max(3, int(k) | 1)
    return cv2.GaussianBlur(img_bgr, (k, k), sigmaX=float(sigma), sigmaY=float(sigma))

# Filtro PyTorch 
# Usamos un kernel Gaussiano 5x5 (convolución 2D) para suavizado 
def filter_torch_gaussian(img_bgr):
    # Convertir a tensor [1, C, H, W]
    img = torch.from_numpy(img_bgr.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    # Kernel gaussiano 5x5 (sigma ~1)
    g = np.array([
        [1, 4, 6, 4, 1],
        [4,16,24,16, 4],
        [6,24,36,24, 6],
        [4,16,24,16, 4],
        [1, 4, 6, 4, 1]
    ], dtype=np.float32)
    g = g / g.sum()
    kernel = torch.from_numpy(g).unsqueeze(0).unsqueeze(0)  # [1,1,5,5]
    # Aplicamos separadamente a cada canal (C=3)
    out_channels = []
    for c in range(3):
        ch = img[:, c:c+1, :, :]  # [1,1,H,W]
        conv = F.conv2d(ch, kernel, padding=2)
        out_channels.append(conv)
    out = torch.cat(out_channels, dim=1)  # [1,3,H,W]
    out = (out.squeeze(0).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    return out

# Bordes 
def edges_sobel(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    sx = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
    sy = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)
    mag = cv2.magnitude(sx.astype(np.float32), sy.astype(np.float32))
    mag = np.clip(mag, 0, 255).astype(np.uint8)
    return cv2.cvtColor(mag, cv2.COLOR_GRAY2BGR)

def edges_canny(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 160)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

def make_canvas_copyto(images_bgr, cols=5):
    """
    Construye un lienzo con las imágenes usando copyTo (equivalente en Python).
    - images_bgr: lista de imágenes BGR
    - cols: número de columnas
    """
    n = len(images_bgr)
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



# Method to capture the video generated from the ESP32-XIAO-S3 mini cam
def video_capture(params):
    res = requests.get(stream_url, stream=True, timeout=10)
    prev_t = time.time()
    fps = 0.0
    alpha = 0.2

    for chunk in res.iter_content(chunk_size=100000):

        if len(chunk) > 100:
            try:
                img_data = BytesIO(chunk)
                frame_bgr = cv2.imdecode(np.frombuffer(img_data.read(), np.uint8), cv2.IMREAD_COLOR)
                if frame_bgr is None:
                    continue

                 # Inyección de ruido controlado
                noisy_gauss = add_gaussian_noise(frame_bgr, mean=params['g_mean'], std=params['g_std'])
                noisy_speck = add_speckle_noise(frame_bgr, var=params['s_var'])

                # Filtros de reducción
                med_g = filter_median(noisy_gauss, k=params['k_med'])
                blur_g = filter_blur(noisy_gauss, k=params['k_blur'])
                gauss_g = filter_gaussian(noisy_gauss, k=params['k_gauss'], sigma=params['sigma_gauss'])

                med_s = filter_median(noisy_speck, k=params['k_med'])
                blur_s = filter_blur(noisy_speck, k=params['k_blur'])
                gauss_s = filter_gaussian(noisy_speck, k=params['k_gauss'], sigma=params['sigma_gauss'])

                # Filtro PyTorch (distinto al kernel de promedio 3x3 del repo base)
                torch_g = filter_torch_gaussian(noisy_gauss)
                torch_s = filter_torch_gaussian(noisy_speck)

                # Bordes (comparativa con y sin suavizado)
                edges_raw = edges_canny(frame_bgr)
                edges_gauss = edges_canny(gauss_g)  # mejor comportamiento tras suavizado
                edges_sobel_raw = edges_sobel(frame_bgr)
                edges_sobel_gauss = edges_sobel(gauss_s)

                # Construir mosaicos comparativos (copyTo equivalente en Python con cv2.copyTo)
                h, w = frame_bgr.shape[:2]
                row1 = [
                    label_image(frame_bgr, "Original"), 
                    label_image(noisy_gauss, "Ruido Gauss"),
                    label_image(noisy_speck, "Ruido Speckle"),
                    label_image(med_g, "Mediana G"),
                    label_image(blur_g, "Blur G")
                    ]
                row2 = [
                    label_image(gauss_g, "Gauss G"),
                    label_image(med_s, "Mediana S"),
                    label_image(blur_s, "Blur S"),
                    label_image(gauss_s, "Gauss S"),
                    label_image(torch_g, "PyTorch G")
                    ]
                row3 = [
                    label_image(torch_s, "PyTorch S"),
                    label_image(edges_raw, "Canny Bordes Raw"),
                    label_image(edges_gauss, "Canny Bordes Gauss"),
                    label_image(edges_sobel_raw, "Sobel  Raw"),
                    label_image(edges_sobel_gauss, "Sobel Gauss")
                    ]
               

                # Unimos por filas (3 columnas)
                mosaic = make_canvas_copyto(
                    [to_bgr(x) for x in (row1 + row2 + row3 )], # + row4 + row5
                    cols=5
                )

               

                (flag, encodedImage) = cv2.imencode(".jpg", mosaic)
                if not flag:
                    continue

                yield(b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + 
                bytearray(encodedImage) + b'\r\n')

            except Exception as e:
                print(e)
                continue


@app.route("/")
def index():
    # Leer parámetros de query con valores por defecto
    g_mean = float(request.args.get('g_mean', 0.0))
    g_std = float(request.args.get('g_std', 15.0))
    s_var = float(request.args.get('s_var', 0.01))
    k_med = int(request.args.get('k_med', 5))
    k_blur = int(request.args.get('k_blur', 5))
    k_gauss = int(request.args.get('k_gauss', 5))
    sigma_gauss = float(request.args.get('sigma_gauss', 1.2))
    return render_template("index.html",
                           g_mean=g_mean, g_std=g_std, s_var=s_var,
                           k_med=k_med, k_blur=k_blur, k_gauss=k_gauss, sigma_gauss=sigma_gauss)

@app.route("/video_stream")
def video_stream():
    # Pasar parámetros actuales al generador de vídeo
    params = {
        'g_mean': float(request.args.get('g_mean', 0.0)),
        'g_std': float(request.args.get('g_std', 15.0)),
        's_var': float(request.args.get('s_var', 0.01)),
        'k_med': int(request.args.get('k_med', 5)),
        'k_blur': int(request.args.get('k_blur', 5)),
        'k_gauss': int(request.args.get('k_gauss', 5)),
        'sigma_gauss': float(request.args.get('sigma_gauss', 1.2)),
    }
    return Response(video_capture(params),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
