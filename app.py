
# Author: vlarobbyk
# Version: 1.0
# Date: 2024-10-20
# Description: A simple example to process video captured by the ESP32-XIAO-S3 or ESP32-CAM-MB in Flask.
# Updated: 2025-08-11

from flask import Flask, render_template, Response, stream_with_context, Request
from io import BytesIO

import time
import cv2
import numpy as np
import requests
#import torch
#import torch.nn.functional as F

app = Flask(__name__)

# IP Address
_URL = 'http://192.168.0.167' # Change to your ESP32 IP address
# Default Streaming Port
_PORT = '81'
# Default streaming route
_ST = '/stream'
SEP = ':'

stream_url = ''.join([_URL,SEP,_PORT,_ST])

# Background subtraction model MOG2
backSub= cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True   );

# Métodos de mejora de iluminacion

# Ecualización de histograma


def equalize_hist_bgr(img_bgr):
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    y_eq = cv2.equalizeHist(y)
    return cv2.cvtColor(cv2.merge([y_eq, cr, cb]), cv2.COLOR_YCrCb2BGR)

# CLAHE (Contrast Limited Adaptive Histogram Equalization).

def clahe_bgr(img_bgr, clip=2.0, tiles=(8, 8)):
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tiles)
    y_clahe = clahe.apply(y)
    return cv2.cvtColor(cv2.merge([y_clahe, cr, cb]), cv2.COLOR_YCrCb2BGR)

# Corrección Gamma.
def gamma_correction(img_bgr, gamma=1.5):
    inv = 1.0 / max(gamma, 1e-6)
    table = np.array([(i / 255.0) ** inv * 255 for i in range(256)]).astype('uint8')
    return cv2.LUT(img_bgr, table)

# Inserta el valor de FPS en la imagen original.
def put_fps(frame_bgr, fps):
    txt = f"FPS: {fps:.1f}"
    return cv2.putText(frame_bgr, txt, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

# Convierte una imagen en escala de grises a formato BGR.
def to_bgr(img):
    if len(img.shape) == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img

# Asegura que la imagen tenga el tamaño objetivo.
def ensure_size(img, target_hw):
    h, w = target_hw
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

# Construye un mosaico con varias imágenes BGR.
# Organiza las imágenes en filas y columnas (por defecto 3 columnas).

def make_mosaic(images_bgr, cols=3):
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
                row_imgs.append(np.zeros((h0, w0, 3), dtype=np.uint8))
            idx += 1
        grid.append(np.hstack(row_imgs))
    return np.vstack(grid)


# Method to capture the video generated from the ESP32-XIAO-S3 mini cam
def video_capture():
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

                # FPS
                now = time.time()
                dt = max(now - prev_t, 1e-6)
                inst_fps = 1.0 / dt
                fps = alpha * inst_fps + (1 - alpha) * fps
                prev_t = now

                # Background Subtraction
                fgMask = backSub.apply(frame_bgr)
                _, fgMask_bin = cv2.threshold(fgMask, 200, 255, cv2.THRESH_BINARY)
                foreground_bgr = cv2.bitwise_and(frame_bgr, frame_bgr, mask=fgMask_bin)

                # Filtros
                hist_eq_bgr = equalize_hist_bgr(frame_bgr)
                clahe_img_bgr = clahe_bgr(frame_bgr, clip=2.5, tiles=(8, 8))
                gamma_bgr = gamma_correction(frame_bgr, gamma=1.6)

                # Paneles
                mask_bgr = to_bgr(fgMask_bin)
                gray_bgr = to_bgr(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY))
                orig_with_fps = put_fps(frame_bgr.copy(), fps)

                h, w = orig_with_fps.shape[:2]
                imgs = [orig_with_fps, mask_bgr, foreground_bgr, hist_eq_bgr, clahe_img_bgr, gamma_bgr]
                mosaic = make_mosaic([ensure_size(to_bgr(i), (h, w)) for i in imgs], cols=3)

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
    return render_template("index.html")


@app.route("/video_stream")
def video_stream():
    return Response(video_capture(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

if __name__ == "__main__":
    app.run(debug=False)

