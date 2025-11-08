"""
Простой сервер для трилатерации по RSSI с использованием FastAPI.
pip install fastapi uvicorn numpy scipy pyserial

uvicorn main:app --host 0.0.0.0 --port 8000
"""

import serial
import re
import numpy as np
from scipy.optimize import least_squares
from fastapi import FastAPI
import threading
import time



port = serial.Serial("COM14", 115200, timeout=1)

# Координаты станций (метры)
stations = {
    "NODE1": (2.2, 0.95, 1.4),
    "NODE2": (0, 1.7, 1.0),
    "NODE3": (0.5, 0, 1.0)
}
stationsPoints = [{"x": v[0], "y": v[1], "z": v[2]} for v in stations.values()]

# ------------------------------------------
# RSSI -> расстояние

A = -45
n = 2.5

def rssi_to_distance(rssi):
    return 10 ** ((A - rssi) / (10 * n))

# ------------------------------------------
# EMA сглаживание

alpha_d = 0.25
distance_ema = {"NODE1": None, "NODE2": None, "NODE3": None}

def smooth_distance(node, d):
    prev = distance_ema[node]
    if prev is None:
        distance_ema[node] = d
    else:
        distance_ema[node] = alpha_d * d + (1 - alpha_d) * prev
    return distance_ema[node]

# ------------------------------------------

def estimate_position(points, distances):
    points = np.array(points)

    def residuals(pos):
        d = np.linalg.norm(points - pos, axis=1)
        return d - distances

    x0 = np.mean(points, axis=0)
    result = least_squares(residuals, x0)
    return result.x.tolist()

# ------------------------------------------
current_position = None
lock = threading.Lock()
# ------------------------------------------
def serial_reader():
    global current_position

    while True:
        line = port.readline().decode(errors="ignore").strip()
        m = re.match(r"Received: (NODE\d+):(-?\d+)", line)
        if not m:
            continue

        node, rssi = m.groups()
        rssi = int(rssi)

        d_raw = rssi_to_distance(rssi)
        d = smooth_distance(node, d_raw)

        if all(distance_ema.values()):
            points = list(stations.values())
            distances = [
                distance_ema["NODE1"],
                distance_ema["NODE2"],
                distance_ema["NODE3"]
            ]

            pos = estimate_position(points, distances)

            with lock:
                current_position = {
                    "stations": stations,
                    "distances": {
                        "NODE1": distances[0],
                        "NODE2": distances[1],
                        "NODE3": distances[2]
                    },
                    "position": {
                        "x": pos[0],
                        "y": pos[1],
                        "z": pos[2]
                    }
                }

        time.sleep(0.01)

# Запуск потока для чтения из последовательного порта
threading.Thread(target=serial_reader, daemon=True).start()

# ------------------------------------------
# API

app = FastAPI()

@app.get("/status")
def status():
    return {"status": "running"}

@app.get("/data")
def get_data():
    with lock:
        if current_position is None:
            return {"detail": "waiting for enough data"}
        return current_position

@app.get("/points")
def get_data():
    with lock:
        if current_position is None:
            return {"points": stationsPoints + [{"x": 0, "y": 0, "z": 0}], "detail": "waiting for enough data"}
        return {"points": stationsPoints + [current_position["position"]]}
