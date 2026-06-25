#!/usr/bin/env python3
import socket
import threading
import json
import csv
import os
import signal
import time
from datetime import datetime
from datetime import timezone
from pathlib import Path

# --- Configuration ---
HOST = "0.0.0.0"  # Listen on all interfaces
PORT = 8266       # Must match ESP32 server port
RUN_DURATION_SEC = 2 * 60 * 60  # 2 hours

# --- Path Setup ---
# This file lives in ingest/. sensor_data.csv is written to the shared
# top-level data/ folder, where ml/run_predictions.py and web/app.py both
# read it from.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data")
CSV_PATH = os.path.join(DATA_DIR, "sensor_data.csv")

CSV_FIELDS = [
    "received_at",
    "timestamp",
    "device",
    "temperature",
    "humidity",
    "soil_moisture",
    "air_quality_raw",
    "wind_speed",
    "rain_mm",
    "pulses",
    "rain_count",
    "raw_json"
]

server_socket = None
stop_event = threading.Event()

# --- CSV Write Function ---
def append_csv_row(row: dict):
    os.makedirs(DATA_DIR, exist_ok=True)
    write_header = not Path(CSV_PATH).exists()
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

# --- Client Handler ---
def handle_client(conn: socket.socket, addr):
    print(f"[INFO] Client connected: {addr}")
    buffer = ""
    conn.settimeout(1.0)
    try:
        while not stop_event.is_set():
            try:
                data = conn.recv(4096)
                if not data:
                    print(f"[INFO] Client {addr} closed connection.")
                    break
                buffer += data.decode("utf-8", errors="replace")
            except socket.timeout:
                continue
            except ConnectionResetError:
                print(f"[WARN] Connection reset by {addr}")
                break

            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"[WARN] JSON decode error: {e} -- line: {line[:100]}")
                    continue

                if isinstance(payload, dict) and payload.get("command", "").upper() == "STOP":
                    print(f"[INFO] STOP command received from {addr}. Ending session.")
                    try:
                        conn.sendall(b"ACK_STOP\n")
                    except Exception:
                        pass
                    stop_event.set()
                    break

                now = datetime.now(timezone.utc).isoformat(sep=" ", timespec="seconds")
                row = {
                    "received_at": now,
                    "timestamp": payload.get("timestamp", ""),
                    "device": payload.get("device", ""),
                    "temperature": payload.get("temperature", ""),
                    "humidity": payload.get("humidity", ""),
                    "soil_moisture": payload.get("soil_moisture", ""),
                    "air_quality_raw": payload.get("air_quality_raw", ""),
                    "wind_speed": payload.get("wind_speed", ""),
                    "rain_mm": payload.get("rain_mm", ""),
                    "pulses": payload.get("pulses", ""),
                    "rain_count": payload.get("rain_count", ""),
                    "raw_json": line
                }
                append_csv_row(row)
                print(f"[RECV] {addr} | Temp={row['temperature']}°C | Hum={row['humidity']}%")
                try:
                    conn.sendall(b"OK\n")
                except Exception:
                    pass
    finally:
        try:
            conn.close()
        except Exception:
            pass
        print(f"[INFO] Connection closed for {addr}")

# --- Shutdown Functions ---
def shutdown_server():
    print("[INFO] Shutting down server...")
    stop_event.set()
    if server_socket:
        try:
            server_socket.close()
        except Exception:
            pass

def signal_handler(sig, frame):
    print("\n[INFO] Ctrl+C detected. Stopping early...")
    shutdown_server()

# --- Main Server Loop ---
def run_server(host=HOST, port=PORT, runtime_sec=RUN_DURATION_SEC):
    global server_socket
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_socket.bind((host, port))
    server_socket.listen(2)
    server_socket.settimeout(1.0)

    print(f"[START] Listening on {host}:{port}")
    print(f"[START] Writing to {CSV_PATH}")
    print(f"[START] Runtime limit: {runtime_sec / 3600:.1f} hours\n")

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    start_time = time.time()
    threads = []
    try:
        while not stop_event.is_set():
            if time.time() - start_time >= runtime_sec:
                print(f"[INFO] Runtime limit reached ({runtime_sec}s). Stopping.")
                stop_event.set()
                break
            try:
                conn, addr = server_socket.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            t = threading.Thread(target=handle_client, args=(conn, addr), daemon=True)
            t.start()
            threads.append(t)

        for t in threads:
            t.join(timeout=2.0)
    finally:
        shutdown_server()
        print(f"[STOP] Server stopped. Data saved to: {CSV_PATH}")

# --- Entry Point ---
if __name__ == "__main__":
    run_server()
