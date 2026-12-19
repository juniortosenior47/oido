"""Escucha de prueba: guarda OAF sin etiqueta y sin usar el modelo entrenado."""
import os, sys
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import scrolledtext
import numpy as np
import psycopg
import sounddevice as sd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'oido-asr-core'))
from oaf import extract, FEATURE_VERSION

load_dotenv(Path(__file__).with_name('.env'))
DB = os.environ['DATABASE_URL']
TESTS = Path(__file__).with_name('tests')

root = tk.Tk(); root.title('Escuchar — captura de pruebas OAF'); root.geometry('700x400')
status = tk.StringVar(value='Listo para escuchar una prueba.')
tk.Label(root, textvariable=status, font=('Segoe UI', 14)).pack(pady=12)
history = scrolledtext.ScrolledText(root, height=14, font=('Consolas', 10)); history.pack(fill='both', expand=True, padx=12)

def listen_and_store():
    status.set('Escuchando 1 segundo...')
    root.update_idletasks()
    audio = sd.rec(16_000, samplerate=16_000, channels=1, dtype='float32'); sd.wait()
    features = extract(audio[:, 0]); TESTS.mkdir(exist_ok=True)
    path = TESTS / f'prueba_{datetime.now():%Y%m%d_%H%M%S_%f}.npz'
    np.savez_compressed(path, features=features)
    with psycopg.connect(DB) as conn, conn.cursor() as cur:
        cur.execute("INSERT INTO oaf_test_samples(feature_version,feature_path,frame_count,feature_count) VALUES(%s,%s,%s,%s) RETURNING id", (FEATURE_VERSION, str(path), len(features), features.shape[1]))
        sample_id = cur.fetchone()[0]
    history.insert(tk.END, f'{datetime.now():%H:%M:%S}  prueba {sample_id}\n  {len(features)} frames OAF guardados\n')
    history.see(tk.END); status.set('Prueba almacenada. El modelo no fue usado.')

tk.Button(root, text='Escuchar y guardar prueba', command=listen_and_store, font=('Segoe UI', 15)).pack(pady=12)
root.mainloop()
