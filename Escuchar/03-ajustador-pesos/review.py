"""Aprueba o rechaza una muestra antes de que entre al entrenamiento."""
import argparse, os
from pathlib import Path
import psycopg
from dotenv import load_dotenv
load_dotenv(Path(__file__).with_name('.env')); DB=os.environ['DATABASE_URL']
p=argparse.ArgumentParser(); p.add_argument('--id',required=True); p.add_argument('--status',choices=['approved','rejected'],required=True); a=p.parse_args()
with psycopg.connect(DB) as c, c.cursor() as q:
 q.execute("UPDATE oaf_samples SET status=%s WHERE id=%s",(a.status,a.id))
 if q.rowcount != 1: raise SystemExit('No se encontró esa muestra.')
print(f'Muestra {a.id}: {a.status}')
