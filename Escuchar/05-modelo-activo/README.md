# 05-modelo-activo

Esta es la única aplicación que activa el modelo OAF entrenado. Lee el modelo marcado como activo en PostgreSQL, escucha un segundo, compara el patrón nuevo con los prototipos almacenados y pinta la palabra reconocida con su confianza.

No captura datos de entrenamiento ni ajusta pesos. Para ejecutarla:

```powershell
Copy-Item .env.example .env
python modelo_activo.py
```
