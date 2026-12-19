# Escuchar

`Escuchar` es la primera capa del proyecto: reconoce un vocabulario básico a partir de patrones acústicos propios. No intenta comprender conversaciones completas ni utiliza Whisper como motor de reconocimiento. El objetivo es aprender, de forma controlada, la relación entre una palabra etiquetada —por ejemplo `hola`— y su huella acústica.

Cada módulo funciona en un momento distinto. Esto permite capturar datos hoy, revisarlos otro día, entrenar cuando haya suficientes ejemplos y usar un modelo aprobado sin alterar el aprendizaje durante la escucha en vivo.

```text
Micrófono
   │
   ▼
01-capturador-oaf ──► muestras pendientes ──► 03-ajustador-pesos
                                                     │ aprobar / rechazar
                                                     ▼
                                             muestras aprobadas
                                                     │
                                                     ▼
                                              02-entrenador-oaf
                                                     │
                                              modelo OAF activo
                                                     │
                                                     ▼
                                           05-modelo-activo
```

## Módulos

### `analizador-acustico`

Es la aplicación de visualización y medición acústica original. Muestra pico/frecuencia dominante, brillo, volumen en dBFS, ZCR, energía, RMS global y centroide espectral. Su propósito es observar la señal y validar que el micrófono entrega datos útiles.

No aprende palabras ni modifica pesos. Es la referencia para entender qué sucede acústicamente al pronunciar una muestra.

### `oido-asr-core`

Es el núcleo común de características y modelos. Contiene el formato **OAF v1** (*Oído Acoustic Features*), que transforma el audio en una secuencia de frames de 15 ms.

Cada frame OAF contiene 21 valores compactos:

- RMS en dBFS.
- Tasa de cruces por cero (ZCR).
- Centroide espectral.
- Pico espectral dominante.
- Frecuencia de roll-off al 85 %.
- 16 bandas de energía espectral logarítmica.

OAF guarda una secuencia temporal, no una única fila. Una pronunciación de `hola` puede tener decenas de frames; esa secuencia es el patrón que se compara y aprende. El módulo también conserva el prototipo de un futuro modelo CTC para la capa de lenguaje más avanzada, pero la capa actual usa OAF.

### `01-capturador-oaf`

Se usa para crear el conjunto de datos. Graba durante un intervalo definido, extrae su secuencia OAF y la guarda en un archivo comprimido `.npz`. En PostgreSQL crea una fila en `oaf_samples` con estado `pending`.

Entrada: micrófono, etiqueta y duración.

Salida: patrón OAF + metadatos de la etiqueta, sin entrenamiento.

```powershell
cd .\01-capturador-oaf
python capture.py --label hola --seconds 1.5
```

Capture varias muestras por palabra, con pausas, tonos, distancias y días distintos. Inicialmente conviene un vocabulario pequeño y estable: `hola`, `sí`, `no`, `grabar`, `parar`.

### `03-ajustador-pesos`

Este módulo protege la calidad del conjunto de datos y permite experimentar sin perder historial.

`review.py` cambia una muestra de `pending` a `approved` o `rejected`. Solo las aprobadas pueden entrar al entrenamiento. Sirve para eliminar ruido, palabras mal etiquetadas, silencios o capturas defectuosas.

```powershell
python review.py --id UUID_DE_LA_MUESTRA --status approved
```

`weights.py` no reentrena el modelo: crea una nueva configuración de decisión con otro umbral de confianza y desactiva la configuración previa. El modelo y los pesos anteriores siguen en PostgreSQL para poder auditar o volver atrás.

```powershell
python weights.py --threshold 0.70
```

### `02-entrenador-oaf`

Se ejecuta manualmente cuando existen suficientes muestras aprobadas. Agrupa los patrones por etiqueta, reescala cada secuencia a una duración comparable y calcula un prototipo medio por palabra. Luego guarda el archivo del modelo y registra una corrida en `oaf_training_runs`.

Entrada: muestras OAF aprobadas.

Salida: modelo de prototipos OAF activo, pesos y trazabilidad de la corrida.

```powershell
cd .\02-entrenador-oaf
python train.py
```

Entrenar de nuevo no borra datos: crea una versión nueva del modelo y la marca como activa. La aplicación de escucha siempre usa solo la versión activa.

### `04-pantalla-escucha`

Es la aplicación de **pruebas acústicas**. Escucha un segundo, genera OAF y almacena la secuencia en `oaf_test_samples` y en un archivo `.npz`. No requiere etiquetas, no modifica las muestras de entrenamiento y no usa el modelo activo. Sirve para conservar casos reales y analizarlos más tarde.

```powershell
cd .\04-pantalla-escucha
python screen.py
```

### `05-modelo-activo`

Es la aplicación final de esta primera capa. Carga el modelo OAF marcado como activo, captura un segundo de micrófono, genera OAF, compara el patrón con los prototipos aprendidos y escribe en pantalla la palabra más cercana con su confianza.

No guarda muestras de entrenamiento, no ajusta pesos y no entrena. Solo registra un evento de reconocimiento para análisis posterior.

```powershell
cd .\05-modelo-activo
python modelo_activo.py
```

Si la confianza queda por debajo del umbral activo, muestra `[no reconocido]`. Esto evita afirmar una palabra cuando el modelo no tiene evidencia suficiente.

### `oido-db`

Proporciona PostgreSQL y define el historial de datos. Sus tablas principales son:

| Tabla | Propósito |
|---|---|
| `word_labels` | Catálogo de palabras permitidas. |
| `oaf_samples` | Patrones OAF capturados y su estado de revisión. |
| `oaf_training_runs` | Cada ejecución manual de entrenamiento. |
| `oaf_models` | Ruta del modelo, pesos, versión activa e historial. |
| `oaf_test_samples` | Pruebas acústicas almacenadas sin afectar el entrenamiento. |
| `oaf_recognition_events` | Resultados de la escucha en vivo. |
| `comparison_rounds` | Comparaciones CC/CD/DC/DD de capas posteriores. |

### `oido-learning` y `oido-stt`

Estos módulos pertenecen a la siguiente etapa de investigación. `oido-learning` gestiona comparación, recompensas y snapshots de pesos; `oido-stt` usa Whisper como validador externo para contrastar resultados. No son necesarios para el ciclo básico OAF y no sustituyen al reconocedor propio.

## Ciclo de trabajo recomendado

1. Capture entre 15 y 30 ejemplos de una misma palabra.
2. Revise y apruebe solamente las muestras limpias y bien etiquetadas.
3. Repita el proceso para cada palabra del vocabulario inicial.
4. Ejecute el entrenamiento manualmente.
5. Ajuste el umbral de confianza si el modelo reconoce demasiado o demasiado poco.
6. Use `04-pantalla-escucha` para guardar pruebas separadas cuando lo necesite.
7. Abra `05-modelo-activo` y pruebe palabras conocidas con el modelo aprendido.
8. Revise los fallos, capture más ejemplos y vuelva a entrenar cuando usted lo decida.

## Preparación común

Cada aplicación usa PostgreSQL. Copie su `.env.example` a `.env` dentro de cada carpeta y configure el mismo `DATABASE_URL`.

```powershell
Copy-Item .env.example .env
```

Instale las dependencias del núcleo:

```powershell
pip install -r .\oido-asr-core\requirements.txt
pip install sounddevice psycopg[binary] python-dotenv
```

Antes de usar OAF en una base existente, aplique `oido-db\migrations\003_oaf_layers.sql`.

## Límites de esta capa

Esta capa está diseñada para palabras y comandos de vocabulario cerrado. Todavía no interpreta frases libres ni significado. La capa futura de comprensión podrá reutilizar las palabras, la confianza y los eventos aprendidos aquí, pero tendrá un modelo y propósito distintos.
