<div align="center">

# FaceLab

### Facial Recognition & Biometrics Laboratory

**Laboratorio visual de reconocimiento facial, detección de rostros y evaluación de seguridad biométrica.**

<p>
  <img alt="Python 3.13" src="https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white" />
  <img alt="PySide6" src="https://img.shields.io/badge/PySide6-Qt%206-41CD52?style=flat-square&amp;logo=qt&amp;logoColor=white" />
  <img alt="ONNX Runtime" src="https://img.shields.io/badge/Inference-ONNX%20Runtime-005CED?style=flat-square" />
  <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=flat-square&amp;logo=opencv&amp;logoColor=white" />
  <img alt="Windows" src="https://img.shields.io/badge/Platform-Windows-0078D4?style=flat-square" />
  <img alt="CPU" src="https://img.shields.io/badge/Execution-CPU-0F766E?style=flat-square" />
</p>

[Características](#características) · [Arquitectura](#arquitectura) · [Instalación](#instalación) · [Datasets](#datasets) · [Uso](#uso) · [Resultados](#resultados) · [Pruebas](#pruebas)

</div>

---

## Acerca del proyecto

FaceLab es una aplicación de escritorio que integra herramientas de visión artificial para explorar, comparar y evaluar modelos faciales preentrenados desde una sola interfaz. Permite trabajar con imágenes locales, visualizar representaciones vectoriales (*embeddings*), medir tiempos de procesamiento, contrastar detectores y analizar las limitaciones de los mecanismos de seguridad biométrica.

Está dirigido a desarrolladores, investigadores y personas interesadas en reconocimiento facial y evaluación reproducible de modelos. No requiere entrenar redes neuronales desde cero ni disponer de una GPU dedicada.

La aplicación está escrita en Python, utiliza PySide6 para la interfaz gráfica y ONNX Runtime para la inferencia a través de DeepFace. MediaPipe emplea su propia API Tasks y el modelo BlazeFace en formato TFLite. Los experimentos son reutilizables desde la interfaz o la terminal.

> [!IMPORTANT]
> FaceLab es una herramienta de experimentación, no un sistema de autenticación certificado. Las decisiones de acceso son simuladas; la aplicación no controla cerraduras ni otros dispositivos físicos. El anti-spoofing no garantiza detectar deepfakes ni verificar la identidad civil de una persona.

## Características

<table>
  <tr>
    <td width="50%"><strong>01 · Verificación facial</strong><br>Comparación 1:1, distancias, umbrales, rostros alineados y visualización de embeddings. Evaluación por pares y registro One-shot.</td>
    <td width="50%"><strong>02 · Arquitecturas faciales</strong><br>DeepFace y FaceNet, tripletas Anchor–Positive–Negative, Triplet Loss ilustrativa, comparación de distancias y proyección PCA.</td>
  </tr>
  <tr>
    <td><strong>03 · Rendimiento</strong><br>Benchmark 1:1 frente a 1:N, galerías configurables y separación entre búsqueda sobre embeddings e inferencia completa.</td>
    <td><strong>04 · Detectores faciales</strong><br>MTCNN, YOLOv8n-face, RetinaFace y BlazeFace. Mosaicos, bounding boxes, landmarks disponibles, métricas de detección y latencia.</td>
  </tr>
  <tr>
    <td><strong>05 · Seguridad biométrica</strong><br>Simulación de acceso por imagen o cámara opcional, anti-spoofing y evaluación exploratoria ante deepfakes.</td>
    <td><strong>06 · Centro de resultados</strong><br>Historial de ejecuciones, tablas, gráficas, configuración y exportación de evidencias en CSV, JSON, PNG, SVG y ZIP.</td>
  </tr>
</table>

El gestor de datasets permite seleccionar una carpeta de datos local, validar imágenes y anotaciones y explorar las muestras. Los procesos largos se ejecutan en hilos de trabajo, con progreso y cancelación cooperativa. Los modelos y embeddings se reutilizan cuando el protocolo lo permite.

## Arquitectura

```mermaid
flowchart TD
    U[Interfaz gráfica PySide6] --> W[Hilos de trabajo QThread]
    C[CLI de experimentos] --> E[Experimentos reutilizables]
    W --> E
    E --> D[Adaptadores de datasets]
    E --> F[Núcleo de visión artificial]
    E --> S[Servicios compartidos]
    D --> L[(Datasets locales)]
    F --> O[DeepFace + ONNX Runtime]
    F --> M[MediaPipe Tasks / BlazeFace]
    S --> K[(Caché de embeddings)]
    S --> R[Resultados y visualización]
    R --> X[(CSV / JSON / PNG / SVG)]
    X --> H[Centro de resultados y ZIP]
```

### Flujo de procesamiento facial

```mermaid
flowchart LR
    I[Imagen de entrada] --> D[Detección y alineación]
    D --> E[Extracción de embedding]
    E --> V[Verificación 1:1]
    E --> R[Identificación 1:N]
    T[(Referencias)] --> V
    T --> R
    V --> A[Decisión de coincidencia]
    R --> B[Identidad candidata o desconocida]
```

### Organización del repositorio

```text
FaceLab/
├── main.py                  # Punto de entrada
├── requirements.txt         # Dependencias
├── core/                    # Modelos y motores de procesamiento
├── adapters/
│   └── datasets/            # Lectores y validadores de datos
├── experiments/             # Experimentos independientes de la interfaz
├── services/                # Muestreo, métricas, caché y exportaciones
├── ui/
│   ├── pages/               # Pantallas y módulos
│   ├── widgets/             # Componentes reutilizables
│   ├── workers/             # Hilos de procesamiento
│   └── styles/theme.qss     # Tema visual
├── scripts/                 # Instalación, diagnóstico y CLI
├── tests/                   # Pruebas unitarias, integración e interfaz
├── docs/                    # Documentación técnica
├── datasets/                # Datos locales (no incluidos)
├── models/                  # Pesos locales (no incluidos)
├── cache/                   # Caché local (no incluida)
├── outputs/                 # Resultados locales (no incluidos)
└── logs/                    # Registros locales (no incluidos)
```

Los directorios de ejecución se crean según sea necesario. El código de `adapters/datasets/` sí forma parte del repositorio; no debe confundirse con `datasets/` en la raíz.

## Tecnologías y modelos

| Componente | Tecnología |
|---|---|
| Interfaz | PySide6 / Qt 6, tema QSS |
| Inferencia | DeepFace 0.0.105 y ONNX Runtime |
| Representaciones faciales | DeepFace (4096 dimensiones), FaceNet (128) y FaceNet512 (opcional) |
| Detección facial | MTCNN, RetinaFace, YOLOv8n-face, MediaPipe BlazeFace short-range |
| Anti-spoofing | MiniFASNet a través de DeepFace |
| Datos y operaciones | NumPy, pandas, Pillow, OpenCV |
| Visualización | Matplotlib |
| Validación | pytest y pytest-qt |

La aplicación fija `DEEPFACE_BACKEND_ENGINE=onnx` antes de importar DeepFace. No necesita instalar TensorFlow, PyTorch ni Ultralytics como motores adicionales. Para MediaPipe se utiliza un adaptador propio basado en Tasks, no el antiguo `mp.solutions`.

## Instalación

### Requisitos

- Windows 10/11 y Python 3.13 recomendado (la documentación del proyecto también contempla 3.10–3.12; compruebe la disponibilidad de las dependencias para su plataforma).
- CPU compatible con los paquetes instalados y memoria suficiente para los modelos. No se requiere una GPU dedicada.
- Conexión a Internet para instalar dependencias y obtener los pesos iniciales.
- Datasets locales para los experimentos que los requieren.

### Windows (PowerShell)

Descargue o clone el repositorio y abra PowerShell en la carpeta que contiene `main.py`.

```powershell
.\scripts\install_windows.ps1
```

Si PowerShell bloquea el script, puede habilitarlo solo en la sesión actual (revise el script antes de ejecutarlo):

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\install_windows.ps1
```

### Instalación manual

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps mediapipe==1.3.0
```

> [!NOTE]
> MediaPipe se instala por separado, sin dependencias adicionales, para evitar introducir otra variante de OpenCV. Los requisitos necesarios para ese procedimiento están en `requirements.txt`.

### Diagnóstico y arranque

```powershell
.\.venv\Scripts\python.exe scripts\check_environment.py
.\.venv\Scripts\python.exe main.py
```

Puede iniciar la aplicación antes de disponer de los datasets. Para completar las evaluaciones, configure los datos como se explica a continuación.

## Datasets

FaceLab no incluye fotografías, anotaciones originales ni descargas automáticas de datasets completos. Obtenga las muestras desde las fuentes autorizadas y prepare los catálogos con los formatos indicados. Los adaptadores admiten subconjuntos distintos y advierten si difieren de las cantidades previstas.

| Dataset | Subconjunto de referencia | Uso | Fuente |
|---|---|---|---|
| LFW | 250 imágenes, 50 identidades | Verificación, tripletas e identificación | [Hugging Face](https://huggingface.co/datasets/marcelohaps/lfw) |
| WIDER FACE | 50 imágenes anotadas | Evaluación de detectores | [Hugging Face](https://huggingface.co/datasets/CUHK-CSE/wider_face) |
| CelebA-Spoof | 50 live + 50 spoof | Ataques de presentación | [Hugging Face](https://huggingface.co/datasets/nguyenkhoa/celeba-spoof-for-face-antispoofing-test) |
| Deepfake Identity-Isolated | 50 real + 50 fake (260 × 260) | Evaluación exploratoria de manipulaciones | [Hugging Face](https://huggingface.co/datasets/ThinothW/Deepfake-Identity-Isolated-Dataset-PreP) |

### Estructura de los datos locales

```text
datasets/
├── lfw/
│   ├── train/images/NNN/*.jpg
│   └── metadata.csv
├── wider_face/
│   ├── images/*.jpg
│   ├── annotations.json
│   ├── metadata.csv
│   └── manifest.json
├── celeba_spoof/
│   ├── images/live/*.png
│   ├── images/spoof/*.png
│   ├── metadata.csv
│   └── manifest.json
└── deepfake/
    ├── images/real/*.png
    ├── images/fake/*.png
    ├── metadata.csv
    └── manifest.json
```

También puede indicar una ubicación externa desde **Datasets → Carpeta raíz**. No es necesario modificar el código.

<details>
<summary><strong>Formatos de metadatos y anotaciones</strong></summary>

### LFW

```csv
file_name,label,label_name,identity,image_num,source_filename
images/000/persona_0001.jpg,0,persona,persona,1,persona_0001.jpg
```

Las rutas `images/` y `train/images/` son compatibles. Si no hay un catálogo utilizable, el adaptador reconstruye uno a partir de los nombres de archivos con sufijo numérico. Las filas sin archivo local se filtran y se notifican.

### WIDER FACE

El adaptador lee `annotations.json`. Ejemplo de una anotación ilustrativa:

```json
[
  {
    "image_id": 1,
    "file_name": "images/wider_001.jpg",
    "width": 640,
    "height": 480,
    "category": "single_face",
    "faces": [{"bbox": [100, 120, 80, 90], "invalid": 0}]
  }
]
```

Las cajas de entrada utilizan `[x, y, ancho, alto]` y se convierten internamente a `xyxy`. Las anotaciones inválidas con área positiva se conservan como regiones ignoradas. Las categorías del subconjunto son `single_face`, `multiple_faces`, `small_faces`, `occluded_faces` y `difficult_faces`; son criterios de selección propios, no los niveles oficiales de dificultad.

### CelebA-Spoof y Deepfake

```csv
image_id,file_name,label,class_name,width,height,source_index
1,images/live/live_001.png,0,live,180,250,0
```

Ejemplo correspondiente a CelebA-Spoof. Es fundamental respetar los mapas de etiquetas independientes:

| Dataset | Etiqueta 0 | Etiqueta 1 |
|---|---|---|
| CelebA-Spoof | live | spoof |
| Deepfake | fake | real |

Las rutas son relativas a la carpeta de cada dataset. Los ejemplos anteriores describen el formato, no imágenes incluidas en el repositorio.

</details>

### Validación de los datos

```powershell
.\.venv\Scripts\python.exe scripts\validate_datasets.py
```

Para utilizar una ruta externa:

```powershell
.\.venv\Scripts\python.exe scripts\validate_datasets.py --root "D:\ruta\datasets"
```

El informe de validación se guarda en `outputs/dataset_validation.json`.

## Uso

### Desde la interfaz gráfica

| Módulo | Flujo de trabajo |
|---|---|
| Verificación facial | Seleccionar referencia y prueba, configurar modelo, detector y distancia, ejecutar y observar embeddings y decisión. |
| DeepFace y FaceNet | Seleccionar una tripleta, procesar con ambos modelos y analizar distancias positivas y negativas. |
| Rendimiento | Configurar tamaños de galería y repeticiones; comparar búsqueda 1:1 y 1:N. |
| Detectores faciales | Seleccionar una imagen o ejecutar el conjunto de evaluación; visualizar predicciones y anotaciones. |
| Seguridad biométrica | Simular acceso con imágenes, evaluar CelebA-Spoof o analizar la respuesta del anti-spoofing ante deepfakes. |
| Resultados | Consultar ejecuciones, métricas, figuras y exportar las evidencias seleccionadas. |

### Desde la terminal

Active el entorno virtual o utilice su ejecutable Python directamente. Los siguientes ejemplos suponen que el entorno está activado.

```powershell
.\.venv\Scripts\Activate.ps1
python scripts\run_experiment.py verification --quick
python scripts\run_experiment.py oneshot
python scripts\run_experiment.py architectures --n-triplets 200
python scripts\run_experiment.py performance --gallery-sizes 5 10 25 50 100 200 --repetitions 30
python scripts\run_experiment.py detection
python scripts\run_experiment.py access
python scripts\run_experiment.py antispoofing --protocol redeteccion
python scripts\run_experiment.py antispoofing --protocol directo
python scripts\run_experiment.py deepfake --protocol redeteccion
```

Consulte las opciones disponibles con `python scripts/run_experiment.py --help`. `--quick` reduce el tamaño de algunos experimentos; no modifica todos los protocolos. Puede establecer `--datasets-root`, `--outputs` o `--no-cache` según el caso.

### Seguridad biométrica: simulación de acceso

```mermaid
flowchart TD
    I[Imagen local o cámara opcional] --> D{Rostro válido y único}
    D -->|No| N[Acceso denegado o error]
    D -->|Sí| S{Control anti-spoofing si se exige}
    S -->|No supera el control| N
    S -->|Superado o desactivado| V{Coincidencia de identidad}
    V -->|No| N
    V -->|Sí| A[Acceso permitido simulado]
```

## Resultados

Cada ejecución por lotes genera su propia carpeta, sin sobrescribir las anteriores. Los experimentos de seguridad se organizan además por tipo de evaluación.

```text
outputs/
└── 04_detection/
    └── ID_EJECUCION/
        ├── config.json
        ├── results.csv
        ├── summary.json
        ├── status.json
        ├── errors.csv
        └── figures/
            ├── precision_recall.png
            ├── precision_recall.svg
            ├── latencia.png
            └── ...
```

| Área | Indicadores disponibles según protocolo |
|---|---|
| Verificación | Accuracy, precision, recall, F1, FAR, FRR, distribución de distancias |
| One-shot | Top-1, Top-5 y aceptación mediante umbral |
| Arquitecturas | Dimensiones, ordenamiento de tripletas, distancias, tiempos y PCA |
| Rendimiento | Media, mediana, dispersión, percentil 95 y tiempos por etapa |
| Detección | TP, FP, FN, precision, recall, F1, IoU, AP50 y latencia |
| Seguridad | Matrices de confusión, cobertura, tasas de error y APCER/BPCER/ACER en anti-spoofing |

Las figuras se exportan en PNG a 300 DPI y SVG cuando corresponde. El historial distingue ejecuciones completadas, parciales, canceladas y fallidas. Los resultados parciales conservan los registros disponibles y los errores.

Para comparar dos ejecuciones de clasificación sobre las mismas muestras mediante McNemar:

```powershell
python scripts\compare_runs.py "ruta\RUN_A" "ruta\RUN_B" --metadata datasets\celeba_spoof\metadata.csv
```

## Pruebas

El proyecto incluye pruebas unitarias, de integración con dobles de prueba y de interfaz en modo offscreen. Pueden ejecutarse sin los datasets completos.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Para comprobar la inferencia de modelos reales, utilice imágenes faciales cuyo uso esté autorizado:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_test_models.py --image "ruta\rostro.jpg"
```

Esta prueba puede descargar pesos la primera vez. Consulte `outputs/smoke_test_models.json` para identificar los backends que han superado las comprobaciones. Las pruebas con mocks no sustituyen a una validación real de modelos y no producen resultados de investigación válidos.

## Solución de problemas

<details>
<summary><strong>Varias variantes de OpenCV instaladas</strong></summary>

Ejecute el diagnóstico dentro del entorno virtual. Si detecta varias variantes, elimínelas de ese entorno y reinstale únicamente la variante prevista:

```powershell
python -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
python -m pip install opencv-contrib-python-headless
```

</details>

<details>
<summary><strong>Primera ejecución lenta o pesos no disponibles</strong></summary>

DeepFace obtiene pesos en `~/.deepface/weights`; BlazeFace se guarda en `models/blaze_face_short_range.tflite`. Compruebe la conexión a Internet y las indicaciones del backend. Si un detector no está disponible, revise el estado de la ejecución y sus errores.

</details>

<details>
<summary><strong>MediaPipe sin la API solutions o cámara no disponible</strong></summary>

FaceLab usa el adaptador Tasks para BlazeFace. La ausencia de `mp.solutions` no impide utilizar este adaptador. La cámara es opcional; puede cargar archivos locales. Consulte `logs/facelab.log` y [la documentación de compatibilidad](docs/COMPATIBILIDAD.md) si necesita más información.

</details>

## Limitaciones y uso responsable

- El registro One-shot emplea un extractor preentrenado: no entrena una red con una sola fotografía.
- Los embeddings de distintos modelos no pertenecen necesariamente al mismo espacio. Las distancias absolutas no son comparables directamente entre arquitecturas.
- Los resultados dependen de los datos, umbrales, preprocesamiento y hardware. Los tiempos de un equipo de escritorio no constituyen mediciones sobre hardware embebido.
- BlazeFace short-range está orientado a rostros cercanos. Los landmarks se visualizan cuando están disponibles; WIDER FACE no ofrece ground truth de landmarks en el formato utilizado.
- El AP50 se calcula para la clase facial sobre las detecciones disponibles y queda condicionado por los umbrales de cada detector; no equivale al resultado oficial del benchmark WIDER FACE.
- El anti-spoofing se evalúa como mecanismo de detección de ataques de presentación, no como detector especializado de deepfakes. Las pruebas sobre imágenes estáticas no equivalen a una comprobación de vitalidad en tiempo real.
- Utilice únicamente datos con permiso y finalidad legítima. No publique imágenes de rostros, embeddings, registros privados ni salidas experimentales sin comprobar los permisos y las condiciones de uso correspondientes.

## Referencias y recursos

- [DeepFace — librería Python](https://github.com/serengil/deepface)
- [DeepFace: Closing the Gap to Human-Level Performance in Face Verification (CVPR 2014)](https://www.cv-foundation.org/openaccess/content_cvpr_2014/html/Taigman_DeepFace_Closing_the_2014_CVPR_paper.html)
- [FaceNet: A Unified Embedding for Face Recognition and Clustering (CVPR 2015)](https://www.cv-foundation.org/openaccess/content_cvpr_2015/html/Schroff_FaceNet_A_Unified_2015_CVPR_paper.html)
- [MTCNN: Joint Face Detection and Alignment Using Multitask Cascaded Convolutional Networks](https://arxiv.org/abs/1604.02878)
- [RetinaFace: Single-stage Dense Face Localisation in the Wild](https://arxiv.org/abs/1905.00641)
- [BlazeFace: Sub-millisecond Neural Face Detection on Mobile GPUs](https://arxiv.org/abs/1907.05047)
- [MediaPipe Face Detector](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector)
- [ONNX Runtime](https://onnxruntime.ai/)
- [Qt for Python](https://doc.qt.io/qtforpython-6/)

## Licencias y contribuciones

El código de FaceLab, los modelos preentrenados y los datasets son componentes con condiciones de uso independientes. Consulte las licencias de cada proyecto y de sus pesos antes de redistribuirlos. En particular, los modelos YOLO-face pueden estar sujetos a GPL-3.0 según su procedencia.

Este repositorio no declara una licencia propia hasta que se incluya explícitamente un archivo `LICENSE`. La disponibilidad pública del código no implica automáticamente autorización para redistribuirlo o modificarlo.

Las propuestas de mejora, informes de errores y sugerencias de documentación pueden presentarse mediante Issues y Pull Requests, respetando la licencia aplicable. Al reportar un error, incluya la configuración relevante y evite adjuntar fotografías, credenciales o información personal.

---

<div align="center">
  <strong>FaceLab</strong><br>
  <sub>Computer Vision · Facial Recognition · Reproducible Evaluation</sub>
</div>
