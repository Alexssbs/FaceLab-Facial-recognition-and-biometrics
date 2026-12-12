# Compatibilidad de dependencias (verificada el 07-12-2026)

## Decisión: motor ONNX, sin TensorFlow ni PyTorch
Se fija `DEEPFACE_BACKEND_ENGINE=onnx` **antes de importar deepface** (lo hace `core/` y los scripts).

| Hallazgo (verificado) | Consecuencia |
|---|---|
| DeepFace 0.0.105 ya no instala TensorFlow por defecto (solo con el extra `[tensorflow]`). | No se necesita. |
| Con TensorFlow 2.22 el modelo **DeepFace original falla**: `LocallyConnected2D` ya no existe tras TF 2.12. | Se usa el motor ONNX, donde el modelo DeepFace (4096-d) sí funciona. |
| Bajo ONNX funcionan DeepFace/Facenet/Facenet512, MTCNN, RetinaFace, YOLO-face y el anti-spoofing MiniFASNet, **sin TensorFlow ni torch** (probado bloqueando su importación). | Se evitan los conflictos TF/Keras/NumPy/protobuf. |
| El backend `mediapipe` de DeepFace usa `mp.solutions.face_detection`, ausente en MediaPipe ≥ 0.10.30 (también 1.x). La 0.10.21 sí lo tiene pero exige `protobuf<5` y `numpy<2`. | Adaptador propio con la API **Tasks** (`FaceDetector`, BlazeFace short-range). Modelo `.tflite` descargado una vez a `models/`. |
| OpenCV: deepface/retina-face piden `opencv-contrib-python-headless`, mediapipe pide `opencv-contrib-python`, ultralytics `opencv-python`. | Una sola variante (headless); mediapipe se instala con `--no-deps`; no se usa ultralytics. |
| El YOLO de rostros lo trae DeepFace (yolov8n-face y otros, exportados a ONNX), no es un YOLO genérico. | Licencias de esos pesos: GPL-3.0 (derronqi/yolov8-face, akanametov/yolo-face). |

## Qué está probado y dónde
Probado en el entorno de desarrollo (Linux, Python 3.12, DeepFace 0.0.105, onnxruntime 1.31) con las imágenes de prueba
oficiales del repositorio de DeepFace: ver `scripts/smoke_test_models.py` (10/11 OK).
**Pendiente en Windows/Python 3.13**: se verificó que existen wheels cp313/win_amd64 de todas las dependencias, pero
no se ha ejecutado allí. **MediaPipe (Tasks) no se ha ejecutado en ningún entorno** (sin acceso a la descarga del modelo).

## Reserva metodológica
El modelo "DeepFace" bajo ONNX es la versión portada por los autores de la librería; debe citarse como
"DeepFace (pesos ONNX de la librería deepface)" y no como reproducción exacta del entrenamiento original de Facebook.
