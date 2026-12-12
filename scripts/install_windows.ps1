# Uso (PowerShell, dentro de la carpeta FaceLab):  .\scripts\install_windows.ps1
$ErrorActionPreference = "Stop"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# MediaPipe pide 'opencv-contrib-python' (otra variante de OpenCV): se instala sin dependencias
# para mantener una única variante de cv2.
.\.venv\Scripts\python.exe -m pip install --no-deps "mediapipe==1.3.0"
# Si por algún motivo quedó más de una variante de OpenCV, reinstalar solo una:
#   pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
#   pip install opencv-contrib-python-headless
.\.venv\Scripts\python.exe scripts\check_environment.py
