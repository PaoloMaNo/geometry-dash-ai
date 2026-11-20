import cv2
import mss
import numpy as np

# Iniciar capturador
capturador = mss.mss()

# Seleccionar monitor principal
monitor = capturador.monitors[1]

# Tomar una captura inicial
imagen = capturador.grab(monitor)

frame = np.array(imagen)
frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

print("Selecciona con el mouse la zona de juego.")
print("Presiona ENTER para confirmar.")

# Seleccionar región de interés (ROI)
roi = cv2.selectROI(
    "Seleccionar zona de Geometry Dash",
    frame,
    showCrosshair=True,
    fromCenter=False
)

# Guardar coordenadas
x, y, ancho, alto = roi

cv2.destroyAllWindows()

print("Zona seleccionada:")
print("X:", x)
print("Y:", y)
print("Ancho:", ancho)
print("Alto:", alto)

# Mostrar únicamente la zona seleccionada
while True:

    imagen = capturador.grab(monitor)

    frame = np.array(imagen)
    frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    zona_juego = frame[y:y+alto, x:x+ancho]

    cv2.imshow("Geometry Dash - Zona de analisis", zona_juego)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()