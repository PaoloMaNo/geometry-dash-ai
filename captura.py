import cv2
import mss
import numpy as np

# Iniciar la captura de pantalla
capturador = mss.mss()

# Seleccionar el monitor principal
monitor = capturador.monitors[1]

print("Capturando pantalla...")
print("Presiona Q para cerrar.")

while True:

    # Capturar pantalla
    imagen = capturador.grab(monitor)

    # Convertir la captura en una matriz
    frame = np.array(imagen)

    # Convertir de BGRA a BGR
    frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    # Mostrar la captura
    cv2.imshow("Geometry Dash AI - Vision", frame)

    # Salir si se presiona Q
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Cerrar ventanas
cv2.destroyAllWindows()