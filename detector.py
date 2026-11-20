
import cv2
import mss
import numpy as np

# =================================
# 1. CONFIGURACION
# =================================

capturador = mss.mss()
monitor = capturador.monitors[1]

X = 456
Y = 255
ANCHO = 559
ALTO = 310

print("GEOMETRY DASH AI")
print("Detector de obstaculos iniciado.")
print("Presiona Q para salir.")

# =================================
# 2. BUCLE PRINCIPAL
# =================================

while True:

    imagen = capturador.grab(monitor)

    frame = np.array(imagen)

    frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGRA2BGR
    )

    zona = frame[
        Y:Y + ALTO,
        X:X + ANCHO
    ]

    # Crear copia para dibujar
    resultado = zona.copy()

    # =================================
    # 3. PROCESAMIENTO
    # =================================

    gris = cv2.cvtColor(
        zona,
        cv2.COLOR_BGR2GRAY
    )

    # Detectar bordes
    bordes = cv2.Canny(gris, 80, 160)

    # Buscar contornos
    contornos, jerarquia = cv2.findContours(
        bordes,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # =================================
    # 4. IDENTIFICAR POSIBLES PICOS
    # =================================

    cantidad = 0

    for contorno in contornos:

        area = cv2.contourArea(contorno)

        x, y, w, h = cv2.boundingRect(contorno)

        # Aproximar la forma geometrica
        perimetro = cv2.arcLength(
            contorno,
            True
        )

        aproximacion = cv2.approxPolyDP(
            contorno,
            0.04 * perimetro,
            True
        )

        vertices = len(aproximacion)

        # Filtrar posibles triangulos
        if (
            vertices == 3
            and area > 80
            and 15 < w < 100
            and 20 < h < 120
            and x > 180
        ):

            cantidad += 1

            # Dibujar rectangulo
            cv2.rectangle(
                resultado,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            # Mostrar identificacion
            cv2.putText(
                resultado,
                "POSIBLE PICO",
                (x, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1
            )

    # =================================
    # 5. INFORMACION EN PANTALLA
    # =================================

    cv2.putText(
        resultado,
        f"Posibles obstaculos: {cantidad}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    cv2.imshow(
        "GEOMETRY DASH AI - DETECCION",
        resultado
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()

print("Detector finalizado.")
