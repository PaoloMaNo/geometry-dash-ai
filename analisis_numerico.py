
import cv2
import mss
import numpy as np
import time

# ==========================================
# 1. CONFIGURACION DE LA CAPTURA
# ==========================================

capturador = mss.mss()
monitor = capturador.monitors[1]

# Coordenadas de Geometry Dash Steam
X = 456
Y = 255
ANCHO = 559
ALTO = 310

# Posicion aproximada del cubo dentro de la zona
POSICION_CUBO = 180

# Variables para diferenciacion numerica
posicion_anterior = None
tiempo_anterior = None

# Control de impresion en terminal
ultimo_reporte = 0

print("GEOMETRY DASH AI")
print("ANALISIS NUMERICO INICIADO")
print("Metodo: Diferencias finitas hacia adelante")
print("Presiona Q para salir.")

# ==========================================
# 2. BUCLE PRINCIPAL
# ==========================================

while True:

    tiempo_actual = time.perf_counter()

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

    resultado = zona.copy()

    # ======================================
    # 3. DETECCION DE POSIBLES PICOS
    # ======================================

    gris = cv2.cvtColor(
        zona,
        cv2.COLOR_BGR2GRAY
    )

    bordes = cv2.Canny(
        gris,
        80,
        160
    )

    contornos, jerarquia = cv2.findContours(
        bordes,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    obstaculos = []

    for contorno in contornos:

        area = cv2.contourArea(contorno)

        x, y, w, h = cv2.boundingRect(contorno)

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

        if (
            vertices == 3
            and area > 80
            and 15 < w < 100
            and 20 < h < 120
            and x > POSICION_CUBO
        ):

            obstaculos.append(x)

    # ======================================
    # 4. SELECCION DEL OBSTACULO MAS CERCANO
    # ======================================

    velocidad = None
    distancia = None

    if len(obstaculos) > 0:

        posicion_actual = min(obstaculos)

        distancia = posicion_actual - POSICION_CUBO

        cv2.rectangle(
            resultado,
            (posicion_actual, 0),
            (posicion_actual + 5, ALTO),
            (0, 255, 0),
            2
        )

        # ==================================
        # 5. DIFERENCIACION NUMERICA
        # ==================================

        if (
            posicion_anterior is not None
            and tiempo_anterior is not None
        ):

            dt = tiempo_actual - tiempo_anterior

            desplazamiento = (
                posicion_actual - posicion_anterior
            )

            # Evitar divisiones entre cero
            if dt > 0:

                # Diferencia finita hacia adelante
                velocidad = desplazamiento / dt

                # Evitar mezclar dos obstaculos diferentes
                if abs(desplazamiento) > 80:
                    velocidad = None

        # Guardar datos para la siguiente iteracion
        posicion_anterior = posicion_actual
        tiempo_anterior = tiempo_actual

    else:

        posicion_anterior = None
        tiempo_anterior = None

    # ======================================
    # 6. MOSTRAR RESULTADOS
    # ======================================

    if velocidad is not None:

    # ==================================
    # 6. CALCULO DEL TIEMPO DE LLEGADA
    # ==================================

     if velocidad < -1:

        tiempo_llegada = distancia / abs(velocidad)

        cv2.putText(
            resultado,
            f"Velocidad: {velocidad:.1f} px/s",
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2
        )

        cv2.putText(
            resultado,
            f"Tiempo: {tiempo_llegada:.3f} s",
            (10, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 0),
            2
        )

        if tiempo_actual - ultimo_reporte >= 0.5:

            print(
                f"Distancia: {distancia:.1f} px | "
                f"Velocidad: {velocidad:.1f} px/s | "
                f"Tiempo: {tiempo_llegada:.3f} s"
            )

            ultimo_reporte = tiempo_actual
    cv2.imshow(
        "GEOMETRY DASH AI - ANALISIS NUMERICO",
        resultado
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()

print("Analisis finalizado.")
