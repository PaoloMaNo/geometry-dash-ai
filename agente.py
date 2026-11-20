import cv2
import mss
import numpy as np
import time
import pyautogui

# ==========================================
# 1. CONFIGURACIÓN DEL AGENTE
# ==========================================
REGION = {
    "left": 456,
    "top": 255,
    "width": 559,
    "height": 310
}

POSICION_CUBO = 180
DISTANCIA_SALTO = 118   # Punto medio entre 130 (muy antes) y 118 (muy tarde)
COOLDOWN_SALTO = 0.55   # Tiempo de un salto normal en el aire

posicion_anterior = None
tiempo_anterior = None
ultimo_salto = 0

pyautogui.FAILSAFE = True

print("GEOMETRY DASH AI - AGENTE AUTÓNOMO INICIADO")
print(f"Distancia de salto configurada: {DISTANCIA_SALTO} px")
print("Presiona Q en la ventana de captura para detener.")

# ==========================================
# 2. BUCLE PRINCIPAL DEL AGENTE
# ==========================================
with mss.mss() as captura:
    while True:
        tiempo_actual = time.perf_counter()

        imagen = np.array(captura.grab(REGION))
        frame = cv2.cvtColor(imagen, cv2.COLOR_BGRA2BGR)
        resultado = frame.copy()

        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        bordes = cv2.Canny(gris, 80, 160)

        contornos, _ = cv2.findContours(
            bordes,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        obstaculos = []

        for contorno in contornos:
            area = cv2.contourArea(contorno)
            perimetro = cv2.arcLength(contorno, True)
            aproximacion = cv2.approxPolyDP(contorno, 0.04 * perimetro, True)
            x, y, w, h = cv2.boundingRect(contorno)

            # Detecta pinchos simples (3-4 vértices) y dobles/triples fusionados (5-8 vértices)
            if 3 <= len(aproximacion) <= 8 and area > 80 and 15 < w < 110 and 20 < h < 120 and x > POSICION_CUBO:
                obstaculos.append((x, y, w, h))

        # Dibujar línea visual de referencia del cubo y del umbral de salto
        cv2.line(resultado, (POSICION_CUBO, 0), (POSICION_CUBO, REGION["height"]), (255, 255, 0), 1)
        cv2.line(resultado, (POSICION_CUBO + DISTANCIA_SALTO, 0), (POSICION_CUBO + DISTANCIA_SALTO, REGION["height"]), (0, 255, 255), 1)

        # ==========================================
        # 3. LÓGICA DE DECISIÓN Y CONTROL
        # ==========================================
        if obstaculos:
            x_obs, y_obs, w_obs, h_obs = min(obstaculos, key=lambda o: o[0])
            posicion_actual = x_obs
            distancia = posicion_actual - POSICION_CUBO

            # Dibujar el obstáculo rastreado
            cv2.rectangle(resultado, (x_obs, y_obs), (x_obs + w_obs, y_obs + h_obs), (0, 0, 255), 2)

            if posicion_anterior is not None and tiempo_anterior is not None:
                dt = tiempo_actual - tiempo_anterior

                if dt > 0:
                    desplazamiento = posicion_actual - posicion_anterior

                    if abs(desplazamiento) < 80:
                        velocidad = desplazamiento / dt

                        if velocidad < -50 and distancia <= DISTANCIA_SALTO and (tiempo_actual - ultimo_salto) > COOLDOWN_SALTO:
                            print(f"¡SALTO! Dist: {distancia:.1f} px | Ancho obs: {w_obs} px | Vel: {velocidad:.1f} px/s")

                            pyautogui.keyDown("space")
                            time.sleep(0.08)
                            pyautogui.keyUp("space")

                            ultimo_salto = time.perf_counter()

            posicion_anterior = posicion_actual
            tiempo_anterior = tiempo_actual

        else:
            posicion_anterior = None
            tiempo_anterior = None

        # ==========================================
        # 4. INTERFAZ GRÁFICA
        # ==========================================
        cv2.putText(
            resultado,
            f"Umbral: {DISTANCIA_SALTO} px",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.imshow("AGENTE AUTONOMO", resultado)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cv2.destroyAllWindows()