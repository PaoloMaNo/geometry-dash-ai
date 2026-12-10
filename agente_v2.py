"""
Agente v2 de Geometry Dash: visión (OpenCV) + métodos numéricos del curso.

MODO = "regla"     -> salta usando la ventana de disparo del simulador (EDO RK4 + bisección)
MODO = "registrar" -> TÚ juegas; se guardan datos en datos/registro_*.csv para entrenar
MODO = "modelo"    -> salta según la regresión logística entrenada con entrenar_modelo.py

Mejoras sobre agente.py
  1. Velocidad por mínimos cuadrados sobre las últimas N posiciones (en vez de 2 puntos).
  2. Decisión por TIEMPO de llegada (distancia / velocidad), no por una distancia fija:
     sigue funcionando si cambia la velocidad del nivel.
  3. pyautogui.PAUSE = 0: por defecto pyautogui espera 0.1 s tras cada keyDown/keyUp,
     lo que arruinaba la precisión del salto. La tecla se suelta sin bloquear el bucle.
  4. Distancia recorrida estimada con integración numérica (trapecio) al terminar.
"""
import csv
import os
import time
from collections import deque
from functools import lru_cache

import cv2
import mss
import numpy as np
import pyautogui

from metodos_numericos import pendiente_minimos_cuadrados, trapecio
from simulador_salto import ventana_disparo
from entrenar_modelo import sigmoide, CARACTERISTICAS

# ============================ CONFIGURACIÓN ============================
MODO = "regla"                  # "regla" | "registrar" | "modelo"
REGION = {"left": 456, "top": 255, "width": 559, "height": 310}
POSICION_CUBO = 180             # x del FRENTE del cubo dentro de la región (ajústalo con calibrar.py)
VENTANA_MUESTRAS = 6            # posiciones usadas para la recta de mínimos cuadrados
VELOCIDAD_MIN = 50              # px/s: por debajo se ignora (ruido)
SALTO_MAX_PX = 80               # si la posición cambia más que esto, es otro obstáculo
COOLDOWN_S = 0.55               # no volver a saltar mientras está en el aire
TIEMPO_TECLA_S = 0.06           # cuánto se mantiene presionada la barra espaciadora
RUTA_MODELO = "modelo.npz"
# =======================================================================

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True


@lru_cache(maxsize=512)
def _ventana(vel_redondeada, ancho, alto):
    """Cachea la simulación: la velocidad del nivel es casi constante, así que casi siempre hay acierto."""
    return ventana_disparo(float(vel_redondeada), float(ancho), float(alto))


def detectar_obstaculos(frame):
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    bordes = cv2.Canny(gris, 80, 160)
    contornos, _ = cv2.findContours(bordes, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    obstaculos = []
    for c in contornos:
        area = cv2.contourArea(c)
        per = cv2.arcLength(c, True)
        aprox = cv2.approxPolyDP(c, 0.04 * per, True)
        x, y, w, h = cv2.boundingRect(c)
        if 3 <= len(aprox) <= 8 and area > 80 and 15 < w < 110 and 20 < h < 120 and x > POSICION_CUBO:
            obstaculos.append((x, y, w, h))
    return obstaculos


def cargar_modelo():
    m = np.load(RUTA_MODELO)
    if list(m["caracteristicas"]) != CARACTERISTICAS:
        raise SystemExit("El modelo se entrenó con otras características; vuelve a entrenarlo.")
    return m["w"], m["mu"], m["sigma"], float(m["umbral"])


def iniciar_teclado():
    from pynput import keyboard   # solo hace falta en modo "registrar"
    estado = {"espacio": 0.0}

    def al_presionar(k):
        if k == keyboard.Key.space:
            estado["espacio"] = 1.0

    def al_soltar(k):
        if k == keyboard.Key.space:
            estado["espacio"] = 0.0

    oyente = keyboard.Listener(on_press=al_presionar, on_release=al_soltar)
    oyente.start()
    return estado, oyente


def main():
    modelo = cargar_modelo() if MODO == "modelo" else None
    teclado, oyente, archivo, escritor = None, None, None, None
    if MODO == "registrar":
        teclado, oyente = iniciar_teclado()
        os.makedirs("datos", exist_ok=True)
        ruta = time.strftime("datos/registro_%Y%m%d_%H%M%S.csv")
        archivo = open(ruta, "w", newline="")
        escritor = csv.writer(archivo)
        escritor.writerow(["t"] + CARACTERISTICAS + ["tecla"])
        print(f"Registrando en {ruta}. Juega tú; el agente NO presiona teclas.")

    historial = deque(maxlen=VENTANA_MUESTRAS)   # (tiempo, x) del obstáculo más cercano
    rapidez = []                                 # (tiempo, |v|) para integrar la distancia
    tecla_abajo, soltar_en, ultimo_salto, saltos = False, 0.0, -1e9, 0
    inicio = time.perf_counter()
    print(f"Modo: {MODO}. Presiona Q en la ventana de captura para salir.")

    try:
        with mss.mss() as captura:
            while True:
                imagen = np.array(captura.grab(REGION))
                ahora = time.perf_counter()          # marca de tiempo justo tras capturar
                frame = cv2.cvtColor(imagen, cv2.COLOR_BGRA2BGR)
                vista = frame.copy()

                obstaculos = detectar_obstaculos(frame)
                velocidad = t_llegada = distancia = None
                ancho = alto = 0

                if obstaculos:
                    x, y, ancho, alto = min(obstaculos, key=lambda o: o[0])
                    if historial and abs(x - historial[-1][1]) > SALTO_MAX_PX:
                        historial.clear()            # apareció otro obstáculo
                    historial.append((ahora, x))
                    if len(historial) >= 3:
                        ts, xs = zip(*historial)
                        v = pendiente_minimos_cuadrados(ts, xs)
                        if v < -VELOCIDAD_MIN:
                            velocidad = v
                            distancia = x - POSICION_CUBO
                            t_llegada = distancia / abs(v)
                            rapidez.append((ahora - inicio, abs(v)))
                    cv2.rectangle(vista, (x, y), (x + ancho, y + alto), (0, 0, 255), 2)
                else:
                    historial.clear()

                # ----------------------------- decisión -----------------------------
                decidir = False
                if velocidad is not None and MODO == "regla":
                    ven = _ventana(int(round(abs(velocidad) / 10.0) * 10), int(ancho), int(alto))
                    if ven is not None:
                        decidir = t_llegada <= ven[2]            # centro de la ventana
                        cv2.putText(vista, f"ventana {ven[0]:.2f}-{ven[1]:.2f}s", (10, 75),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                    else:
                        cv2.putText(vista, "sin ventana de salto", (10, 75),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                elif velocidad is not None and MODO == "modelo":
                    w, mu, sigma, umbral = modelo
                    xvec = np.array([t_llegada, distancia, velocidad, ancho, alto], dtype=float)
                    p = float(sigmoide(w[0] + ((xvec - mu) / sigma) @ w[1:]))
                    decidir = p >= umbral
                    cv2.putText(vista, f"P(saltar)={p:.2f}", (10, 75),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                elif velocidad is not None and MODO == "registrar":
                    escritor.writerow([f"{ahora - inicio:.4f}", f"{t_llegada:.4f}", f"{distancia:.1f}",
                                       f"{velocidad:.1f}", ancho, alto, int(teclado["espacio"])])

                # ------------------------------ control ------------------------------
                if MODO != "registrar":
                    if decidir and not tecla_abajo and (ahora - ultimo_salto) > COOLDOWN_S:
                        pyautogui.keyDown("space")
                        tecla_abajo, soltar_en, ultimo_salto = True, ahora + TIEMPO_TECLA_S, ahora
                        saltos += 1
                        print(f"SALTO {saltos}: dist={distancia:.0f}px  v={velocidad:.0f}px/s  "
                              f"t_llegada={t_llegada:.3f}s")
                    if tecla_abajo and ahora >= soltar_en:
                        pyautogui.keyUp("space")
                        tecla_abajo = False

                if velocidad is not None:
                    cv2.putText(vista, f"v={velocidad:.0f}px/s  t={t_llegada:.3f}s", (10, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                cv2.putText(vista, f"MODO: {MODO}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.line(vista, (POSICION_CUBO, 0), (POSICION_CUBO, REGION["height"]), (255, 255, 0), 1)
                cv2.imshow("AGENTE v2", vista)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        if tecla_abajo:
            pyautogui.keyUp("space")
        if oyente:
            oyente.stop()
        if archivo:
            archivo.close()
        cv2.destroyAllWindows()
        if rapidez:
            t, r = zip(*rapidez)
            print(f"\nDistancia recorrida estimada (integral de |v| dt, trapecio): {trapecio(t, r):.0f} px")
        print(f"Saltos: {saltos} | Duración: {time.perf_counter() - inicio:.1f} s")


if __name__ == "__main__":
    main()
