"""
Simulador del salto del cubo (EDO + bisección).

Modelo (y medida hacia arriba desde el suelo, en píxeles):
    dy/dt  = vy
    dvy/dt = -g
Al saltar: y(0) = 0, vy(0) = v0.

Se calibra con dos medidas fáciles de tomar:
    T_VUELO  : tiempo total en el aire de un salto normal (s)
    H_APICE  : altura máxima del salto (px)
Con ellas:  g = 8*H/T^2   y   v0 = 4*H/T.

Idea de la ventana de disparo
-----------------------------
El pico está a una distancia d y se acerca a velocidad |v|. Si se salta cuando faltan
s_a segundos para que el pico llegue al cubo, el cubo sobrevive si, mientras el pico lo
cruza, y(s) >= h_hit (altura de la hitbox del pico). Como y(s) es una parábola, hay dos
raíces s1 < s2 de y(s) = h_hit. Con delta = (ancho_pico + ancho_cubo)/|v|:

        s1  <=  s_a  <=  s2 - delta

Esa es la VENTANA DE DISPARO. Saltar en su centro maximiza el margen de error.
Las raíces se calculan integrando la EDO con RK4 (o Euler, para comparar) y bisección.
"""
import math
from metodos_numericos import rk4, euler, biseccion, error_relativo

# Valores iniciales aproximados: AJÚSTALOS con tus pruebas.
T_VUELO_S = 0.55            # tiempo en el aire de un salto normal
H_APICE_BLOQUES = 2.0       # altura máxima del salto, en "bloques" (1 bloque ~ alto de un pico)
FACTOR_HITBOX_ALTO = 0.5    # la hitbox del pico es más baja que su dibujo
FACTOR_HITBOX_ANCHO = 0.4   # y más angosta


def parametros_salto(t_vuelo, h_apice):
    g = 8.0 * h_apice / t_vuelo ** 2
    v0 = 4.0 * h_apice / t_vuelo
    return g, v0


def altura(s, v0, g, metodo=rk4, pasos=16):
    """Altura del cubo s segundos después de saltar, integrando la EDO numéricamente."""
    if s <= 0:
        return 0.0
    _, Y = metodo(lambda t, y: [y[1], -g], [0.0, v0], 0.0, s, pasos)
    return float(Y[-1, 0])


def raices_altura(h_hit, v0, g, metodo=rk4, pasos=16):
    """Instantes s1 < s2 en que y(s) = h_hit, por bisección sobre la trayectoria simulada."""
    s_apice = v0 / g
    f = lambda s: altura(s, v0, g, metodo, pasos) - h_hit
    s1 = biseccion(f, 0.0, s_apice, tol=1e-7)
    s2 = biseccion(f, s_apice, 2.0 * s_apice, tol=1e-7)
    return s1, s2


def ventana_disparo(velocidad_px_s, ancho_px, alto_px,
                    t_vuelo=T_VUELO_S, h_apice_bloques=H_APICE_BLOQUES,
                    metodo=rk4, pasos=16):
    """
    Devuelve (s_min, s_max, s_centro) en segundos antes de la llegada del pico,
    o None si no existe ventana (obstáculo demasiado ancho o alto para un salto).
    El bloque se estima con el alto del pico detectado (un pico mide ~1 bloque).
    """
    v = abs(velocidad_px_s)
    if v <= 0:
        return None
    bloque = alto_px
    h_apice = h_apice_bloques * bloque
    h_hit = FACTOR_HITBOX_ALTO * alto_px
    if h_hit >= h_apice:
        return None
    g, v0 = parametros_salto(t_vuelo, h_apice)
    s1, s2 = raices_altura(h_hit, v0, g, metodo, pasos)
    delta = (FACTOR_HITBOX_ANCHO * ancho_px + bloque) / v
    s_min, s_max = s1, s2 - delta
    if s_max < s_min:
        return None
    return s_min, s_max, 0.5 * (s_min + s_max)


def _raices_analiticas(h_hit, v0, g):
    disc = math.sqrt(v0 * v0 - 2.0 * g * h_hit)
    return (v0 - disc) / g, (v0 + disc) / g


if __name__ == "__main__":
    # Validación: método numérico vs solución analítica (semanas 2 y 13).
    alto, ancho, v = 40.0, 40.0, 420.0
    g, v0 = parametros_salto(T_VUELO_S, H_APICE_BLOQUES * alto)
    h_hit = FACTOR_HITBOX_ALTO * alto
    a1, a2 = _raices_analiticas(h_hit, v0, g)
    print(f"g = {g:.1f} px/s^2   v0 = {v0:.1f} px/s   raíces analíticas: {a1:.5f} s, {a2:.5f} s\n")
    print(f"{'método':<8}{'pasos':>6}{'error rel. s1':>16}{'error rel. s2':>16}")
    for nombre, m in (("Euler", euler), ("RK4", rk4)):
        for pasos in (8, 32, 128):
            try:
                s1, s2 = raices_altura(h_hit, v0, g, m, pasos)
                print(f"{nombre:<8}{pasos:>6}{error_relativo(s1, a1):>16.2e}{error_relativo(s2, a2):>16.2e}")
            except ValueError:
                # Euler acumula error y la trayectoria simulada nunca vuelve a bajar de h_hit
                print(f"{nombre:<8}{pasos:>6}{'sin raíz (el método falla)':>32}")
    w = ventana_disparo(v, ancho, alto)
    print("\nVentana de disparo (s antes de la llegada del pico):")
    if w:
        print(f"  mínimo {w[0]:.3f}  máximo {w[1]:.3f}  centro {w[2]:.3f}  "
              f"-> margen total {1000 * (w[1] - w[0]):.0f} ms")
    else:
        print("  no existe ventana para este obstáculo")
