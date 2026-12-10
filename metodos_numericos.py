"""
Métodos numéricos del curso, implementados desde cero (solo NumPy para arreglos).

Semana 2  : errores            -> error_relativo
Semana 4  : bisección, Newton  -> biseccion, newton_raphson
Semana 6-7: Gauss-Seidel, SOR  -> gauss_seidel (omega=1 es Gauss-Seidel, 1<omega<2 es SOR)
Semana 7  : número de condición-> numero_condicion
Semana 9  : mínimos cuadrados  -> pendiente_minimos_cuadrados
Semana 10 : diferenciación     -> derivada_atras
Semana 11 : integración        -> trapecio, simpson
Semana 13 : EDO                -> euler, rk4
"""
import numpy as np


# ---------------------------------------------------------------- errores
def error_relativo(aproximado, exacto):
    if exacto == 0:
        return abs(aproximado - exacto)
    return abs((aproximado - exacto) / exacto)


# ------------------------------------------------- diferenciación numérica
def derivada_atras(x, t):
    """Diferencia finita hacia atrás con los dos últimos puntos: (x_n - x_{n-1}) / dt."""
    return (x[-1] - x[-2]) / (t[-1] - t[-2])


def pendiente_minimos_cuadrados(t, x):
    """
    Velocidad como pendiente de la recta x = a + m t ajustada por mínimos cuadrados.
    Ecuaciones normales con t centrado (mejor condicionamiento):
        m = sum((t - t_med)(x - x_med)) / sum((t - t_med)^2)
    Mucho menos sensible al ruido de un solo frame que la diferencia de dos puntos.
    """
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    if len(t) < 2:
        raise ValueError("se necesitan al menos 2 puntos")
    tc = t - t.mean()
    den = float(np.sum(tc * tc))
    if den == 0.0:
        raise ValueError("todos los tiempos son iguales")
    return float(np.sum(tc * (x - x.mean())) / den)


# ------------------------------------------------------------- EDO (PVI)
def euler(f, y0, t0, tf, n):
    """Euler explícito. f(t, y) -> vector. Devuelve (t, Y) con Y de forma (n+1, dim)."""
    h = (tf - t0) / n
    t = np.linspace(t0, tf, n + 1)
    Y = np.zeros((n + 1, len(y0)))
    Y[0] = y0
    for i in range(n):
        Y[i + 1] = Y[i] + h * np.asarray(f(t[i], Y[i]), dtype=float)
    return t, Y


def rk4(f, y0, t0, tf, n):
    """Runge-Kutta de orden 4 clásico."""
    h = (tf - t0) / n
    t = np.linspace(t0, tf, n + 1)
    Y = np.zeros((n + 1, len(y0)))
    Y[0] = y0
    for i in range(n):
        ti, yi = t[i], Y[i]
        k1 = np.asarray(f(ti, yi), dtype=float)
        k2 = np.asarray(f(ti + h / 2, yi + h / 2 * k1), dtype=float)
        k3 = np.asarray(f(ti + h / 2, yi + h / 2 * k2), dtype=float)
        k4 = np.asarray(f(ti + h, yi + h * k3), dtype=float)
        Y[i + 1] = yi + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, Y


# --------------------------------------------------- ecuaciones no lineales
def biseccion(f, a, b, tol=1e-10, max_iter=200):
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError("f(a) y f(b) deben tener signos opuestos")
    for _ in range(max_iter):
        c = 0.5 * (a + b)
        fc = f(c)
        if fc == 0 or 0.5 * (b - a) < tol:
            return c
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    return 0.5 * (a + b)


def newton_raphson(f, df, x0, tol=1e-10, max_iter=50):
    x = x0
    for _ in range(max_iter):
        d = df(x)
        if d == 0:
            raise ZeroDivisionError("derivada nula")
        x_nuevo = x - f(x) / d
        if abs(x_nuevo - x) < tol:
            return x_nuevo
        x = x_nuevo
    return x


# ---------------------------------------------------- integración numérica
def trapecio(t, y):
    """Trapecio compuesto con pasos NO uniformes (los frames no llegan a intervalos iguales)."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(t) < 2:
        return 0.0
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(t)))


def simpson(y, h):
    """Simpson 1/3 compuesto con paso uniforme h. Requiere un número par de intervalos."""
    n = len(y) - 1
    if n % 2 != 0 or n < 2:
        raise ValueError("Simpson necesita un número par de intervalos")
    return float(h / 3 * (y[0] + y[-1] + 4 * np.sum(y[1:-1:2]) + 2 * np.sum(y[2:-1:2])))


# ------------------------------------------------ sistemas lineales iterativos
def gauss_seidel(A, b, x0=None, tol=1e-10, max_iter=5000, omega=1.0):
    """
    Gauss-Seidel (omega = 1) o SOR (1 < omega < 2). Devuelve (x, iteraciones, convergió).
    Converge si A es diagonalmente dominante o simétrica definida positiva (0 < omega < 2).
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(b)
    if np.any(np.diag(A) == 0):
        raise ValueError("la diagonal de A no puede tener ceros")
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    for k in range(1, max_iter + 1):
        x_ant = x.copy()
        for i in range(n):
            s = A[i, :i] @ x[:i] + A[i, i + 1:] @ x[i + 1:]
            x[i] = (1 - omega) * x[i] + omega * (b[i] - s) / A[i, i]
        if np.linalg.norm(x - x_ant, np.inf) < tol * max(1.0, np.linalg.norm(x, np.inf)):
            return x, k, True
    return x, max_iter, False


def numero_condicion(A):
    """cond(A) en norma 2. Un valor grande (>1e8 aprox.) indica un sistema mal condicionado."""
    return float(np.linalg.cond(np.asarray(A, dtype=float)))
