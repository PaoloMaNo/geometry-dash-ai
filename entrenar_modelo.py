"""
Entrena el modelo de decisión "¿saltar ahora?" con regresión logística.

Métodos del curso usados:
  - Newton-Raphson multidimensional (semana 5): w <- w - H^{-1} g
        g = gradiente de la pérdida, H = su Jacobiana (la Hessiana).
  - Gauss-Seidel / SOR (semanas 6-7): resuelve H d = g en cada iteración de Newton.
        H es simétrica definida positiva (gracias a la regularización), así que converge.
  - Número de condición (semana 7): se reporta antes y después de estandarizar.

Uso:
    python entrenar_modelo.py --demo                 # prueba con datos sintéticos
    python entrenar_modelo.py datos/registro_*.csv   # con tus partidas registradas
"""
import argparse
import csv
import glob
import numpy as np
from metodos_numericos import gauss_seidel, numero_condicion

CARACTERISTICAS = ["t_llegada", "distancia", "velocidad", "ancho", "alto"]
DELTA_ETIQUETA = 0.05   # s: etiqueta 1 si la tecla se presiona dentro de este lapso
T_AIRE = 0.5            # s: se ignoran los frames mientras el cubo ya está en el aire


def sigmoide(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


# ------------------------------------------------------------------ datos
def cargar_csv(rutas):
    """Un archivo = una partida. Devuelve una lista de partidas (cada una, lista de dicts)."""
    partidas = []
    for ruta in rutas:
        with open(ruta, newline="") as f:
            filas = []
            for r in csv.DictReader(f):
                try:
                    filas.append({k: float(r[k]) for k in ["t"] + CARACTERISTICAS + ["tecla"]})
                except (ValueError, KeyError):
                    continue   # fila incompleta (sin velocidad aún)
            if filas:
                partidas.append(filas)
    return partidas


def construir_dataset(partidas):
    """Etiqueta cada frame: 1 si el humano presiona la tecla en los próximos DELTA_ETIQUETA s."""
    X, y = [], []
    for filas in partidas:
        t = np.array([r["t"] for r in filas])
        tecla = np.array([r["tecla"] for r in filas])
        subidas = t[1:][(tecla[1:] == 1) & (tecla[:-1] == 0)]
        for r in filas:
            if r["tecla"] == 1:
                continue
            if np.any((subidas > r["t"] - T_AIRE) & (subidas <= r["t"])):
                continue   # ya saltó hace poco: el agente tampoco decide en el aire
            etiqueta = 1.0 if np.any((subidas >= r["t"]) & (subidas <= r["t"] + DELTA_ETIQUETA)) else 0.0
            X.append([r[c] for c in CARACTERISTICAS])
            y.append(etiqueta)
    return np.array(X, dtype=float), np.array(y, dtype=float)


def datos_sinteticos(n_saltos=80, seed=0):
    """Partidas falsas para probar el pipeline: un humano que salta ~0.20 s antes de la llegada."""
    rng = np.random.default_rng(seed)
    filas, t = [], 0.0
    for _ in range(n_saltos):
        ancho = float(rng.choice([30, 40, 70]))
        alto = 40.0
        v = -420.0 + rng.normal(0, 8)
        x, t_salto = 559.0, None
        llegada = (x - 180.0) / abs(v)
        t_salto = t + llegada - rng.normal(0.20, 0.02)
        while x > 180:
            dt = 1 / 60 + rng.normal(0, 0.002)
            t += dt
            x += v * dt
            v_med = v + rng.normal(0, 25)
            dist = x - 180.0
            tecla = 1.0 if t_salto <= t <= t_salto + 0.08 else 0.0
            filas.append({"t": t, "t_llegada": dist / abs(v_med), "distancia": dist,
                          "velocidad": v_med, "ancho": ancho, "alto": alto, "tecla": tecla})
        t += rng.uniform(0.8, 1.5)   # tramo sin obstáculos
    return [filas]


# ------------------------------------------------------------ entrenamiento
def entrenar_newton(X, y, lam=1.0, peso_pos=1.0, tol=1e-8, max_iter=50, omega=1.0, verbose=True):
    """
    X ya incluye la columna de unos (sesgo). Pérdida: log-verosimilitud negativa ponderada
    + (lam/2)|w|^2 (sin penalizar el sesgo). Cada paso de Newton resuelve H d = g.
    """
    n, m = X.shape
    w = np.zeros(m)
    pesos = np.where(y == 1, peso_pos, 1.0)
    R = lam * np.eye(m)
    R[0, 0] = 0.0
    for it in range(1, max_iter + 1):
        p = sigmoide(X @ w)
        g = X.T @ (pesos * (p - y)) + R @ w
        H = X.T @ (X * (pesos * p * (1 - p))[:, None]) + R + 1e-9 * np.eye(m)
        d, iters, ok = gauss_seidel(H, g, omega=omega)
        if not ok:
            d = np.linalg.solve(H, g)   # respaldo si Gauss-Seidel no converge
        w = w - d
        if verbose:
            print(f"  Newton it {it:2d}: |paso| = {np.linalg.norm(d):.2e}   "
                  f"(Gauss-Seidel: {iters} it, cond(H) = {numero_condicion(H):.1e})")
        if np.linalg.norm(d) < tol:
            break
    return w


def evaluar(p, y, umbral):
    pred = p >= umbral
    tp = np.sum(pred & (y == 1)); fp = np.sum(pred & (y == 0)); fn = np.sum(~pred & (y == 1))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archivos", nargs="*")
    ap.add_argument("--demo", action="store_true", help="usa datos sintéticos")
    ap.add_argument("--salida", default="modelo.npz")
    ap.add_argument("--omega", type=float, default=1.0, help="1.0 = Gauss-Seidel, 1<omega<2 = SOR")
    args = ap.parse_args()

    if args.demo:
        partidas = datos_sinteticos()
    else:
        rutas = [r for patron in args.archivos for r in sorted(glob.glob(patron))]
        if not rutas:
            raise SystemExit("Indica archivos CSV o usa --demo")
        partidas = cargar_csv(rutas)

    # Separación temporal (no aleatoria): las últimas partidas/tramos validan.
    todas = [fila for p in partidas for fila in p]
    corte = int(0.75 * len(todas))
    X_ent, y_ent = construir_dataset([todas[:corte]])
    X_val, y_val = construir_dataset([todas[corte:]])
    print(f"Entrenamiento: {len(y_ent)} frames ({int(y_ent.sum())} positivos) | "
          f"Validación: {len(y_val)} frames ({int(y_val.sum())} positivos)")
    if y_ent.sum() == 0:
        raise SystemExit("No hay saltos en los datos de entrenamiento")

    # Efecto de estandarizar sobre el condicionamiento (semana 7).
    # Las columnas constantes (desviación 0) se excluyen solo de este diagnóstico.
    mu, sigma = X_ent.mean(axis=0), X_ent.std(axis=0)
    activas = sigma > 1e-12
    sigma[~activas] = 1.0
    uno = np.ones((len(X_ent), 1))
    Xb = np.hstack([uno, X_ent[:, activas]])
    Xs = np.hstack([uno, (X_ent - mu) / sigma])
    print(f"cond(X^T X) sin estandarizar: {numero_condicion(Xb.T @ Xb):.2e}")
    print(f"cond(X^T X) estandarizado   : {numero_condicion(Xs[:, np.r_[True, activas]].T @ Xs[:, np.r_[True, activas]]):.2e}\n")

    peso_pos = float((y_ent == 0).sum() / y_ent.sum())   # compensa el desbalance de clases
    print(f"Peso de la clase 'saltar': {peso_pos:.1f}")
    w = entrenar_newton(Xs, y_ent, peso_pos=peso_pos, omega=args.omega)

    # Elegir el umbral con mayor F1 en validación
    Xv = np.hstack([np.ones((len(X_val), 1)), (X_val - mu) / sigma])
    pv = sigmoide(Xv @ w)
    mejor = max(np.arange(0.05, 0.96, 0.05), key=lambda u: evaluar(pv, y_val, u)[2])
    prec, rec, f1 = evaluar(pv, y_val, mejor)
    print(f"\nUmbral elegido: {mejor:.2f} | validación: precisión {prec:.2f}, recall {rec:.2f}, F1 {f1:.2f}")
    print("Pesos (características estandarizadas):")
    for nombre, valor in zip(["sesgo"] + CARACTERISTICAS, w):
        print(f"  {nombre:<10}{valor:>9.3f}")

    np.savez(args.salida, w=w, mu=mu, sigma=sigma, umbral=mejor, caracteristicas=CARACTERISTICAS)
    print(f"\nModelo guardado en {args.salida}")


if __name__ == "__main__":
    main()
