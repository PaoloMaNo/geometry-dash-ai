import pyautogui
import time

# Seguridad: mover el mouse a la esquina superior izquierda
# detendrá PyAutoGUI
pyautogui.FAILSAFE = True

print("Iniciando prueba de control...")
print("Tienes 5 segundos para seleccionar Geometry Dash.")

time.sleep(5)

for intento in range(5):

    print(f"Salto número {intento + 1}")

    # Presionar la barra espaciadora
    pyautogui.keyDown("space")

    # Mantenerla presionada durante 0.15 segundos
    time.sleep(0.15)

    # Soltar la barra espaciadora
    pyautogui.keyUp("space")

    # Esperar antes del siguiente salto
    time.sleep(1.5)

print("Prueba finalizada.")