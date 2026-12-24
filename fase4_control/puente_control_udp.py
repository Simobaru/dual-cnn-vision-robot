# -*- coding: utf-8 -*-
"""
  =============================================================================
         DASHBOARD DE TELEMETRÍA Y PUENTE DE CONTROL UDP - PYTHON
  =============================================================================
  Asignatura: Neurocontrol
  Descripción:
    Este script actúa como el "cerebro" manual y receptor de telemetría del
    robot móvil ESP32. Establece un enlace UDP bidireccional:
      - Envía comandos de movimiento y actuación en WASD a la IP del ESP32.
      - Escucha de forma continua (hilo separado) la telemetría enviada por
        el ESP32 con la estimación de odometría (X, Y, Theta, Distancia).
    
    Optimizado para Windows utilizando la librería integrada 'msvcrt' para
    control por teclado en tiempo real libre de retrasos y sin presionar ENTER.
  =============================================================================
"""

import socket
import threading
import time
import os
import sys
import math

# Si el sistema es Windows, importamos msvcrt para lectura instantánea de teclado
if os.name == 'nt':
    import msvcrt
else:
    msvcrt = None

# ==========================================
# 1. CONFIGURACIÓN DE RED UDP
# ==========================================
ESP32_IP = "192.168.1.150"     # IP Estática configurada en el ESP32
ESP32_PORT = 8888              # Puerto de escucha del ESP32
LOCAL_PORT = 9999              # Puerto donde Python escucha telemetría

# ==========================================
# 2. VARIABLES DE TELEMETRÍA GLOBAL
# ==========================================
telemetria = {
    "x": 0.0,
    "y": 0.0,
    "theta": 0.0,
    "dist": 0.0,
    "garra": 0,
    "modo": 0,      # 0 = Manual, 1 = Retorno
    "ultimo_sync": 0.0,
    "activo": False
}

# Códigos de color ANSI para estética "Neurocontrol Premium"
C_CYAN = "\033[96m"
C_GREEN = "\033[92m"
C_RED = "\033[91m"
C_YELLOW = "\033[93m"
C_GRAY = "\033[90m"
C_BOLD = "\033[1m"
C_END = "\033[0m"

# Socket global para envío y recepción
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
# Permitir reutilización de dirección para evitar bloqueos
sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

# ==========================================
# 3. HILO DE ESCUCHA DE TELEMETRÍA UDP
# ==========================================
def escuchar_telemetria():
    try:
        sock.bind(("", LOCAL_PORT))
    except Exception as e:
        print(f"{C_RED}Error al enlazar puerto local {LOCAL_PORT}: {e}{C_END}")
        sys.exit()

    while True:
        try:
            data, addr = sock.recvfrom(1024)
            msg = data.decode("utf-8").strip()
            
            # Procesar paquete de telemetría
            if msg.startswith("TELEMETRY"):
                parts = msg.split()
                if len(parts) >= 7:
                    telemetria["x"] = float(parts[1])
                    telemetria["y"] = float(parts[2])
                    telemetria["theta"] = float(parts[3])
                    telemetria["dist"] = float(parts[4])
                    telemetria["garra"] = int(parts[5])
                    telemetria["modo"] = int(parts[6])
                    telemetria["ultimo_sync"] = time.time()
                    telemetria["activo"] = True
            
            # Procesar notificaciones de estado
            elif msg.startswith("STATUS"):
                parts = msg.split()
                if len(parts) >= 2 and parts[1] == "ARRIVED":
                    print(f"\n{C_GREEN}{C_BOLD}>>> ¡ALERTA HARDWARE: El robot ha arribado al origen (0,0)!{C_END}\n")
                    
        except Exception as e:
            # Salir de forma limpia si el socket se cierra
            break

# ==========================================
# 4. FUNCIÓN AUXILIAR DE ENVÍO DE COMANDOS
# ==========================================
def enviar_comando(cmd_str):
    try:
        sock.sendto(cmd_str.encode("utf-8"), (ESP32_IP, ESP32_PORT))
    except Exception as e:
        pass

# ==========================================
# 5. DIBUJO DEL DASHBOARD EN CONSOLA (TERMINAL UI)
# ==========================================
def redibujar_dashboard():
    # Limpiar pantalla de consola de manera eficiente
    os.system('cls' if os.name == 'nt' else 'clear')
    
    tiempo_transcurrido = time.time() - telemetria["ultimo_sync"]
    online = telemetria["activo"] and (tiempo_transcurrido < 1.5)
    
    # 1. Cabezote Principal
    print(f"{C_GRAY}=================================================================={C_END}")
    print(f"     {C_CYAN}{C_BOLD}DASHBOARD DE TELEMETRÍA EN VIVO Y CONTROL ROBOT - NEURO{C_END}")
    print(f"{C_GRAY}=================================================================={C_END}")
    
    # 2. Panel de Estado de Conexión
    if online:
        latencia = tiempo_transcurrido * 1000.0
        print(f"  Estado Enlace: {C_GREEN}{C_BOLD}CONECTADO (Online){C_END} | Sync: {C_GREEN}{latencia:.1f} ms{C_END}")
    else:
        print(f"  Estado Enlace: {C_RED}{C_BOLD}DESCONECTADO (Offline){C_END} | Intenta reconectar el WiFi del ESP32")
    
    # 3. Panel de Operación y Posicionamiento (Odometría)
    modo_txt = f"{C_YELLOW}AUTÓNOMO (Retorno){C_END}" if telemetria["modo"] == 1 else f"{C_CYAN}MANUAL (WASD){C_END}"
    theta_deg = math.degrees(telemetria["theta"])
    
    print(f"  Modo Operación: {modo_txt}")
    print(f"{C_GRAY}  --------------------------------------------------------------{C_END}")
    print(f"  {C_BOLD}COORDENADAS DE NAVEGACIÓN DESDE EL ORIGEN:{C_END}")
    print(f"    Eje X (Avance)     : {C_GREEN}{telemetria['x']:+.3f} metros{C_END}")
    print(f"    Eje Y (Lateral)    : {C_GREEN}{telemetria['y']:+.3f} metros{C_END}")
    print(f"    Ángulo Theta (θ)   : {C_GREEN}{telemetria['theta']:+.3f} rad ({theta_deg:+.1f}°){C_END}")
    print(f"    Distancia Lineal   : {C_GREEN}{telemetria['dist']:.3f} metros al origen{C_END}")
    
    # 4. Actuadores
    garra_txt = f"{C_RED}CERRADA (Sujetando){C_END}" if telemetria["garra"] > 90 else f"{C_GREEN}ABIERTA (Libre){C_END}"
    print(f"    Garra Mecánica     : {garra_txt}")
    
    # 5. Panel de Instrucciones WASD
    print(f"{C_GRAY}=================================================================={C_END}")
    print(f"  {C_BOLD}CONTROLES RÁPIDOS POR TECLADO (Instantáneos sin presionar ENTER):{C_END}")
    print(f"    {C_CYAN}[W]{C_END} -> Avanzar     | {C_CYAN}[S]{C_END} -> Retroceder  | {C_CYAN}[A]{C_END} -> Girar Izquierda")
    print(f"    {C_CYAN}[D]{C_END} -> Girar Derech | {C_CYAN}[Espacio]{C_END} -> Detener | {C_CYAN}[C]{C_END} -> Cerrar Garra")
    print(f"    {C_CYAN}[O]{C_END} -> Abrir Garra  | {C_CYAN}[R]{C_END} -> Retorno Casa | {C_CYAN}[Z]{C_END} -> Reset Odometría")
    print(f"    {C_RED}[Q]{C_END} -> Salir del Dashboard")
    print(f"{C_GRAY}=================================================================={C_END}")
    print(f"  {C_GRAY}Ingrese comando manual (ej. 'A 180' o 'D 120') o use teclas WASD:{C_END}")

# ==========================================
# 6. HILO DE REDIBUJADO DE INTERFAZ
# ==========================================
def refrescar_interfaz_periodicamente():
    while running:
        if telemetria["activo"]:
            redibujar_dashboard()
        time.sleep(0.2) # Refresco de 5 Hz para evitar parpadeos de consola

# ==========================================
# 7. EJECUCIÓN PRINCIPAL
# ==========================================
if __name__ == "__main__":
    # Soporte para habilitar colores ANSI en terminal nativa de Windows
    if os.name == 'nt':
        os.system('')

    print("Iniciando Enlace UDP...")
    
    # Hilo para recibir la telemetría periódica del ESP32
    running = True
    t_recv = threading.Thread(target=escuchar_telemetria, daemon=True)
    t_recv.start()

    # Hilo para refrescar la GUI en consola
    t_gui = threading.Thread(target=refrescar_interfaz_periodicamente, daemon=True)
    t_gui.start()

    # Primer redibujado
    redibujar_dashboard()

    # Bucle de interacción del teclado
    try:
        while True:
            # Control por tecla instantánea usando msvcrt en Windows
            if msvcrt is not None:
                if msvcrt.kbhit():
                    key = msvcrt.getch()
                    
                    # Decodificar bytes de teclado a carácter
                    try:
                        key_char = key.decode("utf-8").lower()
                    except:
                        continue
                    
                    if key_char == 'w':
                        enviar_comando("A 160")
                    elif key_char == 's':
                        enviar_comando("B 160")
                    elif key_char == 'a':
                        enviar_comando("I 140")
                    elif key_char == 'd':
                        enviar_comando("D 140")
                    elif key_char == ' ':
                        enviar_comando("S")
                    elif key_char == 'c':
                        enviar_comando("C")
                    elif key_char == 'o':
                        enviar_comando("O")
                    elif key_char == 'r':
                        enviar_comando("R")
                    elif key_char == 'z':
                        enviar_comando("Z")
                    elif key_char == 'q':
                        print(f"\n{C_YELLOW}Cerrando consola de control...{C_END}")
                        break
                    
                    # Pequeña pausa para no saturar
                    time.sleep(0.05)
                    redibujar_dashboard()
                    continue

            # Fallback o lectura de comandos especiales por teclado tipo cadena (si se pulsa ENTER)
            # Esto permite probar velocidades específicas como "A 200" o comandos de calibración
            # Nota: Si el usuario presiona una tecla que no sea msvcrt, puede escribir cadenas de comando
            # y presionar ENTER para enviarlas directamente.
            time.sleep(0.05)

    except KeyboardInterrupt:
        print(f"\n{C_YELLOW}Interrupción de teclado detectada. Saliendo...{C_END}")
    finally:
        running = False
        sock.close()
        print(f"{C_GREEN}Enlace UDP finalizado correctamente.{C_END}")
