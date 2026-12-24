import os
import cv2
import time

# Selección de la fuente de video interactiva
print("==================================================")
print("     SELECCIÓN DE CÁMARA PARA CAPTURA             ")
print("==================================================")
print("0. Usar cámara web integrada (0)")
print("1. Usar celular por IP Webcam (URL)")
cam_opcion = input("Selecciona la opción (0 o 1): ").strip()

if cam_opcion == "1":
    CAMERA_SOURCE = input("Ingresa la URL completa de tu celular (ej. http://100.107.187.47:8080/video): ").strip()
else:
    CAMERA_SOURCE = 0

# Directorios base de salida
base_dir = os.path.dirname(os.path.abspath(__file__))
dir_rostros = os.path.join(base_dir, "dataset_rostros")
dir_tarjetas = os.path.join(base_dir, "dataset_tarjetas")

# Mapeo de carpetas de destino por modo y tecla
rostros_map = {
    "0": {"folder": "Gabo", "label": "Gabo"},
    "1": {"folder": "Juandi", "label": "Juandi"},
    "2": {"folder": "Simon", "label": "Simon"},
    "3": {"folder": "Otros", "label": "Otros (Fondo / Desconocidos)"}
}

tarjetas_map = {
    "0": {"folder": "circulo_rojo", "label": "Circulo Rojo"},
    "1": {"folder": "cuadrado_azul", "label": "Cuadrado Azul"},
    "2": {"folder": "triangulo_verde", "label": "Triangulo Verde"},
    "3": {"folder": "cruz_morada", "label": "Cruz Morada"},
    "4": {"folder": "rombo_negro", "label": "Rombo Negro"},
    "5": {"folder": "Otros", "label": "Otros (Fondo)"}
}

# Creación de carpetas si no existen
for item in rostros_map.values():
    os.makedirs(os.path.join(dir_rostros, item["folder"]), exist_ok=True)
for item in tarjetas_map.values():
    os.makedirs(os.path.join(dir_tarjetas, item["folder"]), exist_ok=True)

# Selección interactiva del modo de captura
print("\n==================================================")
print("     CAPTURADOR AUTOMÁTICO DE DATASET - NEURO     ")
print("==================================================")
print("1. Capturar Rostros (Gabo, Juandi, Simon)")
print("2. Capturar Tarjetas (Circulo, Cuadrado, Triangulo...)")
opcion = input("\nSelecciona el modo de captura (1 o 2): ").strip()

if opcion == "1":
    current_map = rostros_map
    out_base_path = dir_rostros
    modo_txt = "ROSTROS"
elif opcion == "2":
    current_map = tarjetas_map
    out_base_path = dir_tarjetas
    modo_txt = "TARJETAS"
else:
    print("Opción no válida. Saliendo.")
    exit()

# Inicialización de captura de video
cap = cv2.VideoCapture(CAMERA_SOURCE)
if not cap.isOpened():
    print(f"Error al abrir la cámara en la fuente: {CAMERA_SOURCE}")
    print("Por favor verifica la conexión.")
    exit()

print(f"\nModo activo: {modo_txt}")
print("Controles del teclado:")
for key, value in current_map.items():
    print(f"  [{key}] -> Capturar ráfaga para: {value['label']}")
print("  [q] -> Salir del capturador\n")

# Bucle principal de transmisión y visualización
while True:
    ret, frame = cap.read()
    if not ret:
        print("Error al leer fotograma de la cámara.")
        break
        
    height, width, _ = frame.shape
    display_frame = frame.copy()
    
    # Dibujar la ROI Central de Alineación (donde deben poner el objeto/rostro)
    box_size = int(min(width, height) * 0.45)
    cx, cy = width // 2, height // 2
    x1, y1 = cx - box_size // 2, cy - box_size // 2
    x2, y2 = cx + box_size // 2, cy + box_size // 2
    
    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
    cv2.putText(display_frame, "Coloque el objeto/rostro AQUI dentro", (x1 - 10, y1 - 8), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    
    # Texto de instrucción en la pantalla
    cv2.putText(display_frame, f"Modo: {modo_txt} | Presione la tecla correspondiente", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1, cv2.LINE_AA)
    
    cv2.imshow("Captura de Dataset (Presione Q para salir)", display_frame)
    
    key = cv2.waitKey(1) & 0xFF
    
    # Control de salida del script
    if key == ord('q') or key == ord('Q'):
        break
        
    # Procesar tecla si coincide con el mapa de clases
    tecla_char = chr(key)
    if tecla_char in current_map:
        target_info = current_map[tecla_char]
        target_folder = os.path.join(out_base_path, target_info["folder"])
        label = target_info["label"]
        
        print(f"\n>>> Iniciando ráfaga de 200 fotos para: {label}...")
        print("Mueve el objeto o la cabeza lentamente frente a la cámara...")
        
        # Conteo regresivo visual de 3 segundos para prepararse
        for countdown in range(3, 0, -1):
            temp_frame = frame.copy()
            cv2.rectangle(temp_frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(temp_frame, f"Preparate: {countdown}...", (x1 + 10, cy), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 165, 255), 3, cv2.LINE_AA)
            cv2.imshow("Captura de Dataset (Presione Q para salir)", temp_frame)
            cv2.waitKey(1000)
            
        # Captura automática de la ráfaga a máxima velocidad de hardware (RAM Buffering)
        num_capturas = 200
        buffer_frames = []
        
        print("Capturando fotogramas en tiempo real...")
        for i in range(1, num_capturas + 1):
            ret, frame = cap.read()
            if not ret:
                print("Error en la cámara durante la ráfaga.")
                break
                
            # Recortar únicamente la ROI Central (eliminando todo el fondo y regularizando tamaño)
            roi_crop = frame[y1:y2, x1:x2]
            
            # Almacenamos el fotograma recortado en RAM
            buffer_frames.append(roi_crop)
            
            # Clonación y overlay visual ultra-fluido (1 ms de refresco)
            display_cap = frame.copy()
            cv2.rectangle(display_cap, (x1, y1), (x2, y2), (0, 255, 0), 2) # Cambia a verde en grabación
            
            # Círculo rojo de grabación parpadeante
            if (i // 5) % 2 == 0:
                cv2.circle(display_cap, (x1 + 20, y1 + 20), 8, (0, 0, 255), -1)
                
            cv2.putText(display_cap, f"REC: {label} | {i}/{num_capturas}", (x1 + 35, y1 + 25), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
            
            cv2.imshow("Captura de Dataset (Presione Q para salir)", display_cap)
            cv2.waitKey(1) # Refresco de ventana obligatorio de 1 ms
            
        print("\n>>> Ráfaga completada en RAM. Guardando imágenes en disco...")
        
        # Guardar únicamente las imágenes recortadas
        for idx, saved_frame in enumerate(buffer_frames):
            timestamp = int(time.time() * 1000) + idx
            filename = f"img_{target_info['folder']}_{timestamp}_{idx+1}.jpg"
            filepath = os.path.join(target_folder, filename)
            cv2.imwrite(filepath, saved_frame)
            
            # Visualización del progreso de guardado en disco
            if idx % 10 == 0 or idx == len(buffer_frames) - 1:
                save_display = frame.copy()
                cv2.rectangle(save_display, (x1, y1), (x2, y2), (0, 165, 255), 2)
                cv2.putText(save_display, f"GUARDANDO: {idx+1}/{len(buffer_frames)}", (x1 + 10, cy), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2, cv2.LINE_AA)
                cv2.imshow("Captura de Dataset (Presione Q para salir)", save_display)
                cv2.waitKey(1)
                
        print(f"Ráfaga completada. Se guardaron {len(buffer_frames)} fotos en: {target_folder}")
        print("\nListo para la siguiente captura.")

# Liberación de recursos
cap.release()
cv2.destroyAllWindows()
print("Capturador cerrado correctamente.")
