# -*- coding: utf-8 -*-
"""
  =============================================================================
         SCRIPT DE PREPROCESAMIENTO DE TARJETAS - NEUROCONTROL
  =============================================================================
  Descripción:
    Este script resuelve el Overfitting Espacial y la discrepancia de dominio 
    en el dataset de tarjetas.
    
    Durante el entrenamiento original de tarjetas, la red se alimentaba de 
    imágenes completas (donde el fondo del laboratorio representaba el 90%). 
    Esto causaba que la red memorizara el fondo del PC y fallara en el celular.
    
    Este script procesa todas las imágenes en 'dataset_tarjetas':
      - Para circulo_rojo, cuadrado_azul, triangulo_verde, cruz_morada, rombo_negro:
        detecta el contorno de la tarjeta o figura, le agrega un margen del 10% 
        y la recorta. Si falla, hace un recorte central (fallback de seguridad).
      - Para Otros (Fondo): extrae una región central adaptativa.
  =============================================================================
"""

import os
import cv2
import shutil

# Rutas del dataset
base_dir = os.path.dirname(os.path.abspath(__file__))
dataset_dir = os.path.join(base_dir, "dataset_tarjetas")
temp_dir = os.path.join(base_dir, "dataset_tarjetas_temp")

if not os.path.exists(dataset_dir):
    print(f"Error: No se encontró la carpeta del dataset en {dataset_dir}")
    exit()

# Crear directorio temporal limpio
if os.path.exists(temp_dir):
    shutil.rmtree(temp_dir)
os.makedirs(temp_dir, exist_ok=True)

classes = [d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))]

print("==================================================")
print("     PREPROCESADOR DE TARJETAS Y FIGURAS NEURAL   ")
print("==================================================")
print(f"Clases detectadas para procesar: {classes}\n")

for c in classes:
    src_class_dir = os.path.join(dataset_dir, c)
    dst_class_dir = os.path.join(temp_dir, c)
    os.makedirs(dst_class_dir, exist_ok=True)
    
    files = [f for f in os.listdir(src_class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print(f"Procesando clase '{c}' ({len(files)} archivos)...")
    
    contador_contorno = 0
    contador_fallback = 0
    
    for idx, f in enumerate(files):
        img_path = os.path.join(src_class_dir, f)
        img = cv2.imread(img_path)
        
        if img is None:
            continue
            
        h_img, w_img, _ = img.shape
        
        if c == "Otros":
            # --- CASO A: CLASE DE FONDO ---
            # Extraemos la región central proporcional para emular el ROI Central de la inferencia
            box_size = int(min(w_img, h_img) * 0.40)
            cx, cy = w_img // 2, h_img // 2
            x1, y1 = cx - box_size // 2, cy - box_size // 2
            x2, y2 = cx + box_size // 2, cy + box_size // 2
            
            crop = img[y1:y2, x1:x2]
            contador_fallback += 1
        else:
            # --- CASO B: TARJETAS / FIGURAS (Detección de Contorno) ---
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                           cv2.THRESH_BINARY_INV, 11, 2)
            
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Buscar el contorno más grande con área razonable (tarjeta o figura)
            best_contour = None
            max_area = 0
            for contour in contours:
                area = cv2.contourArea(contour)
                # Debe ocupar al menos el 1% y máximo el 90% del frame
                if (w_img * h_img * 0.01) < area < (w_img * h_img * 0.90):
                    if area > max_area:
                        max_area = area
                        best_contour = contour
            
            if best_contour is not None:
                # Obtener caja delimitadora
                x, y, w, h = cv2.boundingRect(best_contour)
                
                # Añadir un pequeño margen de seguridad del 10%
                margin_x = int(w * 0.10)
                margin_y = int(h * 0.10)
                
                x1 = max(0, x - margin_x)
                y1 = max(0, y - margin_y)
                x2 = min(w_img, x + w + margin_x)
                y2 = min(h_img, y + h + margin_y)
                
                crop = img[y1:y2, x1:x2]
                contador_contorno += 1
            else:
                # Fallback de seguridad: Recorte central del 50% del tamaño menor
                box_size = int(min(w_img, h_img) * 0.50)
                cx, cy = w_img // 2, h_img // 2
                x1, y1 = cx - box_size // 2, cy - box_size // 2
                x2, y2 = cx + box_size // 2, cy + box_size // 2
                
                crop = img[y1:y2, x1:x2]
                contador_fallback += 1
                
        # Guardar el recorte procesado
        dst_path = os.path.join(dst_class_dir, f)
        cv2.imwrite(dst_path, crop)
        
    print(f"  --> Completado '{c}': {contador_contorno} por contornos | {contador_fallback} por recorte central.")

# Reemplazar el dataset original con el dataset recortado
print("\nReemplazando dataset original por el dataset de tarjetas recortadas...")
shutil.rmtree(dataset_dir)
shutil.move(temp_dir, dataset_dir)

print("\n==================================================")
print("   ¡PREPROCESAMIENTO DE TARJETAS COMPLETADO!      ")
print("==================================================")
print("Ahora tus fotos de tarjetas contienen ÚNICAMENTE la tarjeta recortada.")
print("Y tus fotos de 'Otros' contienen parches de fondo de la misma dimensión.")
print("Vuelve a entrenar con 'fase2_entrenamiento_tarjetas.py' para lograr la robustez total.")
print("==================================================")
