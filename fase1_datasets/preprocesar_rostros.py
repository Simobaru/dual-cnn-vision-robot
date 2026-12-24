# -*- coding: utf-8 -*-
"""
  =============================================================================
         SCRIPT DE PREPROCESAMIENTO DE ROSTROS - NEUROCONTROL
  =============================================================================
  Descripción:
    Este script resuelve la discrepancia entre el entrenamiento y la inferencia.
    - Durante la inferencia, Haar Cascades recorta únicamente la cara (ROI).
    - Durante el entrenamiento original, la red se alimentaba de imágenes completas
      (donde el fondo representaba el 95% de la imagen).
      
    Este script procesa todas las imágenes en 'dataset_rostros':
      - Para Gabo, Juandi y Simon: detecta la cara, la recorta y la guarda. Si no
        se detecta cara, borra la imagen para evitar contaminar con fondos.
      - Para Otros (Fondos): recorta la región central de 200x200 píxeles para
        emular exactamente lo que el "Central ROI" de inferencia ve cuando está vacío.
  =============================================================================
"""

import os
import cv2
import shutil

# Rutas del dataset
base_dir = os.path.dirname(os.path.abspath(__file__))
dataset_dir = os.path.join(base_dir, "dataset_rostros")
temp_dir = os.path.join(base_dir, "dataset_rostros_temp")

if not os.path.exists(dataset_dir):
    print(f"Error: No se encontró la carpeta del dataset en {dataset_dir}")
    exit()

# Cargar detector facial de OpenCV
face_cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(face_cascade_path)

if face_cascade.empty():
    print("Error al cargar Haar Cascades face detector de OpenCV.")
    exit()

# Crear directorio temporal limpio
if os.path.exists(temp_dir):
    shutil.rmtree(temp_dir)
os.makedirs(temp_dir, exist_ok=True)

classes = [d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))]

print("==================================================")
print("     PREPROCESADOR DE ROSTROS Y FONDOS NEURAL     ")
print("==================================================")
print(f"Clases detectadas para procesar: {classes}\n")

for c in classes:
    src_class_dir = os.path.join(dataset_dir, c)
    dst_class_dir = os.path.join(temp_dir, c)
    os.makedirs(dst_class_dir, exist_ok=True)
    
    files = [f for f in os.listdir(src_class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print(f"Procesando clase '{c}' ({len(files)} archivos)...")
    
    contador_exito = 0
    contador_fallo = 0
    
    for idx, f in enumerate(files):
        img_path = os.path.join(src_class_dir, f)
        img = cv2.imread(img_path)
        
        if img is None:
            continue
            
        h_img, w_img, _ = img.shape
        
        if c == "Otros":
            # --- CASO A: CLASE DE FONDO ---
            # Extraemos la región central de 200x200 píxeles para emular el ROI Central de la inferencia
            box_size = 200
            cx, cy = w_img // 2, h_img // 2
            x1, y1 = cx - box_size // 2, cy - box_size // 2
            x2, y2 = cx + box_size // 2, cy + box_size // 2
            
            # Recortar parche
            crop = img[y1:y2, x1:x2]
            
            # Guardar el parche
            dst_path = os.path.join(dst_class_dir, f)
            cv2.imwrite(dst_path, crop)
            contador_exito += 1
        else:
            # --- CASO B: INTEGRANTES (ROSTROS) ---
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            # Detectar rostros con Haar Cascades
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
            
            if len(faces) > 0:
                # Tomamos la cara más grande (generalmente la primera)
                x, y, w, h = faces[0]
                crop = img[y:y+h, x:x+w]
                
                # Guardar la cara recortada en el directorio temporal
                dst_path = os.path.join(dst_class_dir, f)
                cv2.imwrite(dst_path, crop)
                contador_exito += 1
            else:
                # Si no detectó cara en este frame, lo omitimos para evitar contaminar la clase con fondos
                contador_fallo += 1
                
    print(f"  --> Completado '{c}': {contador_exito} guardados con éxito | {contador_fallo} descartados (sin rostro).")

# Reemplazar el dataset original con el dataset recortado
print("\nReemplazando dataset original por el dataset de caras y parches recortados...")
shutil.rmtree(dataset_dir)
shutil.move(temp_dir, dataset_dir)

print("\n==================================================")
print("   ¡PREPROCESAMIENTO COMPLETADO CON ÉXITO!        ")
print("==================================================")
print("Ahora tus fotos de Gabo, Juandi y Simón contienen ÚNICAMENTE sus caras.")
print("Y tus fotos de 'Otros' contienen parches de fondo de la misma dimensión.")
print("Vuelve a ejecutar 'fase2_entrenamiento_rostros.py' para entrenar la red definitiva.")
print("==================================================")
