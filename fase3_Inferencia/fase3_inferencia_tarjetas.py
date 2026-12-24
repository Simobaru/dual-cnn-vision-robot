import os
import cv2
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image

# Configuración de cámara: 0 para cámara web, o URL de IP Webcam
CAMERA_SOURCE = "http://11.11.2.35:8080/video" 

# Configuración de dispositivo
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Directorio base
base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, "modelo_tarjetas.pth")

if not os.path.exists(model_path):
    print(f"Error: No se encontró el archivo del modelo entrenado en {model_path}")
    print("Por favor ejecuta primero 'fase2_entrenamiento_tarjetas.py' para entrenar la CNN.")
    exit()

# 1. Definición obligatoria de la Arquitectura Convolucional para cargar pesos
class CustomCNN(nn.Module):
    def __init__(self, num_classes=5):
        super(CustomCNN, self).__init__()
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.adaptive_pool = nn.AdaptiveAvgPool2d((3, 3))
        self.fc_dense = nn.Linear(64 * 3 * 3, 64)
        self.relu_dense = nn.ReLU()
        self.dropout = nn.Dropout(0.4)
        self.fc_out = nn.Linear(64, num_classes)
        
    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.adaptive_pool(x)
        x = x.view(x.size(0), -1)
        x = self.relu_dense(self.fc_dense(x))
        x = self.dropout(x)
        x = self.fc_out(x)
        return x

# Carga de checkpoints del modelo y lista de clases
checkpoint = torch.load(model_path, map_location=device)
classes = checkpoint['classes']
num_classes = len(classes)

model = CustomCNN(num_classes=num_classes).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print("¡Modelo cargado exitosamente en modo de evaluación!")
print(f"Clases a clasificar: {classes}")

# Pipeline de normalización idéntico al entrenamiento
normalize_transform = transforms.Compose([
    transforms.Resize((120, 120)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Inicialización de la captura de video
cap = cv2.VideoCapture(CAMERA_SOURCE)
if not cap.isOpened():
    print(f"Error al abrir la cámara: {CAMERA_SOURCE}")
    exit()

print("\n--- INFERENCIA DE TARJETAS EN VIVO ---")
print("Coloca las tarjetas frente a la cámara o céntralas en el recuadro...")
print("Presiona la tecla 'q' para salir de la visualización.\n")

# Bucle principal de procesamiento de frames
while True:
    ret, frame = cap.read()
    if not ret:
        print("Error al leer fotograma.")
        break
        
    height, width, _ = frame.shape
    # Si la resolución es distinta a 640x480 (por ejemplo, del celular), la redimensionamos por software
    if width != 640 or height != 480:
        frame = cv2.resize(frame, (640, 480))
        height, width = 480, 640

    display_frame = frame.copy()
    
    # 2. PROCESAMIENTO HÍBRIDO 1: SEGMENTACIÓN DE CONTORNOS (Usando umbrales fijos de 640x480)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 11, 2)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for c in contours:
        area = cv2.contourArea(c)
        # Filtro de área fijo idéntico al entrenamiento
        if 4000 < area < 100000:
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.04 * peri, True)
            
            # Buscamos contornos con forma rectangular/cuadrangular de la tarjeta
            if len(approx) == 4:
                x, y, w, h = cv2.boundingRect(approx)
                
                # Relación de aspecto razonable
                aspect_ratio = float(w) / h
                if 0.6 < aspect_ratio < 1.6:
                    # Extraemos la Región de Interés (ROI) de la tarjeta
                    roi = frame[y:y+h, x:x+w]
                    if roi.size == 0:
                        continue
                        
                    # Preprocesamiento de la tarjeta recortada
                    img_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(img_rgb)
                    tensor_img = normalize_transform(pil_img).unsqueeze(0).to(device)
                    
                    # Inferencia de la CNN
                    with torch.no_grad():
                        outputs = model(tensor_img)
                        probabilities = torch.nn.functional.softmax(outputs, dim=1)
                        conf, predicted_idx = torch.max(probabilities, 1)
                        
                    predicted_class = classes[predicted_idx.item()]
                    conf_score = conf.item() * 100
                    
                    # Filtro estricto: confianza > 85.0% y excluir la clase negativa de fondo 'Otros'
                    if conf_score > 85.0 and predicted_class != "Otros":
                        # Dibujamos contorno en verde grueso
                        cv2.drawContours(display_frame, [approx], -1, (0, 255, 0), 3)
                        # Texto informativo
                        label_str = f"{predicted_class.replace('_', ' ').capitalize()} ({conf_score:.1f}%)"
                        cv2.putText(display_frame, label_str, (x, y - 10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
 
    # 3. PROCESAMIENTO HÍBRIDO 2: ROI CENTRAL DE SEGURIDAD (Fijo en 200 para 640x480)
    box_size = 200
    cx, cy = 640 // 2, 480 // 2
    x1, y1 = cx - box_size // 2, cy - box_size // 2
    x2, y2 = cx + box_size // 2, cy + box_size // 2
    
    # Dibujamos recuadro de alineación central en amarillo
    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
    cv2.putText(display_frame, "Colocar tarjeta aqui si falla contorno", (x1 - 10, y1 - 8), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
                
    # Extraemos la ROI central
    roi_center = frame[y1:y2, x1:x2]
    img_rgb_center = cv2.cvtColor(roi_center, cv2.COLOR_BGR2RGB)
    pil_img_center = Image.fromarray(img_rgb_center)
    tensor_img_center = normalize_transform(pil_img_center).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs_center = model(tensor_img_center)
        probs_center = torch.nn.functional.softmax(outputs_center, dim=1)
        conf_center, idx_center = torch.max(probs_center, 1)
        
    class_center = classes[idx_center.item()]
    conf_score_center = conf_center.item() * 100
    
    # Lógica de detección negativa: si la clase es 'Otros' o la confianza es menor a 85%, reportar como vacía
    if class_center == "Otros" or conf_score_center < 85.0:
        label_center = f"Central ROI: Ninguno ({conf_score_center:.1f}%)"
        color_center = (0, 0, 255) # Rojo indicando que no hay tarjeta válida detectada
    else:
        label_center = f"Central ROI: {class_center.replace('_', ' ').capitalize()} ({conf_score_center:.1f}%)"
        color_center = (0, 255, 0) # Verde indicando detección correcta
        
    cv2.putText(display_frame, label_center, (20, height - 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_center, 2, cv2.LINE_AA)
                
    # Mostrar transmisión en tiempo real
    cv2.imshow("Inferencia de Tarjetas Convolucional (Q para salir)", display_frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cierre
cap.release()
cv2.destroyAllWindows()
print("Inferencia finalizada correctamente.")
