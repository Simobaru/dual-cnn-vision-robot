import os
import cv2
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image

# Configuración de cámara: 0 para cámara web, o URL de IP Webcam
CAMERA_SOURCE = 0

# Configuración de dispositivo
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, "modelo_rostros.pth")

if not os.path.exists(model_path):
    print(f"Error: No se encontró el archivo del modelo de rostros en {model_path}")
    print("Por favor ejecuta primero 'fase2_entrenamiento_rostros.py' para entrenar la CNN.")
    exit()

# 1. Definición obligatoria de la Arquitectura Convolucional para cargar pesos
class CustomCNN(nn.Module):
    def __init__(self, num_classes=4):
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

print("¡Modelo de rostros cargado exitosamente en modo de evaluación!")
print(f"Clases de rostros: {classes}")

# Carga del clasificador de cascada de Haar de OpenCV para detección facial veloz
face_cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(face_cascade_path)

if face_cascade.empty():
    print("Error al cargar Haar Cascades face detector de OpenCV.")
    exit()

# Pipeline de normalización idéntico al de entrenamiento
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

print("\n--- RECONOCIMIENTO FACIAL EN VIVO ---")
print("Ubícate frente a la cámara para iniciar la clasificación...")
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
    
    # 2. DETECCIÓN FACIAL MEDIANTE HAAR CASCADES
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    
    # Bucle por cada cara detectada
    for (x, y, w, h) in faces:
        roi = frame[y:y+h, x:x+w]
        if roi.size == 0:
            continue
            
        img_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        tensor_img = normalize_transform(pil_img).unsqueeze(0).to(device)
        
        with torch.no_grad():
            outputs = model(tensor_img)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            conf, predicted_idx = torch.max(probabilities, 1)
            
        predicted_class = classes[predicted_idx.item()]
        conf_score = conf.item() * 100
        
        # Un rostro es válido si no es de la clase 'Otros' y su confianza supera el 85%
        is_known = (predicted_class != "Otros")
        es_confiable = (conf_score > 85.0)
        color = (0, 255, 0) if (is_known and es_confiable) else (0, 0, 255)
        
        cv2.rectangle(display_frame, (x, y), (x+w, y+h), color, 3)
        label_str = f"{predicted_class.capitalize()} ({conf_score:.1f}%)" if (is_known and es_confiable) else f"Desconocido / Fondo ({conf_score:.1f}%)"
        text_size = cv2.getTextSize(label_str, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        cv2.rectangle(display_frame, (x, y - 25), (x + text_size[0] + 10, y), color, -1)
        cv2.putText(display_frame, label_str, (x + 5, y - 7), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

    # 4. ROI CENTRAL DE SEGURIDAD (Fijo en 200 para 640x480)
    box_size = 200
    cx, cy = 640 // 2, 480 // 2
    x1, y1 = cx - box_size // 2, cy - box_size // 2
    x2, y2 = cx + box_size // 2, cy + box_size // 2
    
    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 255, 0), 1)
    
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
    
    # Lógica de detección en la ROI Central
    if class_center == "Otros" or conf_score_center < 85.0:
        label_center = f"Central ROI: Ninguno / Desconocido ({conf_score_center:.1f}%)"
        color_center = (0, 0, 255) # Rojo (ninguno)
    else:
        label_center = f"Central ROI: {class_center.capitalize()} ({conf_score_center:.1f}%)"
        color_center = (0, 255, 0) # Verde (rostro confiable)
        
    cv2.putText(display_frame, label_center, (20, height - 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_center, 2, cv2.LINE_AA)
                
    cv2.imshow("Inferencia de Rostros Convolucional (Q para salir)", display_frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cierre
cap.release()
cv2.destroyAllWindows()
print("Inferencia facial finalizada correctamente.")
