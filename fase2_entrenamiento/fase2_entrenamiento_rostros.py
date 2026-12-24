import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# Configuración de dispositivo (GPU si está disponible, sino CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Entrenamiento activo en dispositivo: {device}")

# Rutas del dataset con resolución ascendente de un nivel
base_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(base_dir)
dataset_dir = os.path.join(parent_dir, "fase1_datasets", "dataset_rostros")

if not os.path.exists(dataset_dir):
    print(f"Error: No se encontró la carpeta del dataset de rostros en {dataset_dir}")
    exit()

# 1. Pipeline de Transformaciones y Data Augmentation Agresiva (Inmunidad a perspeciva y luz)
train_transform = transforms.Compose([
    transforms.Resize((120, 120)),
    transforms.RandomRotation(25),                                                 # Tolera inclinaciones de cabeza
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomAffine(degrees=15, translate=(0.15, 0.15), scale=(0.8, 1.2)), # Tolera zooms, distancias y encuadres movidos
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),         # Tolera cambios drásticos de luz y sombras
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((120, 120)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Clase de Dataset Segura para evitar errores con carpetas vacías (sin sobremuestreo para evitar data leakage en validación)
class SafeImageFolder(datasets.ImageFolder):
    def find_classes(self, directory):
        # Primero obtenemos las clases encontradas por defecto
        all_classes, _ = super().find_classes(directory)
        
        # Filtramos para quedarnos únicamente con las que tengan al menos una imagen válida
        valid_exts = ('.jpg', '.jpeg', '.png', '.ppm', '.bmp', '.pgm', '.tif', '.tiff', '.webp')
        active_classes = []
        
        for c in all_classes:
            class_path = os.path.join(directory, c)
            if os.path.isdir(class_path):
                # Validar si contiene al menos un archivo con extensión de imagen soportada
                has_images = any(
                    f.lower().endswith(valid_exts)
                    for f in os.listdir(class_path)
                    if os.path.isfile(os.path.join(class_path, f))
                )
                if has_images:
                    active_classes.append(c)
        
        if not active_classes:
            raise FileNotFoundError(f"Error: No se encontraron subcarpetas con imágenes válidas en {directory}")
            
        # Re-creamos el diccionario de mapeo
        active_classes.sort()
        active_class_to_idx = {cls_name: i for i, cls_name in enumerate(active_classes)}
        return active_classes, active_class_to_idx

# Clase para envolver un Subset y aplicar transformaciones independientes sin sobreescribir el parent dataset
class TransformedSubset(torch.utils.data.Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform
        
    def __getitem__(self, index):
        img, label = self.subset[index]  # Retorna la imagen PIL y la etiqueta sin transformar
        if self.transform:
            img = self.transform(img)
        return img, label
        
    def __len__(self):
        return len(self.subset)

# Clase para balancear el set de entrenamiento sobremuestreando las clases minoritarias
class BalancedSubset(torch.utils.data.Dataset):
    def __init__(self, subset, transform=None, oversample_ratio=1.5):
        self.subset = subset
        self.transform = transform
        
        parent_dataset = subset.dataset
        self.classes = parent_dataset.classes
        
        # Agrupar índices del subset por clase
        class_to_indices = {}
        for idx in subset.indices:
            _, class_idx = parent_dataset.samples[idx]
            if class_idx not in class_to_indices:
                class_to_indices[class_idx] = []
            class_to_indices[class_idx].append(idx)
            
        # Calcular objetivo de sobremuestreo
        max_samples = max(len(indices) for indices in class_to_indices.values())
        target_samples = int(max_samples * oversample_ratio)
        
        print(f"\n--> [Aumentación Intensiva Neuro] Clase mayoritaria en set de entrenamiento: {max_samples} imágenes.")
        print(f"--> [Aumentación Intensiva Neuro] Objetivo de balanceo (1.5x del máximo): {target_samples} por clase.")
        
        import random
        random.seed(42)  # Semilla fija para reproducibilidad académica
        
        self.balanced_indices = []
        for class_idx, indices in class_to_indices.items():
            num_actual = len(indices)
            class_indices = list(indices)
            
            # Duplicar aleatoriamente con reemplazo
            extra_needed = target_samples - num_actual
            extra_samples = [random.choice(indices) for _ in range(extra_needed)]
            class_indices.extend(extra_samples)
            
            print(f"  * Clase '{self.classes[class_idx]}': {num_actual} en Train -> Aumentadas a {target_samples} (Duplicadas {extra_needed})")
            self.balanced_indices.extend(class_indices)
            
        print(f"--> [Data Augmentation] Subset de entrenamiento balanceado con éxito. Total: {len(self.balanced_indices)} imágenes.\n")
        
    def __getitem__(self, index):
        parent_idx = self.balanced_indices[index]
        img, label = self.subset.dataset[parent_idx]
        if self.transform:
            img = self.transform(img)
        return img, label
        
    def __len__(self):
        return len(self.balanced_indices)

# Carga de dataset completo filtrando carpetas vacías (sin transform para aplicarlo individualmente)
full_dataset = SafeImageFolder(root=dataset_dir, transform=None)
classes = full_dataset.classes
num_classes = len(classes)
print(f"Clases de rostros detectadas con imágenes ({num_classes}): {classes}")

# División del dataset (80% entrenamiento, 20% validación) - NO hay data leakage aquí
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_subset, val_subset = random_split(full_dataset, [train_size, val_size])

# Aplicar las envolturas con sus transformaciones específicas
train_dataset = BalancedSubset(train_subset, transform=train_transform)
val_dataset = TransformedSubset(val_subset, transform=val_transform)

# DataLoaders para procesamiento por lotes (Minibatches)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)

# 2. Definición de la Arquitectura Convolucional Personalizada (CNN desde cero)
class CustomCNN(nn.Module):
    def __init__(self, num_classes=4):
        super(CustomCNN, self).__init__()
        
        # Bloque Convolucional 1: Conv -> BN -> ReLU -> Pool
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2) # Reducción a 60x60
        )
        
        # Bloque Convolucional 2: Conv -> BN -> ReLU -> Pool
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2) # Reducción a 30x30
        )
        
        # Bloque Convolucional 3: Conv -> BN -> ReLU -> Pool
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2) # Reducción a 15x15
        )
        
        # Reducción espacial global adaptativa a 3x3 para forzar invarianza espacial y evitar sobreajuste de fondo
        self.adaptive_pool = nn.AdaptiveAvgPool2d((3, 3))
        
        # Clasificador completamente conectado (Dense) con regularización Dropout
        self.fc_dense = nn.Linear(64 * 3 * 3, 64)
        self.relu_dense = nn.ReLU()
        self.dropout = nn.Dropout(0.4)
        self.fc_out = nn.Linear(64, num_classes)
        
    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.adaptive_pool(x)
        
        # Aplanar tensor (Flatten) a 576 unidades
        x = x.view(x.size(0), -1)
        
        x = self.relu_dense(self.fc_dense(x))
        x = self.dropout(x)
        x = self.fc_out(x)
        return x

# Instancia del modelo
model = CustomCNN(num_classes=num_classes).to(device)

# 3. Parámetros de Optimización y Pérdida con Label Smoothing para calibrar el Softmax
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Épocas de entrenamiento
epochs = 20  # Aumentamos el límite superior ya que el Early Stopping controlará el sobreajuste
history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

# Configuración de Early Stopping
patience = 4
patience_counter = 0
best_val_loss = float('inf')
best_model_state = model.state_dict().copy()

print("\nIniciando entrenamiento de la red convolucional de rostros con Early Stopping...")
for epoch in range(1, epochs + 1):
    model.train()
    running_loss = 0.0
    correct_train = 0
    total_train = 0
    
    # Lazo de entrenamiento (Train set)
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass y optimización
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total_train += labels.size(0)
        correct_train += (predicted == labels).sum().item()
        
    epoch_train_loss = running_loss / len(train_dataset)
    epoch_train_acc = (correct_train / total_train) * 100
    
    # Lazo de validación (Val set)
    model.eval()
    val_running_loss = 0.0
    correct_val = 0
    total_val = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            val_running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total_val += labels.size(0)
            correct_val += (predicted == labels).sum().item()
            
    epoch_val_loss = val_running_loss / len(val_dataset)
    epoch_val_acc = (correct_val / total_val) * 100
    
    # Guardar métricas en el historial
    history['train_loss'].append(epoch_train_loss)
    history['val_loss'].append(epoch_val_loss)
    history['train_acc'].append(epoch_train_acc)
    history['val_acc'].append(epoch_val_acc)
    
    print(f"Epoch [{epoch}/{epochs}] -> "
          f"Loss Train: {epoch_train_loss:.4f} | Acc Train: {epoch_train_acc:.2f}% || "
          f"Loss Val: {epoch_val_loss:.4f} | Acc Val: {epoch_val_acc:.2f}%")
          
    # Evaluación del criterio Early Stopping
    if epoch_val_loss < best_val_loss:
        best_val_loss = epoch_val_loss
        best_model_state = model.state_dict().copy()
        patience_counter = 0
    else:
        patience_counter += 1
        print(f"  --> [Paciencia {patience_counter}/{patience}] Sin mejora en pérdida de validación.")
        if patience_counter >= patience:
            print(f"\n[Early Stopping] Deteniendo entrenamiento en la época {epoch} para evitar sobreajuste.")
            break

print("\n¡Entrenamiento completado!")

# Restaurar el mejor estado de pesos del modelo antes de guardar
model.load_state_dict(best_model_state)

# 4. Guardado del Modelo entrenado en fase 2 e inferencia (fase 3)
model_path1 = os.path.join(base_dir, "modelo_rostros.pth")
model_path2 = os.path.join(parent_dir, "fase3_Inferencia", "modelo_rostros.pth")

checkpoint = {
    'model_state_dict': model.state_dict(),
    'classes': classes
}
torch.save(checkpoint, model_path1)
torch.save(checkpoint, model_path2)
print(f"Modelo de rostros guardado exitosamente en:\n  * {model_path1}\n  * {model_path2}")

# 5. Generación y Guardado de Gráficas de Rendimiento en fase 2 y fase 3
plt.figure(figsize=(12, 5))

# Gráfica de Pérdida (Loss)
plt.subplot(1, 2, 1)
epochs_actual = len(history['train_loss'])
plt.plot(range(1, epochs_actual + 1), history['train_loss'], label='Loss Entrenamiento', color='#1f77b4', linewidth=2)
plt.plot(range(1, epochs_actual + 1), history['val_loss'], label='Loss Validación', color='#ff7f0e', linewidth=2)
plt.title('Curvas de Pérdida (Cross-Entropy Loss)', fontsize=12, fontweight='bold')
plt.xlabel('Épocas', fontsize=10)
plt.ylabel('Pérdida', fontsize=10)
plt.legend()
plt.grid(True)

# Gráfica de Precisión (Accuracy)
plt.subplot(1, 2, 2)
plt.plot(range(1, epochs_actual + 1), history['train_acc'], label='Acc Entrenamiento', color='#2ca02c', linewidth=2)
plt.plot(range(1, epochs_actual + 1), history['val_acc'], label='Acc Validación', color='#d62728', linewidth=2)
plt.title('Curvas de Precisión (Accuracy)', fontsize=12, fontweight='bold')
plt.xlabel('Épocas', fontsize=10)
plt.ylabel('Precisión (%)', fontsize=10)
plt.legend()
plt.grid(True)

plt.tight_layout()
chart_path1 = os.path.join(base_dir, "curvas_entrenamiento_rostros.png")
chart_path2 = os.path.join(parent_dir, "fase3_Inferencia", "curvas_entrenamiento_rostros.png")
plt.savefig(chart_path1, dpi=300)
plt.savefig(chart_path2, dpi=300)
print(f"Gráficas de curvas guardadas en:\n  * {chart_path1}\n  * {chart_path2}")
