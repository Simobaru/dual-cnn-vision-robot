# From-Scratch Dual-CNN Vision Robot (Voice FSM & ESP32 UDP)

**Neurocontrol 1 Final Project · Universidad Autónoma de Occidente (UAO)**

Distributed mobile robot powered by **two custom PyTorch CNNs trained completely from scratch (zero transfer learning)**:
- **CNN #1 (4-Class Face Recognition):** `120×120×3` RGB inputs triggering personalized voice-command FSM greeting.
- **CNN #2 (6-Class Geometric Color Cards):** red circle, purple cross, blue square, black diamond, green triangle, and `Otros` — driving visual target search, ultrasonic approach, servo gripper actuation, and **differential dead-reckoning vector return to `(0, 0)`** over UDP to **ESP32**.

| Face Recognition CNN (From Scratch) | Geometric Card CNN (From Scratch) |
| :---: | :---: |
| ![Face CNN Training Curves](assets/curvas_entrenamiento_rostros.png) | ![Card CNN Training Curves](assets/curvas_entrenamiento_tarjetas.png) |

## Privacy Notice
Personal image datasets (`dataset_rostros/`, `dataset_tarjetas/`) and `.pth` checkpoints are **strictly excluded**. Hardcoded Wi-Fi credentials are replaced with placeholders (`"YOUR_WIFI_SSID"`, `"YOUR_WIFI_PASSWORD"`).

## License
MIT License — © 2026 Simón Barrera Ruíz.
