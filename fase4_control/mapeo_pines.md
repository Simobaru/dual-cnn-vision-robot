# Mapeo de Pines de Hardware - Robot Móvil ESP32
## Proyecto Final de Neurocontrol

Este archivo detalla la correspondencia eléctrica y las conexiones de los pines de la placa **ESP32 (DevKit V1 / NodeMCU-32S)** con todos los sensores, actuadores y controladores de potencia del chasis móvil. 

Se han seleccionado pines que no entran en conflicto con el arranque del microcontrolador (*strapping pins*) ni con el bus de memoria flash integrada SPI.

---

## 1. Tabla General de Conexiones

| Periférico | Pin Físico / Señal | Pin ESP32 (GPIO) | Tipo de E/S | Descripción / Función Técnica |
| :--- | :--- | :---: | :---: | :--- |
| **Motor Izquierdo** | `IN1_L` | **GPIO 26** | Salida Digital | Dirección de giro (Atrás) |
| | `IN2_L` | **GPIO 27** | Salida Digital | Dirección de giro (Adelante) |
| | `PWM_L` | **GPIO 25** | Salida PWM | Control de velocidad mediante LEDC |
| **Motor Derecho** | `IN1_R` | **GPIO 33** | Salida Digital | Dirección de giro (Atrás) |
| | `IN2_R` | **GPIO 32** | Salida Digital | Dirección de giro (Adelante) |
| | `PWM_R` | **GPIO 14** | Salida PWM | Control de velocidad mediante LEDC |
| **Encoder Izquierdo**| `ENC_A_L` | **GPIO 18** | Entrada / Int | Canal principal (Interrupción hardware) |
| | `ENC_B_L` | **GPIO 19** | Entrada Digital | Canal secundario (Lectura de dirección) |
| **Encoder Derecho**  | `ENC_A_R` | **GPIO 21** | Entrada / Int | Canal principal (Interrupción hardware) |
| | `ENC_B_R` | **GPIO 22** | Entrada Digital | Canal secundario (Lectura de dirección) |
| **Ultrasonido** | `TRIG` | **GPIO 4** | Salida Digital | Disparo de pulso acústico |
| | `ECHO` | **GPIO 5** | Entrada Digital | Medición del tiempo de retorno |
| **Servo de Garra** | `SERVO_PWM` | **GPIO 15** | Salida PWM | Señal de control angular para el servo |

---

## 2. Notas Críticas de Diseño Eléctrico y Consideraciones de Voltaje

1. **Alimentación Separada (Tierras Comunes):**
   * **¡MUY IMPORTANTE!** El ESP32 opera a **3.3V**. Los motores DC y el servo de la garra consumen corrientes elevadas que provocarán caídas de tensión y reinicios (*brownouts*) si se alimentan del mismo pin de 3.3V o USB.
   * Alimenta el ESP32 mediante una batería o regulador a `VIN` (5V o 9V según la placa).
   * Alimenta el Puente H (L298N / TB6612FNG) y el servo de la garra directamente desde la salida de fuerza de la batería (ej. Pack de Li-Ion 7.4V o Lipo 11.1V).
   * **Conexión de Tierras:** Une la tierra (`GND`) del ESP32 con la tierra (`GND`) de la batería y la del driver de motores. Sin esta unión de referencias, las señales de control PWM flotarán y los motores no responderán.

2. **Seguridad en las Entradas del ESP32 (3.3V Máximo):**
   * **Sensor de Ultrasonido (HC-SR04):** Si usas el sensor convencional de 5V, el pin `ECHO` emitirá un pulso de 5V. Dado que el ESP32 no tolera 5V en sus GPIOs, debes colocar un **divisor de tensión** simple con dos resistencias (ej: $1\text{ k}\Omega$ y $2\text{ k}\Omega$) en la línea del `ECHO` para reducir los 5V a 3.3V antes de que entre al pin **GPIO 5**.
   * Alternativamente, puedes usar un sensor HC-SR04P que opere directamente a 3.3V.

3. **Configuración de Encoders:**
   * Los pines seleccionados para los encoders (`GPIO 18` y `GPIO 21`) tienen resistencias de *pull-up* internas disponibles. No obstante, si tus encoders ópticos o magnéticos no tienen salidas de colector abierto y ya entregan niveles lógicos claros, puedes configurarlos en modo `INPUT` normal.
