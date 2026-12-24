/*
  =============================================================================
       FIRMWARE DE CONTROL MÓVIL CON ODOMETRÍA Y NAVEGACIÓN UDP - ESP32
  =============================================================================
  Asignatura: Neurocontrol
  Descripción:
    Este firmware controla un robot diferencial por comandos UDP inalámbricos.
    Calcula de manera continua la odometría del robot (Dead Reckoning) usando
    interrupciones de hardware para los encoders a una frecuencia fija de 50 Hz.
    Implementa un algoritmo autónomo de regreso al origen (0,0) mediante suma 
    vectorial y corrección proporcional de rumbo.
    
  Librerías Requeridas en el IDE de Arduino:
    - ESP32Servo (para el control de la garra en el pin 15)
  =============================================================================
*/

#include <WiFi.h>
#include <WiFiUdp.h>
#include <ESP32Servo.h>

// ==========================================
// 1. CONFIGURACIÓN DE RED WIFI Y DIRECCIONES
// ==========================================
// Modifica estas constantes con tus credenciales locales
const char* ssid = "YOUR_WIFI_SSID";
const char* password = "YOUR_WIFI_PASSWORD";

// Configuración de IP Estática local para enlace instantáneo
IPAddress local_IP(192, 168, 1, 150);
IPAddress gateway(192, 168, 1, 1);
IPAddress subnet(255, 255, 255, 0);

// Puertos de Comunicación UDP
const unsigned int localPort = 8888;       // Puerto donde escucha el ESP32
IPAddress pythonIP(192, 168, 1, 100);      // IP de la PC (se auto-detecta al recibir)
const unsigned int pythonPort = 9999;      // Puerto donde escucha Python
WiFiUDP Udp;

// ==========================================
// 2. CONFIGURACIÓN DE PINES (mapeo_pines.md)
// ==========================================
// Motor Izquierdo (Left)
#define PIN_IN1_L   26
#define PIN_IN2_L   27
#define PIN_PWM_L   25

// Motor Derecho (Right)
#define PIN_IN1_R   33
#define PIN_IN2_R   32
#define PIN_PWM_R   14

// Encoders (Interrupciones y Dirección)
#define PIN_ENC_A_L 18
#define PIN_ENC_B_L 19
#define PIN_ENC_A_R 21
#define PIN_ENC_B_R 22

// Sensor de Ultrasonido HC-SR04
#define PIN_TRIG     4
#define PIN_ECHO     5

// Actuador Garra
#define PIN_SERVO   15

// Canales PWM de la ESP32 (LEDC)
#define LEDC_CANAL_L  0
#define LEDC_CANAL_R  1
#define LEDC_FREQ  5000     // 5 kHz
#define LEDC_RES      8     // Resolución de 8 bits (0-255)

// ==========================================
// 3. CONSTANTES FÍSICAS Y CALIBRACIÓN
// ==========================================
const double DIAMETRO_RUEDA = 0.065;      // Dr = 65 mm (0.065 m)
const double DISTANCIA_RUEDAS = 0.150;     // W = 150 mm (0.150 m)
const double TICKS_POR_VUELTA = 374.0;     // Resolución combinada de reductora y encoder
const double PI_CONST = 3.14159265358979;
const double Ke = (PI_CONST * DIAMETRO_RUEDA) / TICKS_POR_VUELTA; // Distancia por tick (m)

// ==========================================
// 4. VARIABLES DE ESTADO Y ODOMETRÍA
// ==========================================
// Contadores de ticks volátiles modificados por ISRs
volatile long ticks_L = 0;
volatile long ticks_R = 0;

// Variables de posición acumulada
double x_pos = 0.0;       // Posición X (metros)
double y_pos = 0.0;       // Posición Y (metros)
double theta = 0.0;       // Orientación (radianes en rango [-PI, PI])

// Tiempos para control temporal no-bloqueante
unsigned long ultimo_tiempo_odom = 0;
unsigned long ultimo_tiempo_telemetria = 0;
const unsigned long INTERVALO_ODOM = 20;      // 20 ms -> Frecuencia de 50 Hz
const unsigned long INTERVALO_TELEM = 100;    // 100 ms -> Frecuencia de 10 Hz

// Control del actuador (Servo)
Servo garraServo;
int angulo_garra = 0;       // 0 = Abierta, 180 = Cerrada

// Estados de la máquina autónoma del ESP32
enum ModoNavegacion {
  MANUAL,       // Guiado directo desde Python
  RETORNO       // Volviendo autónomamente al origen (0,0)
};
ModoNavegacion modo_actual = MANUAL;

// Variables para el control de regreso
double velocidad_retorno_base = 150.0; // Velocidad PWM base de retorno
double error_alineacion_tolerancia = 0.08; // ~4.5 grados de histéresis

// ==========================================
// 5. RUTINAS DE INTERRUPCIÓN (ISRs) EN RAM
// ==========================================
// Interrupción de canal A del Encoder Izquierdo
void IRAM_ATTR ISR_EncoderIzquierdo() {
  // Evaluamos el canal B para discriminar sentido de rotación
  if (digitalRead(PIN_ENC_B_L) == HIGH) {
    ticks_L++;
  } else {
    ticks_L--;
  }
}

// Interrupción de canal A del Encoder Derecho
void IRAM_ATTR ISR_EncoderDerecho() {
  // Evaluamos el canal B para discriminar sentido de rotación
  if (digitalRead(PIN_ENC_B_R) == HIGH) {
    ticks_R++;
  } else {
    ticks_R--;
  }
}

// ==========================================
// 6. INICIALIZACIÓN
// ==========================================
void setup() {
  Serial.begin(115200);
  
  // Configuración de Pines de Motores
  pinMode(PIN_IN1_L, OUTPUT);
  pinMode(PIN_IN2_L, OUTPUT);
  pinMode(PIN_IN1_R, OUTPUT);
  pinMode(PIN_IN2_R, OUTPUT);
  
  // Configuración de PWM en la ESP32 usando LEDC
  ledcSetup(LEDC_CANAL_L, LEDC_FREQ, LEDC_RES);
  ledcSetup(LEDC_CANAL_R, LEDC_FREQ, LEDC_RES);
  ledcAttachPin(PIN_PWM_L, LEDC_CANAL_L);
  ledcAttachPin(PIN_PWM_R, LEDC_CANAL_R);
  
  // Detener motores inicialmente
  detenerMotores();

  // Configuración de Pines de Encoders con Pull-Up
  pinMode(PIN_ENC_A_L, INPUT_PULLUP);
  pinMode(PIN_ENC_B_L, INPUT_PULLUP);
  pinMode(PIN_ENC_A_R, INPUT_PULLUP);
  pinMode(PIN_ENC_B_R, INPUT_PULLUP);

  // Adjuntar interrupciones al pin del canal A
  attachInterrupt(digitalPinToInterrupt(PIN_ENC_A_L), ISR_EncoderIzquierdo, RISING);
  attachInterrupt(digitalPinToInterrupt(PIN_ENC_A_R), ISR_EncoderDerecho, RISING);

  // Configuración de Sensor de Ultrasonido
  pinMode(PIN_TRIG, OUTPUT);
  pinMode(PIN_ECHO, INPUT);
  digitalWrite(PIN_TRIG, LOW);

  // Configuración de Servo de la Garra
  ESP32PWM::allocateTimer(0);
  garraServo.setPeriodHertz(50); // Servo estándar de 50 Hz
  garraServo.attach(PIN_SERVO, 500, 2400); // Mapeo de microsegundos de pulso
  garraServo.write(0); // Abrir garra al inicio

  // Configuración de red WiFi
  Serial.println("\nConfigurando red local...");
  if (!WiFi.config(local_IP, gateway, subnet)) {
    Serial.println("Error al aplicar IP Estática!");
  }
  
  WiFi.begin(ssid, password);
  Serial.print("Conectando a SSID: ");
  Serial.println(ssid);
  
  // Espera no-bloqueante del todo (parpadeo rápido en consola)
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  
  Serial.println("\nConexión WiFi Establecida!");
  Serial.print("Dirección IP del ESP32: ");
  Serial.println(WiFi.localIP());

  // Inicio de servidor UDP
  Udp.begin(localPort);
  Serial.print("Servidor UDP escuchando en el puerto: ");
  Serial.println(localPort);

  // Tiempos base
  ultimo_tiempo_odom = millis();
  ultimo_tiempo_telemetria = millis();
}

// ==========================================
// 7. BUCLE PRINCIPAL (LOOP)
// ==========================================
void loop() {
  unsigned long tiempo_actual = millis();

  // --- HILO 1: CÁLCULO CINEMÁTICO DE ODOMETRÍA (50 Hz) ---
  if (tiempo_actual - ultimo_tiempo_odom >= INTERVALO_ODOM) {
    ultimo_tiempo_odom = tiempo_actual;
    actualizarOdometria();
    
    // Si estamos en modo de retorno autónomo, ejecutar el control de trayectoria
    if (modo_actual == RETORNO) {
      ejecutarControlRetorno();
    }
  }

  // --- HILO 2: CONTROL DE MENSAJES UDP ENTRANTES ---
  procesarMensajesUDP();

  // --- HILO 3: ENVÍO DE TELEMETRÍA DE RETROALIMENTACIÓN (10 Hz) ---
  if (tiempo_actual - ultimo_tiempo_telemetria >= INTERVALO_TELEM) {
    ultimo_tiempo_telemetria = tiempo_actual;
    enviarTelemetria();
  }
}

// ==========================================
// 8. CÁLCULO CIENTÍFICO DE ODOMETRÍA
// ==========================================
void actualizarOdometria() {
  // Deshabilitar temporalmente interrupciones para una lectura atómica segura
  noInterrupts();
  long ticks_L_actual = ticks_L;
  long ticks_R_actual = ticks_R;
  // Reiniciar contadores para medir el diferencial exacto en el siguiente intervalo
  ticks_L = 0;
  ticks_R = 0;
  interrupts();

  // 1. Distancias lineales diferenciales recorridas por cada rueda (m)
  double d_L = (double)ticks_L_actual * Ke;
  double d_R = (double)ticks_R_actual * Ke;

  // 2. Desplazamiento lineal del centro del chasis y variación angular
  double delta_d = (d_R + d_L) / 2.0;
  double delta_theta = (d_R - d_L) / DISTANCIA_RUEDAS;

  // 3. Ecuaciones cinemáticas de actualización espacial (Estilo Runge-Kutta 2do Orden)
  double theta_media = theta + (delta_theta / 2.0);
  
  x_pos += delta_d * cos(theta_media);
  y_pos += delta_d * sin(theta_media);
  theta += delta_theta;

  // 4. Normalizar la orientación theta en el rango continuo de [-PI, PI]
  normalizarAngulo(theta);
}

// ==========================================
// 9. ALGORITMO AUTÓNOMO DE REGRESO A CASA
// ==========================================
void ejecutarControlRetorno() {
  // 1. Cálculo de magnitud vectorial (Distancia Euclidiana al origen)
  double dist_origen = sqrt((x_pos * x_pos) + (y_pos * y_pos));

  // Criterio de Parada: Si estamos a menos de 2 cm del origen
  if (dist_origen < 0.02) {
    detenerMotores();
    modo_actual = MANUAL;
    enviarMensajeUDP("STATUS ARRIVED");
    Serial.println(">>> Robot ha arribado con éxito al punto de inicio (0,0)!");
    return;
  }

  // 2. Cálculo del rumbo ideal hacia la coordenada (0,0)
  double theta_deseado = atan2(-y_pos, -x_pos);

  // 3. Error de alineación de rumbo respecto a la orientación actual
  double error_rumbo = theta_deseado - theta;
  normalizarAngulo(error_rumbo);

  // 4. Lógica dual de control Proporcional-Histéresis
  if (abs(error_rumbo) > error_alineacion_tolerancia) {
    // FASE A: El robot está desalineado de su vector de regreso.
    // Detener avance lineal y realizar rotación pura sobre su eje central.
    // Usamos control proporcional para suavizar el frenado al aproximarse al rumbo.
    double factor_giro = abs(error_rumbo) * 120.0;
    if (factor_giro < 60.0) factor_giro = 60.0;   // Límite de PWM mínimo para vencer fricción
    if (factor_giro > 160.0) factor_giro = 160.0; // Límite de PWM máximo de giro seguro

    if (error_rumbo > 0) {
      // Rotar a la izquierda
      conducirMotores(-factor_giro, factor_giro);
    } else {
      // Rotar a la derecha
      conducirMotores(factor_giro, -factor_giro);
    }
  } else {
    // FASE B: Robot alineado en rumbo. Avanzar en línea recta hacia el origen.
    // Implementamos corrección proporcional de línea recta (proportional steering):
    // Modula levemente la velocidad diferencial de los motores para compensar desviaciones.
    double kp_lineal = 80.0; // Sensibilidad de la corrección
    double correccion = error_rumbo * kp_lineal;
    
    double pwm_izq = velocidad_retorno_base + correccion;
    double pwm_der = velocidad_retorno_base - correccion;

    // Acotar salidas a límites lógicos PWM (0-255)
    pwm_izq = constrain(pwm_izq, 80.0, 200.0);
    pwm_der = constrain(pwm_der, 80.0, 200.0);

    conducirMotores(pwm_izq, pwm_der);
  }
}

// ==========================================
// 10. PROCESADOR DE COMANDOS UDP (WIFI)
// ==========================================
void procesarMensajesUDP() {
  int packetSize = Udp.parsePacket();
  if (packetSize) {
    char packetBuffer[255];
    int len = Udp.read(packetBuffer, 255);
    if (len > 0) {
      packetBuffer[len] = 0; // Carácter nulo de fin de cadena
    }
    
    // Auto-detectar la IP y Puerto de Python para la telemetría de respuesta
    pythonIP = Udp.remoteIP();
    
    String comandoStr = String(packetBuffer);
    comandoStr.trim();
    
    char commandChar = comandoStr.charAt(0);
    
    // Si estamos en modo de retorno autónomo, ignoramos comandos de movimiento manual
    if (modo_actual == RETORNO && (commandChar == 'A' || commandChar == 'B' || 
                                   commandChar == 'I' || commandChar == 'D' || commandChar == 'S')) {
      return;
    }

    Serial.print("Comando UDP recibido: ");
    Serial.println(comandoStr);

    switch(commandChar) {
      case 'A': { // Avanzar: 'A <velocidad>'
        int spd = obtenerVelocidadDeComando(comandoStr, 150);
        conducirMotores(spd, spd);
        break;
      }
      case 'B': { // Retroceder: 'B <velocidad>'
        int spd = obtenerVelocidadDeComando(comandoStr, 150);
        conducirMotores(-spd, -spd);
        break;
      }
      case 'I': { // Giro Izquierda: 'I <velocidad>'
        int spd = obtenerVelocidadDeComando(comandoStr, 130);
        conducirMotores(-spd, spd);
        break;
      }
      case 'D': { // Giro Derecha: 'D <velocidad>'
        int spd = obtenerVelocidadDeComando(comandoStr, 130);
        conducirMotores(spd, -spd);
        break;
      }
      case 'S': { // Detener en seco
        detenerMotores();
        break;
      }
      case 'C': { // Cerrar garra (Actuador Servo a 180)
        garraServo.write(180);
        angulo_garra = 180;
        Serial.println("Garra Cerrada.");
        break;
      }
      case 'O': { // Abrir garra (Actuador Servo a 0)
        garraServo.write(0);
        angulo_garra = 0;
        Serial.println("Garra Abierta.");
        break;
      }
      case 'R': { // Iniciar Retorno Autónomo al origen
        modo_actual = RETORNO;
        Serial.println(">>> Iniciando Rutina de Retorno al Origen...");
        break;
      }
      case 'Z': { // Forzar reseteo de odometría a cero
        x_pos = 0.0;
        y_pos = 0.0;
        theta = 0.0;
        modo_actual = MANUAL;
        detenerMotores();
        Serial.println("Odometría reiniciada a cero local (0,0,0).");
        break;
      }
      default:
        break;
    }
  }
}

// Extrae el valor numérico de velocidad de una cadena de comando del tipo "A 180"
int obtenerVelocidadDeComando(String cmd, int porDefecto) {
  int espacioIdx = cmd.indexOf(' ');
  if (espacioIdx != -1) {
    int valor = cmd.substring(espacioIdx + 1).toInt();
    return constrain(valor, 0, 255);
  }
  return porDefecto;
}

// ==========================================
// 11. CONTROL FÍSICO DE MOTORES (PUENTE H)
// ==========================================
// Conducción diferencial de motores con valores positivos (adelante) y negativos (atrás)
void conducirMotores(double pwm_L, double pwm_R) {
  // --- CONTROL MOTOR IZQUIERDO ---
  if (pwm_L > 0) {
    digitalWrite(PIN_IN1_L, LOW);
    digitalWrite(PIN_IN2_L, HIGH);
    ledcWrite(LEDC_CANAL_L, (int)pwm_L);
  } else if (pwm_L < 0) {
    digitalWrite(PIN_IN1_L, HIGH);
    digitalWrite(PIN_IN2_L, LOW);
    ledcWrite(LEDC_CANAL_L, (int)abs(pwm_L));
  } else {
    digitalWrite(PIN_IN1_L, LOW);
    digitalWrite(PIN_IN2_L, LOW);
    ledcWrite(LEDC_CANAL_L, 0);
  }

  // --- CONTROL MOTOR DERECHO ---
  if (pwm_R > 0) {
    digitalWrite(PIN_IN1_R, LOW);
    digitalWrite(PIN_IN2_R, HIGH);
    ledcWrite(LEDC_CANAL_R, (int)pwm_R);
  } else if (pwm_R < 0) {
    digitalWrite(PIN_IN1_R, HIGH);
    digitalWrite(PIN_IN2_R, LOW);
    ledcWrite(LEDC_CANAL_R, (int)abs(pwm_R));
  } else {
    digitalWrite(PIN_IN1_R, LOW);
    digitalWrite(PIN_IN2_R, LOW);
    ledcWrite(LEDC_CANAL_R, 0);
  }
}

// Detiene de golpe la inyección de corriente a ambos motores
void detenerMotores() {
  digitalWrite(PIN_IN1_L, LOW);
  digitalWrite(PIN_IN2_L, LOW);
  digitalWrite(PIN_IN1_R, LOW);
  digitalWrite(PIN_IN2_R, LOW);
  ledcWrite(LEDC_CANAL_L, 0);
  ledcWrite(LEDC_CANAL_R, 0);
}

// ==========================================
// 12. UTILIDADES DE TELEMETRÍA Y ÁNGULOS
// ==========================================
// Envía un buffer string formateado con la telemetría del robot hacia Python
void enviarTelemetria() {
  // Calculamos distancia actual al origen para telemetría
  double dist = sqrt((x_pos * x_pos) + (y_pos * y_pos));
  
  // Estructura: TELEMETRY <x> <y> <theta> <dist> <garra> <modo>
  char telemBuffer[128];
  snprintf(telemBuffer, sizeof(telemBuffer), "TELEMETRY %.3f %.3f %.3f %.3f %d %d", 
           x_pos, y_pos, theta, dist, angulo_garra, (int)modo_actual);
           
  enviarMensajeUDP(telemBuffer);
}

// Envía una cadena de texto arbitraria por puerto UDP
void enviarMensajeUDP(const char* mensaje) {
  Udp.beginPacket(pythonIP, pythonPort);
  Udp.print(mensaje);
  Udp.endPacket();
}

// Normaliza un ángulo para mantenerlo siempre en el rango físico estricto [-PI, PI]
void normalizarAngulo(double &ang) {
  while (ang > PI_CONST)  ang -= 2.0 * PI_CONST;
  while (ang < -PI_CONST) ang += 2.0 * PI_CONST;
}
