/*
 * ============================================================
 *  Sistema de Monitoramento de Vibração — ESP32 + ADXL345
 * ============================================================ */

#include <WiFi.h>
#include <WiFiUdp.h>
#include <SPI.h>
#include "esp_wifi.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "driver/gpio.h"
#include "SPIFFS.h"
#include "config.h"

/* ============================================================
 * ========================= WiFi =============================
 * ============================================================
 * Credenciais e IPs ficam em config.h
 * Veja config.h.example para o template. */

WiFiUDP udp;

/* ============================================================
 * ====================== Pinos / LED =========================
 * ============================================================ */

#define ADXL_CS     5
#define LED_PIN     2
#define ADXL_INT1   4

/* ============================================================
 * ====================== SPI / ADXL345 =======================
 * ============================================================ */

SPIClass spi(VSPI);

// Registradores ADXL345
#define REG_DEVID       0x00
#define REG_BW_RATE     0x2C
#define REG_POWER_CTL   0x2D
#define REG_INT_ENABLE  0x2E
#define REG_INT_MAP     0x2F
#define REG_INT_SOURCE  0x30
#define REG_DATA_FORMAT 0x31
#define REG_DATAX0      0x32
#define REG_FIFO_CTL    0x38
#define REG_FIFO_STATUS 0x39

/* ============================================================
 * ====================== Aquisição ===========================
 * ============================================================ */

#define BW_RATE_3200HZ  0x0F
#define SAMPLE_RATE_HZ  3200
#define TS_US           (1000000 / SAMPLE_RATE_HZ) 
#define BUFFER_SIZE     96                                  
#define NUM_BUFFERS     8       
#define FIFO_SAMPLES    16
#define FIFO_CTL_STREAM (0x80 | (FIFO_SAMPLES & 0x1F))
#define LSB_PER_G       256.0f
#define G_TO_MS2        9.80665f

/* ============================================================
 * ===================== Calibração ===========================
 * ============================================================ */

typedef struct {
  float offset_x;
  float offset_y;
  float offset_z;
} CalibrationData;

CalibrationData calibration = {0.0f, 0.0f, 0.0f};
bool calibrated = false;

/* ============================================================
 * ======================== Amostra ===========================
 * ============================================================ */

typedef struct __attribute__((packed)) {
  uint32_t sample_id;     
  uint32_t timestamp_us;  
  int16_t  ax;            
  int16_t  ay;            
  int16_t  az;            
} Sample;                 

Sample sampleBuffers[NUM_BUFFERS][BUFFER_SIZE];

volatile uint32_t sampleCounter = 0;
volatile uint32_t dropCount     = 0;
volatile uint32_t fifoSatCount  = 0;
volatile uint32_t isrCount      = 0;

volatile int32_t  jitterLastUs  = 0;
volatile uint32_t jitterMaxUs   = 0; 
volatile uint32_t serviceIntUs  = 0;

#define SERVICE_NOMINAL_US ((uint32_t)((uint64_t)FIFO_SAMPLES * 1000000ULL / SAMPLE_RATE_HZ))

#define STATUS_MAGIC 0x53544154u   
typedef struct __attribute__((packed)) {
  uint32_t magic;
  int32_t  jitter_last_us;
  uint32_t jitter_max_us;
  uint32_t service_interval_us;
  uint32_t drop_count;
  uint32_t fifo_sat_count;
  uint32_t isr_count;
  uint32_t sample_counter;
} StatusPacket;                   

/* ============================================================
 * ====================== ISO 20816 ===========================
 * ============================================================
 * Zonas (mm/s): 
  A < 2.3, 
  B < 4.5, 
  C < 7.1, 
  D >= 7.1
 */

typedef enum {
  ISO_ZONA_A = 0,
  ISO_ZONA_B = 1,
  ISO_ZONA_C = 2,
  ISO_ZONA_D = 3
} ISOZona;

volatile ISOZona zonaAtual = ISO_ZONA_A;

ISOZona estimarZonaISO(float velRmsEstMms) {
  if      (velRmsEstMms < 2.30f) return ISO_ZONA_A;
  else if (velRmsEstMms < 4.50f) return ISO_ZONA_B;
  else if (velRmsEstMms < 7.10f) return ISO_ZONA_C;
  else                           return ISO_ZONA_D;
}

/* ============================================================
 * ======================== RTOS ==============================
 * ============================================================ */

QueueHandle_t freeQ;    
QueueHandle_t readyQ;   
QueueHandle_t logQ;    

typedef struct {
  uint32_t ts;
  ISOZona  zona;
  float    vel;
} LogEvent;

TaskHandle_t sensorTaskHandle;

/* ============================================================
 * ====================== SPIFFS Log ==========================
 * ============================================================ */

#define LOG_FILE "/vibration_events.csv"
#define MAX_LOG_SIZE_KB 200

void spiffsInit() {
  if (!SPIFFS.begin(true)) {
    Serial.println("[SPIFFS] Falha ao montar");
    return;
  }
  Serial.printf("[SPIFFS] Total: %u KB | Usado: %u KB\n",
    SPIFFS.totalBytes() / 1024, SPIFFS.usedBytes() / 1024);

  if (!SPIFFS.exists(LOG_FILE)) {
    File f = SPIFFS.open(LOG_FILE, FILE_WRITE);
    if (f) { f.println("timestamp_us,zona,vel_rms_est"); f.close(); }
  }
}

void spiffsLogEvent(uint32_t ts, ISOZona zona, float vel_est) {
  if (SPIFFS.usedBytes() > MAX_LOG_SIZE_KB * 1024) {
    Serial.println("[SPIFFS] Log cheio");
    return;
  }
  File f = SPIFFS.open(LOG_FILE, FILE_APPEND);
  if (!f) return;
  f.printf("%u,%d,%.3f\n", ts, (int)zona, vel_est);
  f.close();
}

/* ============================================================
 * ===================== SPI Funções ==========================
 * ============================================================ */

void adxlWrite(uint8_t reg, uint8_t value) {
  spi.beginTransaction(SPISettings(5000000, MSBFIRST, SPI_MODE3));
  digitalWrite(ADXL_CS, LOW);
  spi.transfer(reg & 0x7F);
  spi.transfer(value);
  digitalWrite(ADXL_CS, HIGH);
  spi.endTransaction();
}

uint8_t adxlRead(uint8_t reg) {
  spi.beginTransaction(SPISettings(5000000, MSBFIRST, SPI_MODE3));
  digitalWrite(ADXL_CS, LOW);
  spi.transfer(0x80 | reg);
  uint8_t val = spi.transfer(0x00);
  digitalWrite(ADXL_CS, HIGH);
  spi.endTransaction();
  return val;
}

void adxlReadXYZ(int16_t &x, int16_t &y, int16_t &z) {
  spi.beginTransaction(SPISettings(5000000, MSBFIRST, SPI_MODE3));
  digitalWrite(ADXL_CS, LOW);
  spi.transfer(0x80 | 0x40 | REG_DATAX0);  
  uint8_t x0 = spi.transfer(0x00);
  uint8_t x1 = spi.transfer(0x00);
  uint8_t y0 = spi.transfer(0x00);
  uint8_t y1 = spi.transfer(0x00);
  uint8_t z0 = spi.transfer(0x00);
  uint8_t z1 = spi.transfer(0x00);
  digitalWrite(ADXL_CS, HIGH);
  spi.endTransaction();

  x = (int16_t)((x1 << 8) | x0);
  y = (int16_t)((y1 << 8) | y0);
  z = (int16_t)((z1 << 8) | z0);
}

uint8_t adxlFifoEntries() {
  return adxlRead(REG_FIFO_STATUS) & 0x3F;  
}

/* ============================================================
 * ==================== Inicialização ADXL ====================
 * ============================================================ */

bool adxlInit() {
  uint8_t devid = adxlRead(REG_DEVID);
  if (devid != 0xE5) {
    Serial.printf("[ADXL] DEVID incorreto: 0x%02X (esperado 0xE5)\n", devid);
    return false;
  }
  Serial.printf("[ADXL] DEVID OK: 0x%02X\n", devid);

  adxlWrite(REG_POWER_CTL,   0x00);            
  adxlWrite(REG_DATA_FORMAT, 0x0B);            
  adxlWrite(REG_BW_RATE,     BW_RATE_3200HZ);  
  adxlWrite(REG_FIFO_CTL,    0x00);            
  adxlWrite(REG_INT_MAP,     0x00);            
  adxlWrite(REG_INT_ENABLE,  0x00);           
  adxlWrite(REG_POWER_CTL,   0x08);            
  delay(10);                                   
  adxlRead(REG_INT_SOURCE);                    

  return true;
}

void adxlStartFifoStream() {
  adxlRead(REG_INT_SOURCE);                    
  adxlWrite(REG_INT_ENABLE, 0x02);             
  adxlWrite(REG_FIFO_CTL,   FIFO_CTL_STREAM);  
  Serial.printf("[ADXL] FIFO Stream ON (watermark=%d, IRQ ~%d Hz)\n",
    FIFO_SAMPLES, SAMPLE_RATE_HZ / FIFO_SAMPLES);
}

/* ============================================================
 * ====================== Calibração ==========================
 * ============================================================ */

void calibrate(int numSamples = 2048) {
  Serial.println("[CAL] Iniciando calibracao... mantenha sensor estatico.");
  Serial.println("[CAL] Descartando primeiras amostras (warm-up)...");
  digitalWrite(LED_PIN, LOW);

  for (int i = 0; i < 200; i++) {
    int16_t rx, ry, rz; adxlReadXYZ(rx, ry, rz);
    delayMicroseconds(TS_US);
  }

  double sumX = 0, sumY = 0, sumZ = 0;
  double sumX2 = 0, sumY2 = 0, sumZ2 = 0;

  for (int i = 0; i < numSamples; i++) {
    int16_t rx, ry, rz; adxlReadXYZ(rx, ry, rz);
    float ax = (rx / LSB_PER_G) * G_TO_MS2;
    float ay = (ry / LSB_PER_G) * G_TO_MS2;
    float az = (rz / LSB_PER_G) * G_TO_MS2;
    sumX += ax; sumX2 += ax * ax;
    sumY += ay; sumY2 += ay * ay;
    sumZ += az; sumZ2 += az * az;
    delayMicroseconds(TS_US);
    if ((i & 0xFF) == 0xFF) vTaskDelay(1);
  }

  float meanX = (float)(sumX / numSamples);
  float meanY = (float)(sumY / numSamples);
  float meanZ = (float)(sumZ / numSamples);

  calibration.offset_x = meanX;
  calibration.offset_y = meanY;
  calibration.offset_z = meanZ;

  float stdX = sqrtf(fabsf((float)(sumX2 / numSamples) - meanX * meanX));
  float stdY = sqrtf(fabsf((float)(sumY2 / numSamples) - meanY * meanY));
  float stdZ = sqrtf(fabsf((float)(sumZ2 / numSamples) - meanZ * meanZ));

  float gVec = sqrtf(meanX * meanX + meanY * meanY + meanZ * meanZ);

  calibrated = true;

  Serial.printf("[CAL] Offsets  X:%+.4f  Y:%+.4f  Z:%+.4f (m/s2)\n",
    calibration.offset_x, calibration.offset_y, calibration.offset_z);
  Serial.printf("[CAL] StdDev   X:%.4f   Y:%.4f   Z:%.4f  (m/s2) | |g|=%.3f (esperado ~9.807)\n",
    stdX, stdY, stdZ, gVec);

  if (stdX > 0.34f || stdY > 0.34f || stdZ > 0.51f) {
    Serial.println("[CAL] AVISO: desvio alto - sensor pode ter se movido.");
  } else {
    Serial.println("[CAL] Calibracao OK.");
  }

  for (int i = 0; i < 3; i++) {
    digitalWrite(LED_PIN, HIGH); delay(100);
    digitalWrite(LED_PIN, LOW);  delay(100);
  }
}

/* ============================================================
 * ====================== ISR Watermark =======================
 * ============================================================ */

void IRAM_ATTR onWatermark() {
  isrCount++;                        
  BaseType_t hpw = pdFALSE;
  vTaskNotifyGiveFromISR(sensorTaskHandle, &hpw);
  if (hpw) portYIELD_FROM_ISR();
}

/* ============================================================
 * ================== Task: Sensor (produtor) =================
 * ============================================================ */

void sensorTask(void* pv) {
  uint8_t curIdx;
  uint16_t outIdx = 0;
  bool have = (xQueueReceive(freeQ, &curIdx, portMAX_DELAY) == pdTRUE);

  while (true) {
    ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(5));

    uint32_t tWake = (uint32_t)esp_timer_get_time();   
    uint32_t samplesThisWake = 0;

    uint8_t entries;
    do {
      entries = adxlFifoEntries();
      if (entries >= 32) fifoSatCount++;              

      uint32_t tRead = (uint32_t)esp_timer_get_time();

      for (uint8_t k = 0; k < entries; k++) {
        int16_t rx, ry, rz;
        adxlReadXYZ(rx, ry, rz);     
        delayMicroseconds(5);       
        samplesThisWake++;

        if (!have) {                 
          if (xQueueReceive(freeQ, &curIdx, 0) == pdTRUE) { have = true; outIdx = 0; }
          else { dropCount++; continue; }   
        }

        uint32_t ts = tRead - (uint32_t)((entries - 1 - k) * TS_US);

        Sample* b = sampleBuffers[curIdx];
        b[outIdx].sample_id    = sampleCounter++;
        b[outIdx].timestamp_us = ts;
        b[outIdx].ax = rx; b[outIdx].ay = ry; b[outIdx].az = rz;
        outIdx++;

        if (outIdx >= BUFFER_SIZE) {
          xQueueSendToBack(readyQ, &curIdx, 0);       
          outIdx = 0;
          if (xQueueReceive(freeQ, &curIdx, 0) != pdTRUE) have = false;  
        }
      }
    } while (entries >= FIFO_SAMPLES);  

    if (samplesThisWake > 0) {
      static uint32_t tWakePrev = 0;
      if (tWakePrev != 0) {
        uint32_t realInterval = tWake - tWakePrev;
        int32_t  jit = (int32_t)(realInterval - SERVICE_NOMINAL_US);
        jitterLastUs = jit;
        serviceIntUs = realInterval;
        uint32_t absj = (jit < 0) ? (uint32_t)(-jit) : (uint32_t)jit;
        if (absj > jitterMaxUs) jitterMaxUs = absj;
      }
      tWakePrev = tWake;
    }
  }
}

/* ============================================================
 * ============== Task: UDP + ISO (consumidor) ================
 * ============================================================ */

void udpTask(void* pv) {
  uint8_t idx;
  double accSumSq = 0;
  uint32_t accN = 0;

  while (true) {
    if (xQueueReceive(readyQ, &idx, portMAX_DELAY) != pdTRUE) continue;
    Sample* data = sampleBuffers[idx];

    if (WiFi.status() == WL_CONNECTED) {
      udp.beginPacket(REMOTE_IP, REMOTE_PORT);
      udp.write((uint8_t*)data, sizeof(Sample) * BUFFER_SIZE);   
      udp.endPacket();
    }

    for (int i = 0; i < BUFFER_SIZE; i++) {
      float ax = (data[i].ax / LSB_PER_G) * G_TO_MS2 - calibration.offset_x;
      float ay = (data[i].ay / LSB_PER_G) * G_TO_MS2 - calibration.offset_y;
      float az = (data[i].az / LSB_PER_G) * G_TO_MS2 - calibration.offset_z;
      accSumSq += (double)(ax * ax + ay * ay + az * az);
    }
    accN += BUFFER_SIZE;
    uint32_t ts = data[BUFFER_SIZE - 1].timestamp_us;

    xQueueSendToBack(freeQ, &idx, 0);   

    if (accN >= (uint32_t)SAMPLE_RATE_HZ) {   
      float accRms = sqrtf((float)(accSumSq / accN));
      float velEst = (accRms / (2.0f * 3.14159265f * 50.0f)) * 1000.0f;  
      ISOZona zona = estimarZonaISO(velEst);
      zonaAtual = zona;
      accSumSq = 0; accN = 0;

      if (zona >= ISO_ZONA_C) {
        LogEvent ev = { ts, zona, velEst };
        xQueueSendToBack(logQ, &ev, 0);  
      }
    }

    static uint32_t lastStatusMs = 0;
    uint32_t nowMs = millis();
    if (WiFi.status() == WL_CONNECTED && (nowMs - lastStatusMs) >= 500) {
      lastStatusMs = nowMs;
      StatusPacket st;
      st.magic               = STATUS_MAGIC;
      st.jitter_last_us       = jitterLastUs;
      st.jitter_max_us        = jitterMaxUs;
      st.service_interval_us  = serviceIntUs;
      st.drop_count           = dropCount;
      st.fifo_sat_count       = fifoSatCount;
      st.isr_count            = isrCount;
      st.sample_counter       = sampleCounter;
      udp.beginPacket(REMOTE_IP, REMOTE_PORT);
      udp.write((uint8_t*)&st, sizeof(st));
      udp.endPacket();
    }
  }
}

/* ============================================================
 * =============== Task: Logger (SPIFFS isolado) ==============
 * ============================================================ */

void loggerTask(void* pv) {
  LogEvent ev;
  while (true) {
    if (xQueueReceive(logQ, &ev, portMAX_DELAY) == pdTRUE) {
      spiffsLogEvent(ev.ts, ev.zona, ev.vel);   
      Serial.printf("[ISO] ALERTA Zona %c | Vel est: %.2f mm/s\n",
        'A' + (int)ev.zona, ev.vel);
    }
  }
}

/* ============================================================
 * ============= Task: WiFi Watchdog ==========================
 * ============================================================ */

void wifiWatchdogTask(void* pv) {
  while (true) {
    vTaskDelay(pdMS_TO_TICKS(5000));

    if (WiFi.status() != WL_CONNECTED) {
      Serial.println("[WiFi] Desconectado — reconectando...");
      digitalWrite(LED_PIN, LOW);

      WiFi.disconnect();
      WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

      uint32_t t0 = millis();
      while (WiFi.status() != WL_CONNECTED && millis() - t0 < 10000) delay(300);

      if (WiFi.status() == WL_CONNECTED) {
        Serial.printf("[WiFi] Reconectado. IP: %s\n", WiFi.localIP().toString().c_str());
        digitalWrite(LED_PIN, HIGH);
        udp.begin(0);
      } else {
        Serial.println("[WiFi] Falha na reconexão.");
      }
    }
  }
}

/* ============================================================
 * ==================== Task: Monitor Serial ==================
 * ============================================================ */

void monitorTask(void* pv) {
  const char* zonaNames[] = {"A (Excelente)", "B (Aceitável)", "C (Alerta)", "D (Crítico)"};
  while (true) {
    vTaskDelay(pdMS_TO_TICKS(2000));
    Serial.printf("[MON] Amostras:%u | ISR:%u | Drop:%u | FifoSat:%u | Zona:%s | WiFi:%s | SPIFFS:%uKB\n",
      sampleCounter, isrCount, dropCount, fifoSatCount,
      zonaNames[(int)zonaAtual],
      WiFi.status() == WL_CONNECTED ? "OK" : "ERRO",
      (unsigned)(SPIFFS.usedBytes() / 1024));
  }
}

/* ============================================================
 * ======================== Setup =============================
 * ============================================================ */

void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.println("\n========================================");
  Serial.println("  Monitoramento de Vibração (FIFO)  ");
  Serial.println("========================================");

  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);

  pinMode(ADXL_CS, OUTPUT);
  digitalWrite(ADXL_CS, HIGH);

  spi.begin(18, 19, 23, ADXL_CS);

  if (!adxlInit()) {
    Serial.println("[ADXL] ERRO fatal — verificar conexões SPI.");
    while (true) {
      digitalWrite(LED_PIN, HIGH); delay(200);
      digitalWrite(LED_PIN, LOW);  delay(200);
    }
  }

  calibrate(512);   
  spiffsInit();

  // WiFi
  Serial.print("[WiFi] Conectando");
  WiFi.config(LOCAL_IP, GATEWAY, SUBNET);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 15000) { delay(300); Serial.print("."); }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("\n[WiFi] Conectado. IP: %s | RSSI: %d dBm\n",
      WiFi.localIP().toString().c_str(), WiFi.RSSI());
    digitalWrite(LED_PIN, HIGH);
  } else {
    Serial.println("\n[WiFi] Falha na conexão inicial.");
  }

  WiFi.setTxPower(WIFI_POWER_19_5dBm);
  esp_wifi_set_ps(WIFI_PS_NONE);
  udp.begin(0);

  freeQ  = xQueueCreate(NUM_BUFFERS, sizeof(uint8_t));
  readyQ = xQueueCreate(NUM_BUFFERS, sizeof(uint8_t));
  logQ   = xQueueCreate(8,           sizeof(LogEvent));
  if (!freeQ || !readyQ || !logQ) {
    Serial.println("[RTOS] Falha ao criar filas!");
    while (true) delay(1000);
  }

  for (uint8_t i = 0; i < NUM_BUFFERS; i++) xQueueSendToBack(freeQ, &i, 0);

  xTaskCreatePinnedToCore(sensorTask,       "SensorTask",   4096, NULL, configMAX_PRIORITIES - 1, &sensorTaskHandle, 0);
  xTaskCreatePinnedToCore(udpTask,          "UDPTask",      8192, NULL, configMAX_PRIORITIES - 2, NULL, 1);
  xTaskCreatePinnedToCore(loggerTask,       "LoggerTask",   4096, NULL, 1, NULL, 1);
  xTaskCreatePinnedToCore(wifiWatchdogTask, "WiFiWatchdog", 4096, NULL, 1, NULL, 1);
  xTaskCreatePinnedToCore(monitorTask,      "MonitorTask",  2048, NULL, 1, NULL, 1);

  pinMode(ADXL_INT1, INPUT_PULLDOWN);
  attachInterrupt(digitalPinToInterrupt(ADXL_INT1), onWatermark, RISING);
  adxlStartFifoStream();

  Serial.println("[SYS] Sistema iniciado!");
  Serial.printf("[SYS] ODR: %d Hz | Watermark: %d | Buffer: %d | Pacote UDP: %d bytes\n",
    SAMPLE_RATE_HZ, FIFO_SAMPLES, BUFFER_SIZE, (int)(sizeof(Sample) * BUFFER_SIZE));
}

/* ============================================================
 * ========================= Loop =============================
 * ============================================================ */

void loop() {
  vTaskDelay(portMAX_DELAY);
}
