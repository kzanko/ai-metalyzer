#include <Arduino.h>
#include <SPI.h>

#include "metalyzer_signal_pipeline.h"

#include "soc/gpio_reg.h"
#include "soc/spi_reg.h"

#ifndef METALYZER_EMBEDDED_APP
#define METALYZER_EMBEDDED_APP 0
#endif

#if !METALYZER_EMBEDDED_APP

// ============================================================
// METALYZER - raw pulse-decay acquisition firmware
// ============================================================
//
// Flow:
// 1. The ESP32-S3 drives a short pulse through the search coil.
// 2. Immediately after the pulse, it samples the external ADC over SPI.
// 3. It captures 800 consecutive samples from the decay signal.
// 4. It converts the ADC word into the corrected 12-bit sample format.
// 5. It streams the result over serial:
//      CAS:<measured_sample_rate>\n
//      [800 x uint16_t little-endian]
//
// The Python tools use this packet format for live plotting, dataset capture,
// and live model inference.

// =============================
// Raw dataset acquisition mode
// =============================

// Capture configuration.
#define NUM_SAMPLES 800
#define TARGET_SAMPLE_RATE 937500
#define PULSE_US 18
#define SERIAL_BAUD 2000000
#define CPU_FREQ_HZ 240000000.0f

// Hardware pinout.
#define PULSE_PIN 5
#define CS_PIN    10
#define CLK_PIN   12
#define MISO_PIN  13

// Target timing between samples. The ESP32 cycle counter works in whole CPU
// cycles, so the measured sampling rate can be slightly different from the
// nominal target rate.
const uint32_t CYCLES_PER_SAMPLE = (uint32_t)(CPU_FREQ_HZ / TARGET_SAMPLE_RATE);

// Capture buffers. adcBuffer stores the raw 16-bit SPI word. raw12Buffer stores
// the corrected 12-bit value that is sent to the PC.
uint16_t adcBuffer[NUM_SAMPLES];
uint16_t raw12Buffer[NUM_SAMPLES];
float preprocessTensor[NUM_SAMPLES * 2];
float preprocessScratchA[NUM_SAMPLES];
float preprocessScratchB[NUM_SAMPLES];
metalyzer_shared::SignalStats latestSignalStats = {};

constexpr metalyzer_shared::PreprocessKind kDatasetPreprocess = metalyzer_shared::PreprocessKind::kNormV1;

// Measured sampling information. The PC tools receive the actual sampling rate
// instead of assuming the nominal target rate.
volatile uint32_t measured_sampling_cycles = 0;
volatile float measured_sample_rate = 0.0f;

// Fast SPI settings for the ADS7883 ADC.
SPISettings spiFast(40000000, MSBFIRST, SPI_MODE0);

// Captures one raw decay waveform and measures only the sampling loop timing.
void IRAM_ATTR fast_capture_decay() {
  float measuredSampleRate = 0.0f;
  uint32_t measuredSamplingCycles = 0;
  metalyzer_shared::fastCaptureDecay(
      adcBuffer,
      NUM_SAMPLES,
      PULSE_PIN,
      PULSE_US,
      CS_PIN,
      CYCLES_PER_SAMPLE,
      CPU_FREQ_HZ,
      measuredSampleRate,
      measuredSamplingCycles);
  measured_sample_rate = measuredSampleRate;
  measured_sampling_cycles = measuredSamplingCycles;
}

// Converts ADS7883 SPI words into corrected 12-bit ADC samples.
void IRAM_ATTR convert_to_12bit() {
  metalyzer_shared::convertTo12Bit(adcBuffer, raw12Buffer, NUM_SAMPLES);
}

void setup() {
  Serial.begin(SERIAL_BAUD);
  delay(1200);

  pinMode(PULSE_PIN, OUTPUT);
  digitalWrite(PULSE_PIN, LOW);

  pinMode(CS_PIN, OUTPUT);
  digitalWrite(CS_PIN, HIGH);

  SPI.begin(CLK_PIN, MISO_PIN, -1, CS_PIN);
}

void loop() {
  // Each loop iteration captures one new decay waveform.
  SPI.beginTransaction(spiFast);

  fast_capture_decay();
  convert_to_12bit();

  SPI.endTransaction();

  // The acquisition firmware uses the same signal-processing helpers as the
  // embedded inference firmware, which keeps capture and preprocessing aligned.
  latestSignalStats =
      metalyzer_shared::computeSignalStats(raw12Buffer, NUM_SAMPLES, 30, 20, 200);
  switch (kDatasetPreprocess) {
    case metalyzer_shared::PreprocessKind::kRawDiv4095V1:
      metalyzer_shared::preprocessRawDiv4095V1(raw12Buffer, preprocessTensor, NUM_SAMPLES, 4095.0f);
      break;
    case metalyzer_shared::PreprocessKind::kRawV1:
      metalyzer_shared::preprocessRawV1(raw12Buffer, preprocessTensor, NUM_SAMPLES);
      break;
    case metalyzer_shared::PreprocessKind::kNormV1:
      metalyzer_shared::preprocessNormV1(raw12Buffer, preprocessTensor, preprocessScratchA, NUM_SAMPLES, 30, 20, 200);
      break;
    case metalyzer_shared::PreprocessKind::kRmsV1:
      metalyzer_shared::preprocessRmsV1(raw12Buffer, preprocessTensor, preprocessScratchA, NUM_SAMPLES, 30);
      break;
    case metalyzer_shared::PreprocessKind::kTwoChannelV1:
      metalyzer_shared::preprocessTwoChannelV1(
          raw12Buffer, preprocessTensor, preprocessScratchA, preprocessScratchB, NUM_SAMPLES, 30, 20, 200, 4095.0f);
      break;
    case metalyzer_shared::PreprocessKind::kTwoChannelNormRmsV1:
      metalyzer_shared::preprocessTwoChannelNormRmsV1(
          raw12Buffer, preprocessTensor, preprocessScratchA, preprocessScratchB, NUM_SAMPLES, 30, 20, 200);
      break;
  }

  // Packet format for Python tools:
  // CAS:<measured_fs>\n
  // [NUM_SAMPLES * uint16_t little-endian]
  Serial.print("CAS:");
  Serial.println(measured_sample_rate, 1);
  Serial.write((uint8_t*)raw12Buffer, NUM_SAMPLES * sizeof(uint16_t));

  // Short pause to reduce serial-link and PC-side load.
  delay(5);
}

#endif
