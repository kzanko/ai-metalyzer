#pragma once

#include <Arduino.h>
#include <SPI.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "soc/gpio_reg.h"
#include "soc/spi_reg.h"

namespace metalyzer_shared {

enum class PreprocessKind : uint8_t {
  kNormV1 = 0,
  kRmsV1,
  kTwoChannelV1,
  kTwoChannelNormRmsV1,
  kRawV1,
  kRawDiv4095V1,
};

struct SignalStats {
  float baseline;
  float peak;
  float peakToPeak;
  float rms;
  float normRef;
};

inline void IRAM_ATTR fastCaptureDecay(
    uint16_t* adcBuffer,
    uint32_t numSamples,
    uint32_t pulsePin,
    uint32_t pulseUs,
    uint32_t csPin,
    uint32_t cyclesPerSample,
    float cpuFreqHz,
    float& measuredSampleRate,
    uint32_t& measuredSamplingCycles) {
  // Keep the pulse and ADC warm-up in the same critical section as sampling so
  // the first raw samples stay aligned between acquisition-only and AI builds.
  portDISABLE_INTERRUPTS();
  digitalWrite(pulsePin, HIGH);
  delayMicroseconds(pulseUs);
  digitalWrite(pulsePin, LOW);

  SPI.transfer16(0x0000);

  uint32_t nextSampleTime = ESP.getCycleCount() + cyclesPerSample;
  const uint32_t captureStartCycles = ESP.getCycleCount();

  for (uint32_t i = 0; i < numSamples; ++i) {
    REG_WRITE(GPIO_OUT_W1TC_REG, 1UL << csPin);
    WRITE_PERI_REG(SPI_CMD_REG(2), SPI_USR);
    while (READ_PERI_REG(SPI_CMD_REG(2)) & SPI_USR) {
    }
    adcBuffer[i] = READ_PERI_REG(SPI_W0_REG(2));
    REG_WRITE(GPIO_OUT_W1TS_REG, 1UL << csPin);

    while (ESP.getCycleCount() < nextSampleTime) {
    }
    nextSampleTime += cyclesPerSample;
  }

  const uint32_t captureEndCycles = ESP.getCycleCount();
  portENABLE_INTERRUPTS();

  measuredSamplingCycles = captureEndCycles - captureStartCycles;
  if (measuredSamplingCycles > 0U) {
    measuredSampleRate = (cpuFreqHz * static_cast<float>(numSamples - 1U)) /
                         static_cast<float>(measuredSamplingCycles);
  } else {
    measuredSampleRate = 0.0f;
  }
}

inline void IRAM_ATTR convertTo12Bit(const uint16_t* adcBuffer, uint16_t* raw12Buffer, uint32_t numSamples) {
  for (uint32_t i = 0; i < numSamples; ++i) {
    const uint16_t swapped = static_cast<uint16_t>((adcBuffer[i] >> 8U) | (adcBuffer[i] << 8U));
    raw12Buffer[i] = static_cast<uint16_t>((swapped >> 2U) & 0x0FFFU);
  }
}

inline SignalStats computeSignalStats(
    const uint16_t* raw,
    uint32_t numSamples,
    size_t baselineSamples,
    size_t normStart,
    size_t normEnd) {
  SignalStats stats = {};
  float baseline = 0.0f;

  for (size_t i = 0; i < baselineSamples; ++i) {
    baseline += static_cast<float>(raw[i]);
  }
  baseline /= static_cast<float>(baselineSamples);

  float peak = static_cast<float>(raw[0]);
  float minValue = static_cast<float>(raw[0]);
  float centeredSumSq = 0.0f;
  float normRef = 0.0f;

  for (uint32_t i = 0; i < numSamples; ++i) {
    const float value = static_cast<float>(raw[i]);
    const float centered = value - baseline;
    centeredSumSq += centered * centered;
    if (value > peak) {
      peak = value;
    }
    if (value < minValue) {
      minValue = value;
    }
    if (i >= normStart && i < normEnd) {
      const float absCentered = fabsf(centered);
      if (absCentered > normRef) {
        normRef = absCentered;
      }
    }
  }

  stats.baseline = baseline;
  stats.peak = peak;
  stats.peakToPeak = peak - minValue;
  stats.rms = sqrtf(centeredSumSq / static_cast<float>(numSamples));
  stats.normRef = normRef;
  return stats;
}

inline void preprocessNormV1(
    const uint16_t* raw,
    float* out,
    float* scratch,
    uint32_t numSamples,
    size_t baselineSamples,
    size_t normStart,
    size_t normEnd) {
  float baseline = 0.0f;
  for (size_t i = 0; i < baselineSamples; ++i) {
    baseline += static_cast<float>(raw[i]);
  }
  baseline /= static_cast<float>(baselineSamples);

  float ref = 0.0f;
  for (uint32_t i = 0; i < numSamples; ++i) {
    scratch[i] = static_cast<float>(raw[i]) - baseline;
    if (i >= normStart && i < normEnd) {
      const float absValue = fabsf(scratch[i]);
      if (absValue > ref) {
        ref = absValue;
      }
    }
  }

  const float denom = ref + 1e-6f;
  for (uint32_t i = 0; i < numSamples; ++i) {
    out[i] = scratch[i] / denom;
  }
}

inline void preprocessRawV1(
    const uint16_t* raw,
    float* out,
    uint32_t numSamples) {
  for (uint32_t i = 0; i < numSamples; ++i) {
    out[i] = static_cast<float>(raw[i]);
  }
}

inline void preprocessRawDiv4095V1(
    const uint16_t* raw,
    float* out,
    uint32_t numSamples,
    float adcMaxValue) {
  const float denom = adcMaxValue > 0.0f ? adcMaxValue : 1.0f;
  for (uint32_t i = 0; i < numSamples; ++i) {
    out[i] = static_cast<float>(raw[i]) / denom;
  }
}

inline void preprocessRmsV1(
    const uint16_t* raw,
    float* out,
    float* scratch,
    uint32_t numSamples,
    size_t baselineSamples) {
  float baseline = 0.0f;
  for (size_t i = 0; i < baselineSamples; ++i) {
    baseline += static_cast<float>(raw[i]);
  }
  baseline /= static_cast<float>(baselineSamples);

  float energy = 0.0f;
  for (uint32_t i = 0; i < numSamples; ++i) {
    scratch[i] = static_cast<float>(raw[i]) - baseline;
    energy += scratch[i] * scratch[i];
  }

  const float rms = sqrtf(energy / static_cast<float>(numSamples)) + 1e-6f;
  for (uint32_t i = 0; i < numSamples; ++i) {
    out[i] = scratch[i] / rms;
  }
}

inline void preprocessTwoChannelV1(
    const uint16_t* raw,
    float* out,
    float* scratchA,
    float* scratchB,
    uint32_t numSamples,
    size_t baselineSamples,
    size_t normStart,
    size_t normEnd,
    float adcMaxValue) {
  preprocessNormV1(raw, scratchB, scratchA, numSamples, baselineSamples, normStart, normEnd);
  for (uint32_t i = 0; i < numSamples; ++i) {
    out[(i * 2U)] = scratchB[i];
    out[(i * 2U) + 1U] = scratchA[i] / adcMaxValue;
  }
}

inline void preprocessTwoChannelNormRmsV1(
    const uint16_t* raw,
    float* out,
    float* scratchA,
    float* scratchB,
    uint32_t numSamples,
    size_t baselineSamples,
    size_t normStart,
    size_t normEnd) {
  preprocessNormV1(raw, scratchA, scratchA, numSamples, baselineSamples, normStart, normEnd);
  preprocessRmsV1(raw, scratchB, scratchB, numSamples, baselineSamples);
  for (uint32_t i = 0; i < numSamples; ++i) {
    out[(i * 2U)] = scratchA[i];
    out[(i * 2U) + 1U] = scratchB[i];
  }
}

}  // namespace metalyzer_shared
