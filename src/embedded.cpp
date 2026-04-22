#include <Arduino.h>

#ifndef METALYZER_EMBEDDED_APP
#define METALYZER_EMBEDDED_APP 0
#endif

#if METALYZER_EMBEDDED_APP

#include <SPI.h>
#include <Wire.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "metalyzer_signal_pipeline.h"

#include "soc/gpio_reg.h"
#include "soc/spi_reg.h"

#if __has_include("generated/metal_model_selection.h")
#include "generated/metal_model_selection.h"
#define METALYZER_HAS_GENERATED_MODEL 1
#else
#define METALYZER_HAS_GENERATED_MODEL 0
#endif

#if METALYZER_HAS_GENERATED_MODEL && __has_include("Chirale_TensorFlowLite.h")
#define METALYZER_HAS_TFLM 1
#include "Chirale_TensorFlowLite.h"
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/micro/tflite_bridge/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#else
#define METALYZER_HAS_TFLM 0
#endif

namespace metalyzer {

#if METALYZER_HAS_GENERATED_MODEL
constexpr uint32_t kNumSamples = static_cast<uint32_t>(metalyzer_generated::kModelInputLength);
#else
constexpr uint32_t kNumSamples = 800;
#endif
constexpr uint32_t kSerialBaud = 115200;
constexpr uint32_t kTargetSampleRate = 937500;
constexpr uint32_t kPulseUs = 18;
constexpr float kCpuFreqHz = 240000000.0f;
constexpr uint32_t kDisplayRefreshMs = 250;
constexpr uint32_t kLogRefreshMs = 1000;
constexpr uint32_t kCaptureIdleMs = 25;
constexpr const char* kFirmwareTag = "EMB A7";
constexpr uint8_t kMaxInputChannels = 2;
constexpr uint8_t kMaxClasses = 8;
constexpr uint8_t kSmoothingWindow = 3;
constexpr size_t kDebugDumpChunkValues = 16;
constexpr size_t kSerialCommandBufferSize = 48;
#if METALYZER_HAS_GENERATED_MODEL
constexpr size_t kBaselineSamples = metalyzer_generated::kBaselineSamples;
constexpr size_t kNormStart = metalyzer_generated::kNormStart;
constexpr size_t kNormEnd = metalyzer_generated::kNormEnd;
#else
constexpr size_t kBaselineSamples = 30;
constexpr size_t kNormStart = 20;
constexpr size_t kNormEnd = 200;
#endif
constexpr float kAdcMaxValue = 4095.0f;
constexpr uint8_t kOledAddress = 0x3C;
constexpr int kOledSdaPin = 1;
constexpr int kOledSclPin = 2;
constexpr uint8_t kDisplayColumns = 128;
constexpr uint8_t kDisplayPages = 8;
constexpr uint8_t kCharsPerLine = 21;
constexpr uint8_t kDisplayTopPaddingPages = 1;
constexpr uint8_t kResultTextScale = 2;
constexpr uint8_t kResultTextY = 18;
constexpr uint8_t kResultTextPaddingX = 4;
constexpr uint8_t kResultGroupGap = 10;
constexpr uint8_t kProgressBarX = 16;
constexpr uint8_t kProgressBarY = 48;
constexpr uint8_t kProgressBarWidth = 96;
constexpr uint8_t kProgressBarHeight = 10;
constexpr size_t kFeatureValueCount = kNumSamples * kMaxInputChannels;
constexpr size_t kTflmArenaBytes = 192 * 1024;

constexpr int kPulsePin = 5;
constexpr int kCsPin = 10;
constexpr int kClkPin = 12;
constexpr int kMisoPin = 13;

constexpr uint32_t kCyclesPerSample = static_cast<uint32_t>(kCpuFreqHz / static_cast<float>(kTargetSampleRate));

using metalyzer_shared::PreprocessKind;
using SignalStats = metalyzer_shared::SignalStats;

// Main fallback preprocessing switch for embedded inference. Keep this aligned
// with the preprocessing variant used by the exported Python model.
constexpr PreprocessKind kManualPreprocess = PreprocessKind::kNormV1;

struct CapturePacket {
  uint16_t raw[kNumSamples];
  float sampleRateHz;
  uint32_t captureDurationCycles;
  uint32_t captureSeq;
  uint32_t timestampMs;
};

struct FeatureTensor {
  float values[kFeatureValueCount];
  uint8_t channels;
};

struct InferenceSnapshot {
  bool hasCapture;
  bool hasPrediction;
  bool modelReady;
  uint8_t classCount;
  uint8_t topIndex;
  uint8_t secondIndex;
  float topConfidence;
  float probabilities[kMaxClasses];
  float sampleRateHz;
  float inferenceMs;
  uint32_t captureSeq;
  uint32_t timestampMs;
  SignalStats stats;
  char status[48];
  char backend[24];
};

SPISettings gSpiFast(40000000, MSBFIRST, SPI_MODE0);

uint16_t gAdcScratch[kNumSamples];
uint16_t gRawScratch[kNumSamples];
float gPreprocessScratchA[kNumSamples];
float gPreprocessScratchB[kNumSamples];
FeatureTensor gFeatureTensorScratch = {};
CapturePacket gInferencePacketScratch = {};
float gSmoothedProbScratch[kMaxClasses] = {};
CapturePacket gCaptureSlots[2];
volatile uint8_t gLatestCaptureSlot = 0;
volatile uint32_t gLatestCaptureSeq = 0;
portMUX_TYPE gCaptureMux = portMUX_INITIALIZER_UNLOCKED;
portMUX_TYPE gSnapshotMux = portMUX_INITIALIZER_UNLOCKED;
SemaphoreHandle_t gCaptureReadySemaphore = nullptr;
SemaphoreHandle_t gInferenceDoneSemaphore = nullptr;
InferenceSnapshot gLatestSnapshot = {};
char gSerialCommandBuffer[kSerialCommandBufferSize] = {};
size_t gSerialCommandLength = 0;
bool gDebugDumpRequested = false;

const char* const kDefaultLabels[] = {"Air", "Al", "Cu", "Fe", "cumix"};
constexpr uint8_t kDefaultLabelCount = sizeof(kDefaultLabels) / sizeof(kDefaultLabels[0]);

void copyText(char* dst, size_t dstSize, const char* src);

const char* activeRunName() {
#if METALYZER_HAS_GENERATED_MODEL
  return metalyzer_generated::kRunName;
#else
  return "no_model_selected";
#endif
}

const char* copyLabel(uint8_t index) {
#if METALYZER_HAS_GENERATED_MODEL
  if (index < metalyzer_generated::kLabelCount) {
    return metalyzer_generated::kLabelTable[index];
  }
#endif
  if (index < kDefaultLabelCount) {
    return kDefaultLabels[index];
  }
  return "Unknown";
}

void formatShortLabel(const char* label, char* dst, size_t dstSize) {
  if (dstSize == 0) {
    return;
  }

  if (label == nullptr || label[0] == '\0') {
    copyText(dst, dstSize, "--");
    return;
  }

  if (strcmp(label, "Air") == 0) {
    copyText(dst, dstSize, "AIR");
    return;
  }
  if (strcmp(label, "Al") == 0) {
    copyText(dst, dstSize, "AL");
    return;
  }
  if (strcmp(label, "Cu") == 0) {
    copyText(dst, dstSize, "CU");
    return;
  }
  if (strcmp(label, "Fe") == 0) {
    copyText(dst, dstSize, "FE");
    return;
  }
  if (strcmp(label, "cumix") == 0) {
    copyText(dst, dstSize, "CU MX");
    return;
  }

  size_t out = 0;
  bool lastWasSpace = false;
  for (size_t i = 0; label[i] != '\0' && out + 1 < dstSize; ++i) {
    char c = label[i];
    if (c >= 'a' && c <= 'z') {
      c = static_cast<char>(c - 'a' + 'A');
    }

    const bool isAlphaNum = (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
    if (isAlphaNum) {
      dst[out++] = c;
      lastWasSpace = false;
      continue;
    }

    if (!lastWasSpace && out > 0U) {
      dst[out++] = ' ';
      lastWasSpace = true;
    }
  }

  while (out > 0U && dst[out - 1U] == ' ') {
    --out;
  }
  dst[out] = '\0';

  if (out == 0U) {
    copyText(dst, dstSize, "--");
  }
}

uint8_t configuredClassCount() {
#if METALYZER_HAS_GENERATED_MODEL
  return static_cast<uint8_t>(metalyzer_generated::kLabelCount);
#else
  return kDefaultLabelCount;
#endif
}

uint8_t configuredInputChannels() {
#if METALYZER_HAS_GENERATED_MODEL
  return static_cast<uint8_t>(metalyzer_generated::kModelInputChannels);
#else
  return (kManualPreprocess == PreprocessKind::kNormV1 || kManualPreprocess == PreprocessKind::kRmsV1 ||
          kManualPreprocess == PreprocessKind::kRawV1 || kManualPreprocess == PreprocessKind::kRawDiv4095V1)
             ? 1
             : 2;
#endif
}

const char* preprocessName(PreprocessKind kind) {
  switch (kind) {
    case PreprocessKind::kRawDiv4095V1:
      return "raw_div4095_v1";
    case PreprocessKind::kRawV1:
      return "raw_v1";
    case PreprocessKind::kNormV1:
      return "norm_v1";
    case PreprocessKind::kRmsV1:
      return "rms_v1";
    case PreprocessKind::kTwoChannelV1:
      return "two_channel_v1";
    case PreprocessKind::kTwoChannelNormRmsV1:
      return "two_channel_norm_rms_v1";
    default:
      return "unknown";
  }
}

PreprocessKind parsePreprocessName(const char* name) {
  if (name == nullptr) {
    return kManualPreprocess;
  }
  if (strcmp(name, "raw_div4095_v1") == 0) {
    return PreprocessKind::kRawDiv4095V1;
  }
  if (strcmp(name, "raw_v1") == 0) {
    return PreprocessKind::kRawV1;
  }
  if (strcmp(name, "norm_v1") == 0) {
    return PreprocessKind::kNormV1;
  }
  if (strcmp(name, "rms_v1") == 0) {
    return PreprocessKind::kRmsV1;
  }
  if (strcmp(name, "two_channel_v1") == 0) {
    return PreprocessKind::kTwoChannelV1;
  }
  if (strcmp(name, "two_channel_norm_rms_v1") == 0) {
    return PreprocessKind::kTwoChannelNormRmsV1;
  }
  return kManualPreprocess;
}

PreprocessKind activePreprocessKind() {
#if METALYZER_HAS_GENERATED_MODEL
  return parsePreprocessName(metalyzer_generated::kPreprocessName);
#else
  return kManualPreprocess;
#endif
}

void copyText(char* dst, size_t dstSize, const char* src) {
  if (dstSize == 0) {
    return;
  }
  if (src == nullptr) {
    dst[0] = '\0';
    return;
  }
  size_t i = 0;
  for (; i + 1 < dstSize && src[i] != '\0'; ++i) {
    dst[i] = src[i];
  }
  dst[i] = '\0';
}

float clampFloat(float value, float low, float high) {
  if (value < low) {
    return low;
  }
  if (value > high) {
    return high;
  }
  return value;
}

uint8_t clampToByte(int value) {
  if (value < 0) {
    return 0;
  }
  if (value > 255) {
    return 255;
  }
  return static_cast<uint8_t>(value);
}

void preprocessNormV1(const uint16_t* raw, float* out) {
  metalyzer_shared::preprocessNormV1(raw, out, gPreprocessScratchA, kNumSamples, kBaselineSamples, kNormStart, kNormEnd);
}

void preprocessRawV1(const uint16_t* raw, float* out) {
  metalyzer_shared::preprocessRawV1(raw, out, kNumSamples);
}

void preprocessRawDiv4095V1(const uint16_t* raw, float* out) {
  metalyzer_shared::preprocessRawDiv4095V1(raw, out, kNumSamples, kAdcMaxValue);
}

void preprocessRmsV1(const uint16_t* raw, float* out) {
  metalyzer_shared::preprocessRmsV1(raw, out, gPreprocessScratchA, kNumSamples, kBaselineSamples);
}

SignalStats computeSignalStats(const uint16_t* raw) {
  return metalyzer_shared::computeSignalStats(raw, kNumSamples, kBaselineSamples, kNormStart, kNormEnd);
}

void applyPreprocess(const uint16_t* raw, FeatureTensor& tensor) {
  switch (activePreprocessKind()) {
    case PreprocessKind::kRawDiv4095V1: {
      tensor.channels = 1;
      preprocessRawDiv4095V1(raw, tensor.values);
      break;
    }
    case PreprocessKind::kRawV1: {
      tensor.channels = 1;
      preprocessRawV1(raw, tensor.values);
      break;
    }
    case PreprocessKind::kNormV1: {
      tensor.channels = 1;
      preprocessNormV1(raw, tensor.values);
      break;
    }
    case PreprocessKind::kRmsV1: {
      tensor.channels = 1;
      preprocessRmsV1(raw, tensor.values);
      break;
    }
    case PreprocessKind::kTwoChannelV1: {
      tensor.channels = 2;
      metalyzer_shared::preprocessTwoChannelV1(
          raw, tensor.values, gPreprocessScratchA, gPreprocessScratchB, kNumSamples, kBaselineSamples, kNormStart, kNormEnd,
          kAdcMaxValue);
      break;
    }
    case PreprocessKind::kTwoChannelNormRmsV1:
    default: {
      tensor.channels = 2;
      metalyzer_shared::preprocessTwoChannelNormRmsV1(
          raw, tensor.values, gPreprocessScratchA, gPreprocessScratchB, kNumSamples, kBaselineSamples, kNormStart, kNormEnd);
      break;
    }
  }
}

class TinySsd1306TextDisplay {
 public:
  bool begin() {
    Wire.begin(kOledSdaPin, kOledSclPin, 400000U);
    delay(25);

    const uint8_t initSequence[] = {
        0xAE, 0xD5, 0x80, 0xA8, 0x3F, 0xD3, 0x00, 0x40, 0x8D,
        0x14, 0x20, 0x00, 0xA1, 0xC8, 0xDA, 0x12, 0x81, 0xCF,
        0xD9, 0xF1, 0xDB, 0x40, 0xA4, 0xA6, 0xAF,
    };

    for (uint8_t cmd : initSequence) {
      if (!sendCommand(cmd)) {
        available_ = false;
        return false;
      }
    }

    clear();
    flush();
    available_ = true;
    return true;
  }

  bool available() const { return available_; }

  void clear() { memset(buffer_, 0, sizeof(buffer_)); }

  void writeLine(uint8_t line, const char* text) {
    if (line >= kDisplayPages) {
      return;
    }
    memset(&buffer_[line * kDisplayColumns], 0, kDisplayColumns);

    uint8_t column = 0;
    for (size_t i = 0; text[i] != '\0' && column + 6 <= kDisplayColumns; ++i) {
      drawChar(line, column, text[i]);
      column += 6;
    }
  }

  void writeCenteredLine(uint8_t line, const char* text) {
    char padded[kCharsPerLine + 1];
    memset(padded, ' ', sizeof(padded));
    padded[kCharsPerLine] = '\0';

    size_t textLen = strlen(text);
    if (textLen > kCharsPerLine) {
      textLen = kCharsPerLine;
    }
    const size_t leftPad = (kCharsPerLine - textLen) / 2U;
    memcpy(&padded[leftPad], text, textLen);
    writeLine(line, padded);
  }

  uint8_t textPixelWidth(const char* text, uint8_t scale = 1) const {
    if (text == nullptr || text[0] == '\0' || scale == 0U) {
      return 0;
    }

    uint8_t width = 0;
    for (size_t i = 0; text[i] != '\0'; ++i) {
      width = static_cast<uint8_t>(width + (5U * scale) + scale);
    }
    return width;
  }

  void drawText(uint8_t x, uint8_t y, const char* text, uint8_t scale = 1) {
    if (text == nullptr || scale == 0U) {
      return;
    }

    uint8_t cursorX = x;
    for (size_t i = 0; text[i] != '\0'; ++i) {
      drawCharScaled(cursorX, y, text[i], scale);
      cursorX = static_cast<uint8_t>(cursorX + (5U * scale) + scale);
    }
  }

  void setPixel(uint8_t x, uint8_t y, bool on = true) {
    if (x >= kDisplayColumns || y >= (kDisplayPages * 8U)) {
      return;
    }

    const uint16_t index = static_cast<uint16_t>((y / 8U) * kDisplayColumns) + x;
    const uint8_t mask = static_cast<uint8_t>(1U << (y & 0x07U));
    if (on) {
      buffer_[index] |= mask;
    } else {
      buffer_[index] &= static_cast<uint8_t>(~mask);
    }
  }

  void drawRect(uint8_t x, uint8_t y, uint8_t width, uint8_t height) {
    if (width == 0U || height == 0U) {
      return;
    }

    const uint8_t xEnd = static_cast<uint8_t>(x + width - 1U);
    const uint8_t yEnd = static_cast<uint8_t>(y + height - 1U);
    for (uint8_t xi = x; xi <= xEnd; ++xi) {
      setPixel(xi, y, true);
      setPixel(xi, yEnd, true);
    }
    for (uint8_t yi = y; yi <= yEnd; ++yi) {
      setPixel(x, yi, true);
      setPixel(xEnd, yi, true);
    }
  }

  void fillRect(uint8_t x, uint8_t y, uint8_t width, uint8_t height) {
    if (width == 0U || height == 0U) {
      return;
    }

    const uint8_t xEnd = static_cast<uint8_t>(x + width);
    const uint8_t yEnd = static_cast<uint8_t>(y + height);
    for (uint8_t yi = y; yi < yEnd; ++yi) {
      for (uint8_t xi = x; xi < xEnd; ++xi) {
        setPixel(xi, yi, true);
      }
    }
  }

  void flush() {
    if (!available_) {
      return;
    }
    for (uint8_t page = 0; page < kDisplayPages; ++page) {
      sendCommand(static_cast<uint8_t>(0xB0 | page));
      sendCommand(0x00);
      sendCommand(0x10);
      for (uint8_t offset = 0; offset < kDisplayColumns; offset += 16) {
        Wire.beginTransmission(kOledAddress);
        Wire.write(0x40);
        for (uint8_t i = 0; i < 16; ++i) {
          Wire.write(buffer_[(page * kDisplayColumns) + offset + i]);
        }
        Wire.endTransmission();
      }
    }
  }

 private:
  bool sendCommand(uint8_t command) {
    Wire.beginTransmission(kOledAddress);
    Wire.write(0x00);
    Wire.write(command);
    return Wire.endTransmission() == 0;
  }

  const uint8_t* glyphFor(char c) const {
    static const uint8_t kSpace[] = {0x00, 0x00, 0x00, 0x00, 0x00};
    static const uint8_t kUnknown[] = {0x02, 0x01, 0x51, 0x09, 0x06};
    static const uint8_t kPercent[] = {0x62, 0x64, 0x08, 0x13, 0x23};
    static const uint8_t kDash[] = {0x08, 0x08, 0x08, 0x08, 0x08};
    static const uint8_t kDot[] = {0x00, 0x60, 0x60, 0x00, 0x00};
    static const uint8_t kColon[] = {0x00, 0x36, 0x36, 0x00, 0x00};
    static const uint8_t kSlash[] = {0x20, 0x10, 0x08, 0x04, 0x02};
    static const uint8_t kUnderscore[] = {0x40, 0x40, 0x40, 0x40, 0x40};
    static const uint8_t kEqual[] = {0x14, 0x14, 0x14, 0x14, 0x14};

    static const uint8_t kDigits[][5] = {
        {0x3E, 0x51, 0x49, 0x45, 0x3E}, {0x00, 0x42, 0x7F, 0x40, 0x00},
        {0x42, 0x61, 0x51, 0x49, 0x46}, {0x21, 0x41, 0x45, 0x4B, 0x31},
        {0x18, 0x14, 0x12, 0x7F, 0x10}, {0x27, 0x45, 0x45, 0x45, 0x39},
        {0x3C, 0x4A, 0x49, 0x49, 0x30}, {0x01, 0x71, 0x09, 0x05, 0x03},
        {0x36, 0x49, 0x49, 0x49, 0x36}, {0x06, 0x49, 0x49, 0x29, 0x1E},
    };

    static const uint8_t kLetters[][5] = {
        {0x7E, 0x11, 0x11, 0x11, 0x7E}, {0x7F, 0x49, 0x49, 0x49, 0x36},
        {0x3E, 0x41, 0x41, 0x41, 0x22}, {0x7F, 0x41, 0x41, 0x22, 0x1C},
        {0x7F, 0x49, 0x49, 0x49, 0x41}, {0x7F, 0x09, 0x09, 0x09, 0x01},
        {0x3E, 0x41, 0x49, 0x49, 0x7A}, {0x7F, 0x08, 0x08, 0x08, 0x7F},
        {0x00, 0x41, 0x7F, 0x41, 0x00}, {0x20, 0x40, 0x41, 0x3F, 0x01},
        {0x7F, 0x08, 0x14, 0x22, 0x41}, {0x7F, 0x40, 0x40, 0x40, 0x40},
        {0x7F, 0x02, 0x0C, 0x02, 0x7F}, {0x7F, 0x04, 0x08, 0x10, 0x7F},
        {0x3E, 0x41, 0x41, 0x41, 0x3E}, {0x7F, 0x09, 0x09, 0x09, 0x06},
        {0x3E, 0x41, 0x51, 0x21, 0x5E}, {0x7F, 0x09, 0x19, 0x29, 0x46},
        {0x46, 0x49, 0x49, 0x49, 0x31}, {0x01, 0x01, 0x7F, 0x01, 0x01},
        {0x3F, 0x40, 0x40, 0x40, 0x3F}, {0x1F, 0x20, 0x40, 0x20, 0x1F},
        {0x7F, 0x20, 0x18, 0x20, 0x7F}, {0x63, 0x14, 0x08, 0x14, 0x63},
        {0x03, 0x04, 0x78, 0x04, 0x03}, {0x61, 0x51, 0x49, 0x45, 0x43},
    };

    if (c >= 'a' && c <= 'z') {
      c = static_cast<char>(c - 'a' + 'A');
    }
    if (c >= '0' && c <= '9') {
      return kDigits[c - '0'];
    }
    if (c >= 'A' && c <= 'Z') {
      return kLetters[c - 'A'];
    }

    switch (c) {
      case ' ':
        return kSpace;
      case '%':
        return kPercent;
      case '-':
        return kDash;
      case '.':
        return kDot;
      case ':':
        return kColon;
      case '/':
        return kSlash;
      case '_':
        return kUnderscore;
      case '=':
        return kEqual;
      default:
        return kUnknown;
    }
  }

  void drawChar(uint8_t line, uint8_t column, char c) {
    const uint8_t* glyph = glyphFor(c);
    const size_t base = (line * kDisplayColumns) + column;
    for (uint8_t i = 0; i < 5; ++i) {
      if ((base + i) < sizeof(buffer_)) {
        buffer_[base + i] = glyph[i];
      }
    }
    if ((base + 5) < sizeof(buffer_)) {
      buffer_[base + 5] = 0x00;
    }
  }

  void drawCharScaled(uint8_t x, uint8_t y, char c, uint8_t scale) {
    const uint8_t* glyph = glyphFor(c);
    for (uint8_t column = 0; column < 5; ++column) {
      for (uint8_t row = 0; row < 7; ++row) {
        if ((glyph[column] & (1U << row)) == 0U) {
          continue;
        }
        fillRect(
            static_cast<uint8_t>(x + (column * scale)),
            static_cast<uint8_t>(y + (row * scale)),
            scale,
            scale);
      }
    }
  }

  bool available_ = false;
  uint8_t buffer_[kDisplayColumns * kDisplayPages] = {};
};

class IModelBackend {
 public:
  virtual ~IModelBackend() = default;
  virtual bool begin(char* status, size_t statusSize) = 0;
  virtual bool predict(const FeatureTensor& tensor, InferenceSnapshot& snapshot) = 0;
  virtual const char* name() const = 0;
};

class MissingModelBackend final : public IModelBackend {
 public:
  bool begin(char* status, size_t statusSize) override {
    copyText(status, statusSize, "No TFLM model");
    return false;
  }

  bool predict(const FeatureTensor&, InferenceSnapshot& snapshot) override {
    snapshot.modelReady = false;
    snapshot.hasPrediction = false;
    snapshot.classCount = configuredClassCount();
    snapshot.topIndex = 0;
    snapshot.secondIndex = 0;
    snapshot.topConfidence = 0.0f;
    memset(snapshot.probabilities, 0, sizeof(snapshot.probabilities));
    copyText(snapshot.status, sizeof(snapshot.status), "Generate model + add TFLM");
    copyText(snapshot.backend, sizeof(snapshot.backend), name());
    return false;
  }

  const char* name() const override { return "preview"; }
};

#if METALYZER_HAS_TFLM
class TflmModelBackend final : public IModelBackend {
 public:
  bool begin(char* status, size_t statusSize) override {
    tflite::InitializeTarget();
    model_ = tflite::GetModel(g_metal_model_uint8);
    if (model_ == nullptr) {
      copyText(status, statusSize, "Model header invalid");
      return false;
    }
    if (model_->version() != TFLITE_SCHEMA_VERSION) {
      copyText(status, statusSize, "Schema mismatch");
      return false;
    }

    static tflite::AllOpsResolver resolver;
    static tflite::MicroInterpreter staticInterpreter(
        model_,
        resolver,
        tensorArena_,
        sizeof(tensorArena_));
    interpreter_ = &staticInterpreter;

    if (interpreter_->AllocateTensors() != kTfLiteOk) {
      copyText(status, statusSize, "AllocateTensors failed");
      interpreter_ = nullptr;
      return false;
    }

    input_ = interpreter_->input(0);
    output_ = interpreter_->output(0);
    if (input_ == nullptr || output_ == nullptr) {
      copyText(status, statusSize, "Input/output missing");
      interpreter_ = nullptr;
      return false;
    }

    if (!supportsTensorType(input_->type) || !supportsTensorType(output_->type)) {
      copyText(status, statusSize, "Unsupported tensor type");
      interpreter_ = nullptr;
      return false;
    }

    copyText(status, statusSize, "TFLM model ready");
    return true;
  }

  bool predict(const FeatureTensor& tensor, InferenceSnapshot& snapshot) override {
    if (interpreter_ == nullptr || input_ == nullptr || output_ == nullptr) {
      copyText(snapshot.status, sizeof(snapshot.status), "Model not ready");
      snapshot.modelReady = false;
      snapshot.hasPrediction = false;
      return false;
    }

    const size_t valueCount = static_cast<size_t>(kNumSamples) * static_cast<size_t>(tensor.channels);
    const size_t inputElementCount = tensorElementCount(input_);

    if (input_->type == kTfLiteFloat32) {
      for (size_t i = 0; i < inputElementCount; ++i) {
        input_->data.f[i] = (i < valueCount) ? tensor.values[i] : 0.0f;
      }
    } else if (input_->type == kTfLiteUInt8) {
      const float inputScale =
          input_->params.scale > 0.0f ? input_->params.scale : metalyzer_generated::kInputScale;
      const int inputZeroPoint = input_->params.zero_point;
      for (size_t i = 0; i < inputElementCount; ++i) {
        if (i < valueCount) {
          const int quantized = static_cast<int>(
              lroundf((tensor.values[i] / inputScale) + static_cast<float>(inputZeroPoint)));
          input_->data.uint8[i] = clampToByte(quantized);
        } else {
          input_->data.uint8[i] = static_cast<uint8_t>(inputZeroPoint);
        }
      }
    } else {
      copyText(snapshot.status, sizeof(snapshot.status), "Bad input tensor");
      snapshot.modelReady = false;
      snapshot.hasPrediction = false;
      return false;
    }

    const uint32_t startUs = micros();
    if (interpreter_->Invoke() != kTfLiteOk) {
      copyText(snapshot.status, sizeof(snapshot.status), "Invoke failed");
      snapshot.modelReady = false;
      snapshot.hasPrediction = false;
      return false;
    }
    snapshot.inferenceMs = static_cast<float>(micros() - startUs) / 1000.0f;

    const size_t outputElementCount = tensorElementCount(output_);
    uint8_t classCount = configuredClassCount();
    if (static_cast<size_t>(classCount) > outputElementCount) {
      classCount = static_cast<uint8_t>(outputElementCount);
    }
    float best = -1.0f;
    float second = -1.0f;
    uint8_t bestIndex = 0;
    uint8_t secondIndex = 0;

    for (uint8_t i = 0; i < classCount; ++i) {
      float prob = 0.0f;
      if (output_->type == kTfLiteFloat32) {
        prob = output_->data.f[i];
      } else if (output_->type == kTfLiteUInt8) {
        const float outputScale =
            output_->params.scale > 0.0f ? output_->params.scale : metalyzer_generated::kOutputScale;
        const int outputZeroPoint = output_->params.zero_point;
        prob = static_cast<float>(output_->data.uint8[i] - outputZeroPoint) * outputScale;
      } else {
        copyText(snapshot.status, sizeof(snapshot.status), "Bad output tensor");
        snapshot.modelReady = false;
        snapshot.hasPrediction = false;
        return false;
      }
      prob = clampFloat(prob, 0.0f, 1.0f);
      snapshot.probabilities[i] = prob;
      if (prob > best) {
        second = best;
        secondIndex = bestIndex;
        best = prob;
        bestIndex = i;
      } else if (prob > second) {
        second = prob;
        secondIndex = i;
      }
    }

    snapshot.classCount = classCount;
    snapshot.topIndex = bestIndex;
    snapshot.secondIndex = secondIndex;
    snapshot.topConfidence = best;
    snapshot.hasPrediction = true;
    snapshot.modelReady = true;
    copyText(snapshot.status, sizeof(snapshot.status), "Live inference");
    copyText(snapshot.backend, sizeof(snapshot.backend), name());
    return true;
  }

  const char* name() const override { return "tflm"; }

 private:
  bool supportsTensorType(TfLiteType type) const {
    return type == kTfLiteUInt8 || type == kTfLiteFloat32;
  }

  size_t tensorElementCount(const TfLiteTensor* tensor) const {
    if (tensor == nullptr) {
      return 0;
    }
    if (tensor->type == kTfLiteFloat32) {
      return static_cast<size_t>(tensor->bytes) / sizeof(float);
    }
    if (tensor->type == kTfLiteUInt8) {
      return static_cast<size_t>(tensor->bytes);
    }
    return 0;
  }

  const tflite::Model* model_ = nullptr;
  tflite::MicroInterpreter* interpreter_ = nullptr;
  TfLiteTensor* input_ = nullptr;
  TfLiteTensor* output_ = nullptr;
  alignas(16) uint8_t tensorArena_[kTflmArenaBytes] = {};
};
#endif

class ProbabilitySmoother {
 public:
  void reset() {
    memset(history_, 0, sizeof(history_));
    count_ = 0;
    head_ = 0;
  }

  void push(const float* probs, uint8_t classCount, float* out) {
    if (classCount == 0 || classCount > kMaxClasses) {
      return;
    }

    for (uint8_t i = 0; i < classCount; ++i) {
      history_[head_][i] = probs[i];
    }
    head_ = static_cast<uint8_t>((head_ + 1U) % kSmoothingWindow);
    if (count_ < kSmoothingWindow) {
      ++count_;
    }

    for (uint8_t i = 0; i < classCount; ++i) {
      float sum = 0.0f;
      for (uint8_t j = 0; j < count_; ++j) {
        sum += history_[j][i];
      }
      out[i] = sum / static_cast<float>(count_);
    }
  }

 private:
  float history_[kSmoothingWindow][kMaxClasses] = {};
  uint8_t count_ = 0;
  uint8_t head_ = 0;
};

TinySsd1306TextDisplay gDisplay;
MissingModelBackend gMissingModelBackend;
#if METALYZER_HAS_TFLM
TflmModelBackend gTflmBackend;
IModelBackend* gModelBackend = &gTflmBackend;
#else
IModelBackend* gModelBackend = &gMissingModelBackend;
#endif

void IRAM_ATTR fastCaptureDecay(uint16_t* adcBuffer, float& measuredSampleRate, uint32_t& measuredSamplingCycles) {
  metalyzer_shared::fastCaptureDecay(
      adcBuffer, kNumSamples, kPulsePin, kPulseUs, kCsPin, kCyclesPerSample, kCpuFreqHz, measuredSampleRate, measuredSamplingCycles);
}

void IRAM_ATTR convertTo12Bit(const uint16_t* adcBuffer, uint16_t* raw12Buffer) {
  metalyzer_shared::convertTo12Bit(adcBuffer, raw12Buffer, kNumSamples);
}

void publishSnapshot(const InferenceSnapshot& snapshot) {
  portENTER_CRITICAL(&gSnapshotMux);
  gLatestSnapshot = snapshot;
  portEXIT_CRITICAL(&gSnapshotMux);
}

InferenceSnapshot loadSnapshot() {
  InferenceSnapshot snapshot = {};
  portENTER_CRITICAL(&gSnapshotMux);
  snapshot = gLatestSnapshot;
  portEXIT_CRITICAL(&gSnapshotMux);
  return snapshot;
}

void renderStatusLines(uint8_t firstLine, const char* text) {
  if (text == nullptr || text[0] == '\0') {
    return;
  }

  char lineA[kCharsPerLine + 1];
  char lineB[kCharsPerLine + 1];
  memset(lineA, ' ', sizeof(lineA));
  memset(lineB, ' ', sizeof(lineB));
  lineA[kCharsPerLine] = '\0';
  lineB[kCharsPerLine] = '\0';

  size_t idx = 0;
  for (; idx < kCharsPerLine && text[idx] != '\0'; ++idx) {
    lineA[idx] = text[idx];
  }

  size_t idxB = 0;
  while (text[idx] != '\0' && idxB < kCharsPerLine) {
    lineB[idxB++] = text[idx++];
  }

  gDisplay.writeCenteredLine(firstLine, lineA);
  if (lineB[0] != ' ') {
    gDisplay.writeCenteredLine(static_cast<uint8_t>(firstLine + 1U), lineB);
  }
}

void renderProgressBar(float confidence) {
  const float clampedConfidence = clampFloat(confidence, 0.0f, 1.0f);
  const uint8_t innerWidth = static_cast<uint8_t>(kProgressBarWidth - 2U);
  const uint8_t fillWidth = static_cast<uint8_t>(lroundf(clampedConfidence * static_cast<float>(innerWidth)));

  gDisplay.drawRect(kProgressBarX, kProgressBarY, kProgressBarWidth, kProgressBarHeight);
  if (fillWidth > 0U) {
    gDisplay.fillRect(
        static_cast<uint8_t>(kProgressBarX + 1U),
        static_cast<uint8_t>(kProgressBarY + 1U),
        fillWidth,
        static_cast<uint8_t>(kProgressBarHeight - 2U));
  }
}

void publishCaptureHeartbeat(const CapturePacket& packet) {
  InferenceSnapshot snapshot = loadSnapshot();
  snapshot.hasCapture = true;
  snapshot.sampleRateHz = packet.sampleRateHz;
  snapshot.captureSeq = packet.captureSeq;
  snapshot.timestampMs = packet.timestampMs;
  snapshot.stats = computeSignalStats(packet.raw);
  if (!snapshot.hasPrediction) {
    if (snapshot.modelReady) {
      copyText(snapshot.status, sizeof(snapshot.status), "Capture OK");
    } else {
      copyText(snapshot.status, sizeof(snapshot.status), "Capture OK, model pending");
    }
  }
  publishSnapshot(snapshot);
}

void captureTask(void*) {
  uint8_t writeSlot = 0;

  while (true) {
    if (gInferenceDoneSemaphore != nullptr) {
      xSemaphoreTake(gInferenceDoneSemaphore, portMAX_DELAY);
    }

    float measuredFs = 0.0f;
    uint32_t measuredCycles = 0;

    SPI.beginTransaction(gSpiFast);
    fastCaptureDecay(gAdcScratch, measuredFs, measuredCycles);
    convertTo12Bit(gAdcScratch, gRawScratch);
    SPI.endTransaction();

    CapturePacket& packet = gCaptureSlots[writeSlot];
    memcpy(packet.raw, gRawScratch, sizeof(packet.raw));
    packet.sampleRateHz = measuredFs;
    packet.captureDurationCycles = measuredCycles;
    packet.timestampMs = millis();

    portENTER_CRITICAL(&gCaptureMux);
    ++gLatestCaptureSeq;
    packet.captureSeq = gLatestCaptureSeq;
    gLatestCaptureSlot = writeSlot;
    portEXIT_CRITICAL(&gCaptureMux);

    publishCaptureHeartbeat(packet);
    xSemaphoreGive(gCaptureReadySemaphore);
    writeSlot ^= 1U;

    vTaskDelay(pdMS_TO_TICKS(kCaptureIdleMs));
  }
}

void inferenceTask(void*) {
  ProbabilitySmoother smoother;
  smoother.reset();
  while (true) {
    if (xSemaphoreTake(gCaptureReadySemaphore, pdMS_TO_TICKS(100)) != pdTRUE) {
      continue;
    }

    portENTER_CRITICAL(&gCaptureMux);
    gInferencePacketScratch = gCaptureSlots[gLatestCaptureSlot];
    portEXIT_CRITICAL(&gCaptureMux);

    InferenceSnapshot snapshot = {};
    snapshot.hasCapture = true;
    snapshot.sampleRateHz = gInferencePacketScratch.sampleRateHz;
    snapshot.captureSeq = gInferencePacketScratch.captureSeq;
    snapshot.timestampMs = gInferencePacketScratch.timestampMs;
    snapshot.stats = computeSignalStats(gInferencePacketScratch.raw);
    snapshot.classCount = configuredClassCount();
    snapshot.inferenceMs = 0.0f;
    copyText(snapshot.backend, sizeof(snapshot.backend), gModelBackend->name());

    memset(&gFeatureTensorScratch, 0, sizeof(gFeatureTensorScratch));
    applyPreprocess(gInferencePacketScratch.raw, gFeatureTensorScratch);
    const bool predicted = gModelBackend->predict(gFeatureTensorScratch, snapshot);

    if (predicted && snapshot.classCount > 0U) {
      memset(gSmoothedProbScratch, 0, sizeof(gSmoothedProbScratch));
      smoother.push(snapshot.probabilities, snapshot.classCount, gSmoothedProbScratch);
      float best = -1.0f;
      float second = -1.0f;
      uint8_t bestIndex = 0;
      uint8_t secondIndex = 0;

      for (uint8_t i = 0; i < snapshot.classCount; ++i) {
        snapshot.probabilities[i] = gSmoothedProbScratch[i];
        if (gSmoothedProbScratch[i] > best) {
          second = best;
          secondIndex = bestIndex;
          best = gSmoothedProbScratch[i];
          bestIndex = i;
        } else if (gSmoothedProbScratch[i] > second) {
          second = gSmoothedProbScratch[i];
          secondIndex = i;
        }
      }

      snapshot.topIndex = bestIndex;
      snapshot.secondIndex = secondIndex;
      snapshot.topConfidence = best;
      snapshot.hasPrediction = true;
      snapshot.modelReady = true;
    } else {
      snapshot.hasPrediction = false;
      snapshot.modelReady = false;
    }

    publishSnapshot(snapshot);
    if (gInferenceDoneSemaphore != nullptr) {
      xSemaphoreGive(gInferenceDoneSemaphore);
    }
    vTaskDelay(pdMS_TO_TICKS(1));
  }
}

void renderDisplay(const InferenceSnapshot& snapshot) {
  char line[kCharsPerLine + 8];
  char shortLabel[12];
  const uint8_t spinner = static_cast<uint8_t>((millis() / 250U) % 4U);
  gDisplay.clear();

  if (snapshot.hasPrediction && snapshot.classCount > 0U) {
    formatShortLabel(copyLabel(snapshot.topIndex), shortLabel, sizeof(shortLabel));
    snprintf(line, sizeof(line), "%.0f%%", clampFloat(snapshot.topConfidence, 0.0f, 1.0f) * 100.0f);

    const uint8_t labelWidth = gDisplay.textPixelWidth(shortLabel, kResultTextScale);
    const uint8_t percentWidth = gDisplay.textPixelWidth(line, kResultTextScale);
    uint8_t groupGap = kResultGroupGap;
    uint16_t totalWidth = static_cast<uint16_t>(labelWidth) + groupGap + percentWidth;
    if (totalWidth > static_cast<uint16_t>(kDisplayColumns - (2U * kResultTextPaddingX))) {
      groupGap = 4;
      totalWidth = static_cast<uint16_t>(labelWidth) + groupGap + percentWidth;
    }
    uint8_t labelX = kResultTextPaddingX;
    if (totalWidth < kDisplayColumns) {
      labelX = static_cast<uint8_t>((kDisplayColumns - totalWidth) / 2U);
    }
    const uint8_t percentX = static_cast<uint8_t>(labelX + labelWidth + groupGap);

    gDisplay.drawText(labelX, kResultTextY, shortLabel, kResultTextScale);
    gDisplay.drawText(percentX, kResultTextY, line, kResultTextScale);
    renderProgressBar(snapshot.topConfidence);
  } else if (snapshot.hasCapture) {
    const char* waitingText = (spinner == 0U) ? "WAITING" : (spinner == 1U) ? "WAITING." : (spinner == 2U) ? "WAITING.." : "WAITING...";
    gDisplay.writeCenteredLine(static_cast<uint8_t>(kDisplayTopPaddingPages + 1U), waitingText);
    if (snapshot.status[0] != '\0') {
      renderStatusLines(static_cast<uint8_t>(kDisplayTopPaddingPages + 3U), snapshot.status);
    } else if (snapshot.modelReady) {
      gDisplay.writeCenteredLine(static_cast<uint8_t>(kDisplayTopPaddingPages + 3U), "PROCESSING");
    } else {
      gDisplay.writeCenteredLine(static_cast<uint8_t>(kDisplayTopPaddingPages + 3U), "MODEL");
      gDisplay.writeCenteredLine(static_cast<uint8_t>(kDisplayTopPaddingPages + 4U), "NOT READY");
    }
  } else {
    const char* waitingText = (spinner == 0U) ? "BOOTING" : (spinner == 1U) ? "BOOTING." : (spinner == 2U) ? "BOOTING.." : "BOOTING...";
    gDisplay.writeCenteredLine(static_cast<uint8_t>(kDisplayTopPaddingPages + 1U), waitingText);
    if (snapshot.status[0] != '\0') {
      renderStatusLines(static_cast<uint8_t>(kDisplayTopPaddingPages + 3U), snapshot.status);
    } else {
      gDisplay.writeCenteredLine(static_cast<uint8_t>(kDisplayTopPaddingPages + 3U), "NO DATA");
    }
  }
  gDisplay.flush();
}

void logSnapshot(const InferenceSnapshot& snapshot) {
  if (!snapshot.hasCapture) {
    Serial.println("[embedded] waiting for capture");
    return;
  }

  Serial.printf(
      "[embedded] seq=%lu fs=%.1fHz preprocess=%s backend=%s status=%s\n",
      static_cast<unsigned long>(snapshot.captureSeq),
      snapshot.sampleRateHz,
      preprocessName(activePreprocessKind()),
      snapshot.backend,
      snapshot.status);

  Serial.printf(
      "[embedded] stats baseline=%.1f ref=%.1f p2p=%.1f rms=%.1f\n",
      snapshot.stats.baseline,
      snapshot.stats.normRef,
      snapshot.stats.peakToPeak,
      snapshot.stats.rms);

  if (snapshot.hasPrediction) {
    Serial.printf(
        "[embedded] top=%s conf=%.2f%% second=%s second_conf=%.2f%% infer=%.2fms\n",
        copyLabel(snapshot.topIndex),
        snapshot.topConfidence * 100.0f,
        copyLabel(snapshot.secondIndex),
        snapshot.probabilities[snapshot.secondIndex] * 100.0f,
        snapshot.inferenceMs);
  }
}

void dumpRawU16Csv(const uint16_t* values, size_t count) {
  for (size_t start = 0; start < count; start += kDebugDumpChunkValues) {
    Serial.printf("DBG_RAW,%u", static_cast<unsigned>(start));
    const size_t end = (start + kDebugDumpChunkValues < count) ? (start + kDebugDumpChunkValues) : count;
    for (size_t i = start; i < end; ++i) {
      Serial.printf(",%u", static_cast<unsigned>(values[i]));
    }
    Serial.println();
  }
}

void dumpProcF32Csv(const float* values, size_t count) {
  for (size_t start = 0; start < count; start += kDebugDumpChunkValues) {
    Serial.printf("DBG_PROC,%u", static_cast<unsigned>(start));
    const size_t end = (start + kDebugDumpChunkValues < count) ? (start + kDebugDumpChunkValues) : count;
    for (size_t i = start; i < end; ++i) {
      Serial.printf(",%.9g", static_cast<double>(values[i]));
    }
    Serial.println();
  }
}

void performDebugInputDump() {
  static uint16_t rawCopy[kNumSamples];
  static float procTensor[kFeatureValueCount];
  static float scratchA[kNumSamples];
  static float scratchB[kNumSamples];

  portENTER_CRITICAL(&gCaptureMux);
  const CapturePacket packet = gCaptureSlots[gLatestCaptureSlot];
  portEXIT_CRITICAL(&gCaptureMux);

  memcpy(rawCopy, packet.raw, sizeof(rawCopy));
  memset(procTensor, 0, sizeof(procTensor));
  memset(scratchA, 0, sizeof(scratchA));
  memset(scratchB, 0, sizeof(scratchB));

  uint8_t channels = 1;
  switch (activePreprocessKind()) {
    case PreprocessKind::kRawDiv4095V1:
      channels = 1;
      metalyzer_shared::preprocessRawDiv4095V1(rawCopy, procTensor, kNumSamples, kAdcMaxValue);
      break;
    case PreprocessKind::kRawV1:
      channels = 1;
      metalyzer_shared::preprocessRawV1(rawCopy, procTensor, kNumSamples);
      break;
    case PreprocessKind::kNormV1:
      channels = 1;
      metalyzer_shared::preprocessNormV1(rawCopy, procTensor, scratchA, kNumSamples, kBaselineSamples, kNormStart, kNormEnd);
      break;
    case PreprocessKind::kRmsV1:
      channels = 1;
      metalyzer_shared::preprocessRmsV1(rawCopy, procTensor, scratchA, kNumSamples, kBaselineSamples);
      break;
    case PreprocessKind::kTwoChannelV1:
      channels = 2;
      metalyzer_shared::preprocessTwoChannelV1(
          rawCopy, procTensor, scratchA, scratchB, kNumSamples, kBaselineSamples, kNormStart, kNormEnd, kAdcMaxValue);
      break;
    case PreprocessKind::kTwoChannelNormRmsV1:
    default:
      channels = 2;
      metalyzer_shared::preprocessTwoChannelNormRmsV1(
          rawCopy, procTensor, scratchA, scratchB, kNumSamples, kBaselineSamples, kNormStart, kNormEnd);
      break;
  }

  Serial.println("DBG_DUMP_BEGIN");
  Serial.printf(
      "DBG_META,run=%s,preprocess=%s,channels=%u,samples=%u,seq=%lu,fs=%.1f\n",
      activeRunName(),
      preprocessName(activePreprocessKind()),
      channels,
      static_cast<unsigned>(kNumSamples),
      static_cast<unsigned long>(packet.captureSeq),
      packet.sampleRateHz);
  Serial.println("DBG_LAYOUT,raw=uint16[800],proc=flattened_time_major");
  dumpRawU16Csv(rawCopy, kNumSamples);
  dumpProcF32Csv(procTensor, static_cast<size_t>(kNumSamples) * channels);
  Serial.println("DBG_DUMP_END");
}

void processSerialCommand(const char* command) {
  if (command == nullptr || command[0] == '\0') {
    return;
  }

  if (strcmp(command, "dump_input") == 0) {
    gDebugDumpRequested = true;
    Serial.println("[embedded] queued dump_input");
    return;
  }

  if (strcmp(command, "help") == 0) {
    Serial.println("[embedded] commands: dump_input, help");
    return;
  }

  Serial.printf("[embedded] unknown command: %s\n", command);
}

void pollSerialCommands() {
  while (Serial.available() > 0) {
    const int incoming = Serial.read();
    if (incoming < 0) {
      return;
    }

    const char ch = static_cast<char>(incoming);
    if (ch == '!') {
      gDebugDumpRequested = true;
      gSerialCommandLength = 0;
      gSerialCommandBuffer[0] = '\0';
      Serial.println("[embedded] queued dump_input");
      continue;
    }
    if (ch == '\r') {
      continue;
    }
    if (ch == '\n') {
      gSerialCommandBuffer[gSerialCommandLength] = '\0';
      processSerialCommand(gSerialCommandBuffer);
      gSerialCommandLength = 0;
      gSerialCommandBuffer[0] = '\0';
      continue;
    }

    if (gSerialCommandLength + 1 < kSerialCommandBufferSize) {
      gSerialCommandBuffer[gSerialCommandLength++] = ch;
      gSerialCommandBuffer[gSerialCommandLength] = '\0';
    } else {
      gSerialCommandLength = 0;
      gSerialCommandBuffer[0] = '\0';
      Serial.println("[embedded] command too long");
    }
  }
}

}  // namespace metalyzer

using namespace metalyzer;

void setup() {
  Serial.begin(kSerialBaud);
  delay(1000);

  pinMode(kPulsePin, OUTPUT);
  digitalWrite(kPulsePin, LOW);

  pinMode(kCsPin, OUTPUT);
  digitalWrite(kCsPin, HIGH);

  SPI.begin(kClkPin, kMisoPin, -1, kCsPin);

  gDisplay.begin();
  InferenceSnapshot bootSnapshot = {};
  copyText(bootSnapshot.status, sizeof(bootSnapshot.status), "Booting tasks");
  copyText(bootSnapshot.backend, sizeof(bootSnapshot.backend), "startup");
  publishSnapshot(bootSnapshot);
  renderDisplay(bootSnapshot);

  gCaptureReadySemaphore = xSemaphoreCreateBinary();
  gInferenceDoneSemaphore = xSemaphoreCreateBinary();
  if (gCaptureReadySemaphore == nullptr) {
    copyText(bootSnapshot.status, sizeof(bootSnapshot.status), "Capture semaphore fail");
    publishSnapshot(bootSnapshot);
    renderDisplay(bootSnapshot);
    Serial.println("[embedded] capture semaphore allocation failed");
    return;
  }
  if (gInferenceDoneSemaphore == nullptr) {
    copyText(bootSnapshot.status, sizeof(bootSnapshot.status), "Infer semaphore fail");
    publishSnapshot(bootSnapshot);
    renderDisplay(bootSnapshot);
    Serial.println("[embedded] inference semaphore allocation failed");
    return;
  }
  xSemaphoreGive(gInferenceDoneSemaphore);

  char modelStatus[48];
  const bool modelReady = gModelBackend->begin(modelStatus, sizeof(modelStatus));
  bootSnapshot.modelReady = modelReady;
  copyText(bootSnapshot.status, sizeof(bootSnapshot.status), modelStatus);
  copyText(bootSnapshot.backend, sizeof(bootSnapshot.backend), gModelBackend->name());
  publishSnapshot(bootSnapshot);
  renderDisplay(bootSnapshot);

  const BaseType_t captureTaskOk =
      xTaskCreatePinnedToCore(captureTask, "capture_core0", 6144, nullptr, 3, nullptr, 0);
  const BaseType_t inferenceTaskOk =
      xTaskCreatePinnedToCore(inferenceTask, "infer_core1", 16384, nullptr, 1, nullptr, 1);

  if (captureTaskOk != pdPASS || inferenceTaskOk != pdPASS) {
    if (captureTaskOk != pdPASS && inferenceTaskOk != pdPASS) {
      copyText(bootSnapshot.status, sizeof(bootSnapshot.status), "Task start failed");
    } else if (captureTaskOk != pdPASS) {
      copyText(bootSnapshot.status, sizeof(bootSnapshot.status), "Capture task failed");
    } else {
      copyText(bootSnapshot.status, sizeof(bootSnapshot.status), "Infer task failed");
    }
    publishSnapshot(bootSnapshot);
    renderDisplay(bootSnapshot);
    Serial.printf(
        "[embedded] task creation failed | capture=%ld infer=%ld free_heap=%lu\n",
        static_cast<long>(captureTaskOk),
        static_cast<long>(inferenceTaskOk),
        static_cast<unsigned long>(ESP.getFreeHeap()));
    return;
  }

  Serial.printf(
      "[embedded] started | run=%s | preprocess=%s | input_channels=%u | classes=%u | model_ready=%s | free_heap=%lu\n",
      activeRunName(),
      preprocessName(activePreprocessKind()),
      configuredInputChannels(),
      configuredClassCount(),
      modelReady ? "yes" : "no",
      static_cast<unsigned long>(ESP.getFreeHeap()));
}

void loop() {
  static uint32_t lastDisplayMs = 0;
  static uint32_t lastLogMs = 0;

  pollSerialCommands();
  const uint32_t now = millis();
  const InferenceSnapshot snapshot = loadSnapshot();

  if (gDebugDumpRequested) {
    gDebugDumpRequested = false;
    performDebugInputDump();
  }

  if ((now - lastDisplayMs) >= kDisplayRefreshMs) {
    renderDisplay(snapshot);
    lastDisplayMs = now;
  }

  if ((now - lastLogMs) >= kLogRefreshMs) {
    logSnapshot(snapshot);
    lastLogMs = now;
  }

  delay(20);
}

#endif
