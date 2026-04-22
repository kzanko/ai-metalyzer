#pragma once
#include <stddef.h>

namespace metalyzer_generated {

constexpr const char* kRunName = "esp32_cnn_small_raw_div4095_v1_float32";
constexpr const char* kPreprocessName = "raw_div4095_v1";
constexpr const char* kInputTensorType = "float32";
constexpr const char* kOutputTensorType = "float32";
constexpr size_t kModelInputLength = 800;
constexpr size_t kModelInputChannels = 1;
constexpr size_t kLabelCount = 5;
constexpr size_t kModelSizeBytes = 60868;

constexpr size_t kBaselineSamples = 30;
constexpr size_t kNormStart = 20;
constexpr size_t kNormEnd = 200;

constexpr float kInputScale = 0.0f;
constexpr int kInputZeroPoint = 0;
constexpr float kOutputScale = 0.0f;
constexpr int kOutputZeroPoint = 0;

constexpr const char* kLabelTable[kLabelCount] = {"Air", "Al", "Cu", "Fe", "cumix"};

}  // namespace metalyzer_generated
