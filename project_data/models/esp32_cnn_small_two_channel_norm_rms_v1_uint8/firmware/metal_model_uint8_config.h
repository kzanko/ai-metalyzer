#pragma once
#include <stddef.h>

namespace metalyzer_generated {

constexpr const char* kRunName = "esp32_cnn_small_two_channel_norm_rms_v1_uint8";
constexpr const char* kPreprocessName = "two_channel_norm_rms_v1";
constexpr size_t kModelInputLength = 800;
constexpr size_t kModelInputChannels = 2;
constexpr size_t kLabelCount = 5;
constexpr size_t kModelSizeBytes = 26936;

constexpr size_t kBaselineSamples = 30;
constexpr size_t kNormStart = 20;
constexpr size_t kNormEnd = 200;

constexpr float kInputScale = 0.0521356314f;
constexpr int kInputZeroPoint = 88;
constexpr float kOutputScale = 0.00390625f;
constexpr int kOutputZeroPoint = 0;

constexpr const char* kLabelTable[kLabelCount] = {"Air", "Al", "Cu", "Fe", "cumix"};

}  // namespace metalyzer_generated
