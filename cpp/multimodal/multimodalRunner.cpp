/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "multimodalRunner.h"
#include "common/checkMacros.h"
#include "common/mmapReader.h"
#include "multimodal/internViTRunner.h"
#include "multimodal/phi4mmViTRunner.h"
#include "multimodal/qwenViTRunner.h"
#include "profiling/metrics.h"
#include "profiling/timer.h"
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trt_edgellm
{
namespace rt
{

namespace
{

std::string normalizeModelTypeString(std::string value)
{
    value.erase(std::remove_if(value.begin(), value.end(),
                    [](unsigned char c) { return std::isspace(c); }),
        value.end());
    std::transform(value.begin(), value.end(), value.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

bool architectureIndicatesLlava(nlohmann::json const& jsonConfig)
{
    if (!jsonConfig.contains("architectures") || !jsonConfig["architectures"].is_array())
    {
        return false;
    }

    for (auto const& architecture : jsonConfig["architectures"])
    {
        if (!architecture.is_string())
        {
            continue;
        }
        if (normalizeModelTypeString(architecture.get<std::string>()).find("llava") != std::string::npos)
        {
            return true;
        }
    }
    return false;
}

multimodal::ModelType inferModelType(nlohmann::json const& jsonConfig)
{
    std::string const modelTypeStr = jsonConfig.value("model_type", std::string{});
    multimodal::ModelType modelType = multimodal::stringToModelType(modelTypeStr);
    if (modelType != multimodal::ModelType::UNKNOWN)
    {
        return modelType;
    }
    if (architectureIndicatesLlava(jsonConfig))
    {
        return multimodal::ModelType::LLAVA;
    }
    return multimodal::ModelType::UNKNOWN;
}

class LlavaPreparedRunner final : public MultimodalRunner
{
public:
    explicit LlavaPreparedRunner(std::string const& engineDir)
    {
        mModelType = multimodal::ModelType::LLAVA;
        if (!validateAndFillConfig(engineDir))
        {
            throw std::runtime_error("Failed to initialize LlavaPreparedRunner from " + engineDir);
        }
    }

    bool preprocess(rt::LLMGenerationRequest const& request, std::vector<std::vector<int32_t>>& batchedInputIds,
        tokenizer::Tokenizer const* tokenizer, rt::Tensor& ropeRotaryCosSinDevice, cudaStream_t stream) override
    {
        (void) request;
        (void) batchedInputIds;
        (void) tokenizer;
        (void) ropeRotaryCosSinDevice;
        (void) stream;
        LOG_ERROR("LlavaPreparedRunner only supports prepareExternalEmbeddings() for prepared multimodal inputs.");
        return false;
    }

    bool prepareExternalEmbeddings(std::vector<std::vector<int32_t>> const& batchedInputIds,
        rt::Tensor const& externalEmbeddings, std::vector<std::vector<int64_t>> const& imageGridTHWs,
        rt::Tensor& ropeRotaryCosSinDevice, cudaStream_t stream) override
    {
        (void) imageGridTHWs;
        (void) ropeRotaryCosSinDevice;

        try
        {
            if (externalEmbeddings.getDeviceType() != rt::DeviceType::kGPU)
            {
                throw std::runtime_error("externalEmbeddings must live on GPU memory.");
            }
            if (externalEmbeddings.getDataType() != nvinfer1::DataType::kHALF)
            {
                throw std::runtime_error("externalEmbeddings must use float16/half dtype.");
            }
            if (externalEmbeddings.getShape().getNumDims() != 2)
            {
                throw std::runtime_error("externalEmbeddings must be 2D [num_image_tokens, hidden_size].");
            }

            int64_t const providedImageTokens = externalEmbeddings.getShape()[0];
            int64_t const hiddenSize = externalEmbeddings.getShape()[1];
            if (providedImageTokens <= 0)
            {
                throw std::runtime_error("externalEmbeddings must contain at least one image token.");
            }
            if (mHiddenSize > 0 && hiddenSize != mHiddenSize)
            {
                throw std::runtime_error("externalEmbeddings hidden size does not match the Llava text hidden size.");
            }

            int64_t expectedImageTokens = 0;
            int64_t imageCount = 0;
            for (auto const& ids : batchedInputIds)
            {
                bool inImageSpan = false;
                for (int32_t const tokenId : ids)
                {
                    bool const isImageToken = tokenId >= mTextVocabSize;
                    if (isImageToken)
                    {
                        ++expectedImageTokens;
                        if (!inImageSpan)
                        {
                            ++imageCount;
                            inImageSpan = true;
                        }
                    }
                    else
                    {
                        inImageSpan = false;
                    }
                }
            }

            if (expectedImageTokens != providedImageTokens)
            {
                throw std::runtime_error("externalEmbeddings token count does not match Llava image token slots.");
            }

            mOutputEmbedding = rt::Tensor({providedImageTokens, hiddenSize}, rt::DeviceType::kGPU,
                nvinfer1::DataType::kHALF, "LlavaPreparedRunner::mOutputEmbedding");
            size_t const bytes = static_cast<size_t>(providedImageTokens * hiddenSize)
                * rt::utils::getTypeSize(externalEmbeddings.getDataType());
            CUDA_CHECK(cudaMemcpyAsync(mOutputEmbedding.rawPointer(), externalEmbeddings.rawPointer(), bytes,
                cudaMemcpyDeviceToDevice, stream));

            mMultimodalMetrics.recordRun(imageCount, providedImageTokens);
        }
        catch (std::exception const& e)
        {
            LOG_ERROR("LlavaPreparedRunner::prepareExternalEmbeddings() failed: %s", e.what());
            return false;
        }

        return true;
    }

    bool infer(cudaStream_t stream) override
    {
        (void) stream;
        return true;
    }

    bool validateAndFillConfig(std::string const& engineDir) override
    {
        std::ifstream configFileStream(engineDir + "/config.json");
        if (!configFileStream.is_open())
        {
            LOG_ERROR("Failed to open Llava config file from %s", engineDir.c_str());
            return false;
        }

        nlohmann::json jsonConfig;
        try
        {
            jsonConfig = nlohmann::json::parse(configFileStream);
        }
        catch (nlohmann::json::parse_error const& e)
        {
            LOG_ERROR("Failed to parse Llava config file: %s", e.what());
            return false;
        }

        if (inferModelType(jsonConfig) != multimodal::ModelType::LLAVA)
        {
            LOG_ERROR("Config at %s is not a Llava model.", engineDir.c_str());
            return false;
        }

        auto const& textConfig = jsonConfig.contains("text_config") ? jsonConfig["text_config"] : jsonConfig;
        mTextVocabSize = textConfig.value("vocab_size", 0);
        mHiddenSize = textConfig.value("hidden_size", 0);
        if (mTextVocabSize <= 0)
        {
            LOG_ERROR("Failed to resolve Llava text vocab size from %s", engineDir.c_str());
            return false;
        }

        return true;
    }

    bool allocateBuffer(cudaStream_t stream) override
    {
        (void) stream;
        return true;
    }

private:
    int32_t mTextVocabSize{0};
    int64_t mHiddenSize{0};
};

} // namespace

MultimodalRunner::MultimodalRunner(std::string const& engineDir, cudaStream_t stream)
{
    mRuntime = std::unique_ptr<nvinfer1::IRuntime>(nvinfer1::createInferRuntime(gLogger));

    // Construct engine path from directory
    std::string enginePath = engineDir + "/visual.engine";

    // Load engine
    auto mmapReader = std::make_unique<file_io::MmapReader>(enginePath);
    mVisualEngine = std::unique_ptr<nvinfer1::ICudaEngine>(
        mRuntime->deserializeCudaEngine(mmapReader->getData(), mmapReader->getSize()));

    // Create context and set optimization profile
    mContext = std::unique_ptr<nvinfer1::IExecutionContext>(mVisualEngine->createExecutionContext());
    if (!mContext->setOptimizationProfileAsync(0, stream))
    {
        LOG_ERROR("Failed to set optimization profile to the engine");
        throw std::runtime_error("Failed to set optimization profile to the engine");
    }
}

std::unique_ptr<MultimodalRunner> MultimodalRunner::create(std::string const& multimodalEngineDir,
    int32_t llmMaxBatchSize, int64_t llmMaxPositionEmbeddings, cudaStream_t stream)
{
    std::unique_ptr<MultimodalRunner> multimodalRunner;

    // Read config.json to determine model type
    std::string configPath = multimodalEngineDir + "/config.json";
    std::ifstream configFileStream(configPath);
    if (!configFileStream.is_open())
    {
        throw std::runtime_error("Failed to open config file: " + configPath);
    }

    nlohmann::json jsonConfig;
    try
    {
        jsonConfig = nlohmann::json::parse(configFileStream);
        configFileStream.close();
    }
    catch (nlohmann::json::parse_error const& e)
    {
        throw std::runtime_error("Failed to parse config file: " + std::string(e.what()));
    }

    std::string const modelTypeStr = jsonConfig.value("model_type", std::string{});
    std::string const normalizedModelTypeStr = normalizeModelTypeString(modelTypeStr);
    multimodal::ModelType const modelType = inferModelType(jsonConfig);

    if (modelType == multimodal::ModelType::LLAVA)
    {
        multimodalRunner = std::make_unique<LlavaPreparedRunner>(multimodalEngineDir);
    }
    else if (modelType == multimodal::ModelType::QWEN2_VL || modelType == multimodal::ModelType::QWEN2_5_VL
        || modelType == multimodal::ModelType::QWEN3_VL)
    {
        multimodalRunner
            = std::make_unique<QwenViTRunner>(multimodalEngineDir, llmMaxBatchSize, llmMaxPositionEmbeddings, stream);
    }
    else if (modelType == multimodal::ModelType::INTERNVL)
    {
        multimodalRunner = std::make_unique<InternViTRunner>(multimodalEngineDir, stream);
    }
    else if (modelType == multimodal::ModelType::PHI4MM)
    {
        multimodalRunner = std::make_unique<Phi4MMViTRunner>(multimodalEngineDir, stream);
    }
    else
    {
        throw std::runtime_error(
            "Unsupported model type: " + modelTypeStr + " (normalized: " + normalizedModelTypeStr + ")");
    }

    return multimodalRunner;
}

rt::Tensor& MultimodalRunner::getOutputEmbedding()
{
    return mOutputEmbedding;
}

rt::OptionalInputTensors MultimodalRunner::getDeepstackFeatures()
{
    return {};
}

bool MultimodalRunner::preprocessSystemPrompt(std::string const& systemPrompt, tokenizer::Tokenizer const* tokenizer,
    rt::Tensor& ropeRotaryCosSinDevice, cudaStream_t stream)
{
    // Default implementation is to do nothing for system prompt preprocessing and ND-RoPE parameter generation.
    return true;
}

bool MultimodalRunner::prepareExternalEmbeddings(std::vector<std::vector<int32_t>> const& batchedInputIds,
    rt::Tensor const& externalEmbeddings, std::vector<std::vector<int64_t>> const& imageGridTHWs,
    rt::Tensor& ropeRotaryCosSinDevice, cudaStream_t stream)
{
    (void) batchedInputIds;
    (void) externalEmbeddings;
    (void) imageGridTHWs;
    (void) ropeRotaryCosSinDevice;
    (void) stream;
    LOG_ERROR("Prepared external multimodal embeddings are not supported for this model type.");
    return false;
}

} // namespace rt
} // namespace trt_edgellm
