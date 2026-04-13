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

#pragma once

#include <algorithm>
#include <cctype>
#include <string>

namespace trt_edgellm
{
namespace multimodal
{

//! Enum for supported multimodal model types
enum class ModelType
{
    LLAVA,      //!< Llava/Qwen2.5-VL-0.5B prepared multimodal path
    QWEN2_VL,   //!< Qwen2-VL model
    QWEN2_5_VL, //!< Qwen2.5-VL model
    QWEN3_VL,   //!< Qwen3-VL model
    INTERNVL,   //!< InternVL model
    PHI4MM,     //!< Phi-4MM model
    UNKNOWN     //!< Unknown or unsupported model type
};

//! Convert string to ModelType enum
//! @param modelTypeStr String representation of model type
//! @return Corresponding ModelType enum value
inline ModelType stringToModelType(std::string const& modelTypeStr)
{
    std::string normalized = modelTypeStr;
    normalized.erase(std::remove_if(normalized.begin(), normalized.end(),
                         [](unsigned char c) { return std::isspace(c); }),
        normalized.end());
    std::transform(normalized.begin(), normalized.end(), normalized.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    if (normalized == "llava")
        return ModelType::LLAVA;
    if (normalized == "qwen2_vl")
        return ModelType::QWEN2_VL;
    if (normalized == "qwen2_5_vl")
        return ModelType::QWEN2_5_VL;
    if (normalized == "qwen3_vl")
        return ModelType::QWEN3_VL;
    if (normalized == "internvl" || normalized == "internvl_vision")
        return ModelType::INTERNVL;
    if (normalized == "phi4mm")
        return ModelType::PHI4MM;
    return ModelType::UNKNOWN;
}

} // namespace multimodal
} // namespace trt_edgellm
