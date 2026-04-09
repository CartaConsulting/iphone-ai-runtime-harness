//
//  AIModelCatalog.swift
//  iphone-ai-runtime-harness
//

import Foundation

struct AIModelDescriptor: Identifiable, Hashable {
    let id: String
    let displayName: String
    let repository: String
    /// Primary GGUF filename within the HuggingFace repository.
    let ggufFilename: String
    /// Optional multimodal projector (mmproj) filename for LLaVA-style models.
    /// When present, this file is downloaded alongside the main GGUF and stored
    /// as `mmproj.gguf` in the model artifact directory.
    let mmProjFilename: String?
    let approximateSizeMB: Int
    let badges: [String]
    let isRecommended: Bool

    /// Direct download URL for the primary GGUF artifact.
    var primaryDownloadURL: URL {
        // swiftlint:disable:next force_unwrapping
        URL(string: "https://huggingface.co/\(repository)/resolve/main/\(ggufFilename)")!
    }

    /// Direct download URL for the mmproj artifact, if applicable.
    var mmProjDownloadURL: URL? {
        guard let mmProjFilename else { return nil }
        return URL(string: "https://huggingface.co/\(repository)/resolve/main/\(mmProjFilename)")
    }
}

enum AIModelRegistry {
    static let modelDownloadSafetyBufferMB = 500

    // NOTE: Verify exact GGUF filenames at https://huggingface.co/{repository}/tree/main
    // before testing on device. Filenames may vary by quantization variant.
    static let curatedModels: [AIModelDescriptor] = [
        // Recommended: Q4_K_M main (1.11 GB) + Q8_0 mmproj (445 MB) = ~1.56 GB total download.
        // Qwen3-VL architecture supported by llama.cpp since Oct 2025; verified in b6871.
        AIModelDescriptor(
            id: "qwen3-vl-2b-q4",
            displayName: "Qwen3-VL 2B (Q4)",
            repository: "Qwen/Qwen3-VL-2B-Instruct-GGUF",
            ggufFilename: "Qwen3VL-2B-Instruct-Q4_K_M.gguf",
            mmProjFilename: "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf",
            approximateSizeMB: 1600,
            badges: ["Recommended", "Vision"],
            isRecommended: true
        ),
        // Compact: Q8_0 main (437 MB) + Q8_0 mmproj (109 MB) = ~550 MB total download.
        // SmolVLM architecture supported by llama.cpp since b5266 (April 2025); verified in b6871.
        AIModelDescriptor(
            id: "smolvlm-500m-q8",
            displayName: "SmolVLM 500M (Q8)",
            repository: "ggml-org/SmolVLM-500M-Instruct-GGUF",
            ggufFilename: "SmolVLM-500M-Instruct-Q8_0.gguf",
            mmProjFilename: "mmproj-SmolVLM-500M-Instruct-Q8_0.gguf",
            approximateSizeMB: 550,
            badges: ["Compact", "Vision"],
            isRecommended: false
        ),
        // Note: Gemma 3 4B QAT causes OOM on iPhone 15 (6 GB RAM) — requires 8 GB+ device.
        // Main GGUF: 2.36 GB  |  mmproj: 851 MB  |  Total download: ~3.2 GB
        AIModelDescriptor(
            id: "gemma-3-4b-qat-q4",
            displayName: "Gemma 3 4B QAT (Q4)",
            repository: "lmstudio-community/gemma-3-4B-it-qat-GGUF",
            ggufFilename: "gemma-3-4B-it-QAT-Q4_0.gguf",
            mmProjFilename: "mmproj-model-f16.gguf",
            approximateSizeMB: 3300,
            badges: ["Vision", "Requires 8GB RAM"],
            isRecommended: false
        ),
        AIModelDescriptor(
            id: "llava-v1.6-7b-q4",
            displayName: "LLaVA v1.6 7B (Q4)",
            repository: "lmstudio-community/llava-v1.6-mistral-7b-GGUF",
            ggufFilename: "llava-v1.6-mistral-7b.Q4_K_M.gguf",
            mmProjFilename: "mmproj-model-f16.gguf",
            approximateSizeMB: 4500,
            badges: ["Vision"],
            isRecommended: false
        ),
        AIModelDescriptor(
            id: "minicpm-v-2_6-q4",
            displayName: "MiniCPM-V 2.6 (Q4)",
            repository: "openbmb/MiniCPM-V-2_6-gguf",
            ggufFilename: "ggml-model-Q4_K_M.gguf",
            mmProjFilename: "mmproj-model-f16.gguf",
            approximateSizeMB: 2600,
            badges: ["Fast", "Vision"],
            isRecommended: false
        )
    ]
}
