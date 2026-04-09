# iphone-ai-runtime-harness

A reusable iOS scaffolding layer for on-device AI inference using locally-running GGUF/VLM models via llama.cpp. Extracted from the [TDDC (Train Domino Dot Counter)](https://github.com/CartaConsulting/TDDC) project.

---

## What this is

A production-ready protocol and lifecycle layer for iPhone apps that need to run vision-language models (VLMs) or large language models (LLMs) on-device, with no external API calls at runtime.

It does **not** include the llama.cpp engine itself — you bring that as a bridge package. What it provides is everything around the engine:

- **Inference runtime abstraction** — swap stub ↔ real engine at compile time
- **Failure taxonomy** — structured error categories that drive UX copy and telemetry
- **Model lifecycle management** — download, storage, selection, RAM/storage gating, pruning
- **Model catalog** — curated list of tested GGUF models with HuggingFace download URLs
- **Camera-to-inference pipeline** — CMSampleBuffer → CVPixelBuffer → RGB bytes → llama.cpp
- **Benchmark / telemetry scaffolding** — structured snapshot type ready for JSON export

---

## Source files

| File | Purpose |
|------|---------|
| `AIInferenceRuntime.swift` | Core protocols and runtime implementation. **Primary customisation point.** |
| `AIModelStore.swift` | Model lifecycle: download, delete, select, storage checks, UserDefaults persistence. |
| `AIModelCatalog.swift` | `AIModelDescriptor` struct + `AIModelRegistry` with tested GGUF model entries. |
| `LlamaEngineClient.swift` | Concrete `LocalGGUFEngineClient` that calls the llama.cpp bridge. |

---

## Architecture

```
Your App
  └── CameraSessionViewModel
        ├── AVCaptureSession  →  CMSampleBuffer
        └── AIInferenceRuntime.analyze(sampleBuffer:orientation:)
              └── LocalGGUFInferenceRuntime
                    ├── AIPromptBuilding       ← YOU IMPLEMENT
                    ├── AIResponseParsing      ← YOU IMPLEMENT
                    ├── AIImagePreparing       (default: SampleBufferImagePreparer)
                    └── AIEngineBridge
                          └── LocalGGUFEngineBridge
                                └── LocalGGUFEngineClientInvoker
                                      └── LlamaEngineClient   ← llama.cpp bridge
```

The design is deliberately seam-heavy. Every component is a protocol. You inject your domain logic and the engine client; everything else is wired by the composition root.

---

## Customising for your domain

### 1. Implement the prompt builder

```swift
struct MyTaskPromptBuilder: AIPromptBuilding {
    func makePrompt() -> String {
        "Look at the image and return only a single integer: the number of [your subject] visible."
    }
}
```

### 2. Implement the response parser

```swift
struct MyTaskResponseParser: AIResponseParsing {
    func parseResult(from modelOutput: String) -> Int? {
        // IntegerResponseParser handles the common case of plain integer output
        return IntegerResponseParser().parseResult(from: modelOutput)
    }
}
```

If your output is not an integer, change `AIInferenceResult.success(rawValue: Int, ...)` to your type.

### 3. Wire the runtime

```swift
// Development (no model needed, app builds and runs)
let runtime = LocalGGUFInferenceRuntime(
    mode: .unavailable,
    promptBuilder: MyTaskPromptBuilder(),
    responseParser: MyTaskResponseParser()
)

// Simulator testing (simulated output)
let runtime = LocalGGUFInferenceRuntime(
    mode: .simulatedOutput("42"),
    promptBuilder: MyTaskPromptBuilder(),
    responseParser: MyTaskResponseParser()
)

// Production (real engine linked)
let engineClient = LlamaEngineClient()
let runtime = LocalGGUFInferenceRuntime(
    promptBuilder: MyTaskPromptBuilder(),
    responseParser: MyTaskResponseParser(),
    engineBridge: LocalGGUFEngineBridge(client: engineClient, timeoutMS: 8000),
    requiresActiveModel: true,
    activeModelIDProvider: { modelStore.activeModelID },
    activeModelArtifactPathProvider: { modelStore.resolvedActiveModelArtifactPath() },
    activeMmProjArtifactPathProvider: { modelStore.resolvedMmProjArtifactPath(for: $0) },
    activeModelDescriptorProvider: { modelStore.activeModel }
)
```

---

## Setting up the llama.cpp bridge

`LlamaEngineClient.swift` calls three symbols from the bridge package:
- `HarnessLlamaBridgeImage(width:height:rgbBytes:)`
- `HarnessLlamaBridgeRequest(modelPath:mmprojPath:prompt:image:maxTokens:contextLength:)`
- `_HarnessLlamaBridge.run(request:) throws -> String`

The reference bridge (from the TDDC project) is a local Swift package that wraps the llama.cpp XCFramework plus a thin multimodal (`libmtmd`) shim. Steps to set it up:

1. Download or build the llama.cpp XCFramework for iOS (`llama.xcframework`).
2. Create a local Swift package (`HarnessLlamaBridge`) that wraps the XCFramework.
3. Expose the three types listed above.
4. In `LlamaEngineClient.swift`, delete the placeholder `typealias` block and uncomment `import HarnessLlamaBridge`.
5. Add the package as a local dependency in your Xcode project.

The TDDC reference bridge source is tagged `ai-harness-v1` in [CartaConsulting/TDDC](https://github.com/CartaConsulting/TDDC) at path `Train Dominos Dot Counter/TDDCLlamaBridge/`.

---

## Model catalog

`AIModelCatalog.swift` contains verified HuggingFace download URLs for five tested models:

| Model | Size (download) | RAM needed | Notes |
|-------|----------------|------------|-------|
| Qwen3-VL 2B Q4 | ~1.56 GB | ~4 GB | **Recommended**. Best quality/size ratio tested. |
| SmolVLM 500M Q8 | ~550 MB | ~2 GB | Smallest viable VLM. Quality degrades at high pip counts. |
| Gemma 3 4B QAT Q4 | ~3.2 GB | ~8 GB | OOM on iPhone 15 (6 GB). Requires iPhone 15 Pro or later. |
| LLaVA v1.6 7B Q4 | ~4.5 GB | ~10 GB | Tested on iPad Pro M2. Too large for most iPhones. |
| MiniCPM-V 2.6 Q4 | ~2.6 GB | ~6 GB | Strong vision. Borderline on 6 GB devices. |

Update the catalog as better-quantised models become available. Filenames on HuggingFace change between quantisation releases — verify before shipping.

---

## AIModelStore

`AIModelStore` manages the full model lifecycle:

```swift
let store = AIModelStore(
    models: AIModelRegistry.curatedModels,
    persistenceEnabled: true,
    downloadedModelsDefaultsKey: "downloadedModels",
    activeModelDefaultsKey: "activeModel",
    safetyBufferMB: AIModelRegistry.modelDownloadSafetyBufferMB
)

// Check before downloading
let (allowed, reason) = store.canDownload(model)

// Start async download with progress
store.startDownload(id: model.id)
// Observe store.downloadStatuses[model.id] via @Published

// Select active model
store.selectActiveModel(id: model.id)

// Get artifact path for inference
let path = store.resolvedActiveModelArtifactPath()
```

RAM gating formula: `required = modelSizeMB × 1.6 + 1500 MB OS baseline`, capped at 85% of physical RAM. Adjust constants for your performance targets.

---

## Failure taxonomy

```swift
enum AIInferenceFailureCategory {
    case runtimeUnavailable  // engine not linked / not ready
    case modelUnavailable    // no model on disk
    case timeout             // exceeded timeoutMS
    case parseFailure        // model output not parseable
    case unknown             // unexpected error
}
```

Use these to drive: error UI copy, retry logic, lockout counters, and telemetry dashboards.

---

## Integrating into a new Xcode project

1. **Create a new iOS App** in Xcode (SwiftUI, minimum iOS 17).
2. **Add the four Swift files** from `Sources/HarnessCore/` to your app target.
3. **Add camera usage description** to `Info.plist`:
   ```
   NSCameraUsageDescription → "Used to analyse the scene with AI."
   ```
4. **Add the llama.cpp bridge package** (see above).
5. **Set up AVCaptureSession** in a view model, calling `runtime.analyze(sampleBuffer:orientation:)` from the output queue.
6. **Implement `AIPromptBuilding` and `AIResponseParsing`** for your task.
7. Start with `LocalGGUFStubMode = .unavailable` — the app runs without a model file. Swap to `.simulatedOutput("42")` to test the parse/UI path. Wire `LlamaEngineClient` last.

---

## Known limitations

- **GGUF runtime is a stub** in this repo — `LlamaEngineClient` compiles but calls placeholder bridge types. Wire a real bridge before running inference.
- **Float64 / MPS**: llama.cpp requires float64 in some paths; force `device = CPU` if using Metal acceleration libraries alongside.
- **Context accumulation**: each inference call creates a fresh llama.cpp context. This avoids state leakage between captures but makes the first call of a session slower (~2–5 s model load on iPhone 15).
- **Multimodal mmproj**: LLaVA-style models (including Qwen3-VL and SmolVLM) require a separate mmproj.gguf file. `AIModelStore` downloads and stores it automatically when `mmProjFilename` is set.
- **iPhone 15 / 6 GB RAM**: Qwen3-VL 2B Q4 fits comfortably. Gemma 3 4B and LLaVA 7B do not. Always call `canDownload()` before presenting a download button.

---

## Origin project

This harness was extracted from **TDDC** (Train Domino Dot Counter), an iOS app experiment that used on-device VLMs to count domino pips via the iPhone camera. The pipeline was deemed non-feasible for the specific domain task in 2026 due to VLM visual acuity limitations on high-pip-count (8–12) domino faces at scene-realistic crop sizes.

The infrastructure built along the way — model lifecycle, GGUF bridge seams, failure taxonomy, telemetry scaffolding — is the reusable artefact captured here.

Tagged in TDDC at: [`ai-harness-v1`](https://github.com/CartaConsulting/TDDC/releases/tag/ai-harness-v1)

---

## Roadmap / revisit notes (2026)

When revisiting this for a new project, check:

- **llama.cpp multimodal support**: The `libmtmd` API stabilised around b6871. Newer releases may simplify the bridge further.
- **Qwen3-VL**: Architecture was added to llama.cpp in October 2025. The 2B variant at Q4_K_M is the smallest viable VLM for iPhone 15-class devices as of early 2026.
- **On-device quantisation**: Apple MLX and Core ML pipelines for GGUF conversion are maturing. By 2027–2028 there may be a cleaner path via `coremltools` that skips the llama.cpp bridge entirely.
- **Model quality**: The 8/9 pip confusion in TDDC was a visual acuity problem, not an architecture problem. A 7B model on an iPhone 16 Pro (8 GB RAM) would likely resolve it. Monitor HuggingFace for sub-2 GB models that match 7B quality.
