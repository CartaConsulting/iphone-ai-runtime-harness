// AIInferenceRuntime.swift
// iphone-ai-runtime-harness
//
// Core runtime abstraction for on-device VLM/LLM inference.
//
// ARCHITECTURE OVERVIEW
// ─────────────────────
// This file defines the protocol layer that separates your app's domain logic
// from the underlying inference engine (llama.cpp / GGUF). The key seams are:
//
//   AIPromptBuilding     — you supply the task-specific prompt
//   AIResponseParsing    — you parse the model's raw text output into your result type
//   AIEngineBridge       — the inference engine (llama.cpp bridge) plugs in here
//   AIInferenceRuntime   — the top-level protocol your app calls
//
// CUSTOMISING FOR YOUR DOMAIN
// ───────────────────────────
// 1. Implement AIPromptBuilding to describe your task to the model.
// 2. Implement AIResponseParsing to extract a typed result from raw model output.
// 3. Wire LocalGGUFInferenceRuntime with a real LocalGGUFEngineClient when your
//    llama.cpp bridge is ready (see LlamaEngineClient.swift).
// 4. Keep LocalGGUFStubMode = .unavailable during development so the app compiles
//    and runs without a real model file on device.

@preconcurrency import AVFoundation
import CoreMedia
import Foundation
import ImageIO

// ---------------------------------------------------------------------------
// MARK: - Failure taxonomy
// ---------------------------------------------------------------------------

/// Structured failure categories that drive UX copy and telemetry bucketing.
/// Extend this enum if your domain has additional failure modes.
enum AIInferenceFailureCategory: String {
    /// The inference engine library is not linked or not ready.
    case runtimeUnavailable
    /// No model file is present on disk or no model has been selected.
    case modelUnavailable
    /// Inference did not complete within the configured timeout.
    case timeout
    /// The model produced output that could not be parsed into a usable result.
    case parseFailure
    /// Catch-all for unexpected errors.
    case unknown
}

// ---------------------------------------------------------------------------
// MARK: - Result type
// ---------------------------------------------------------------------------

/// The result of a single inference call.
/// Extend the success payload to match your domain's output type.
enum AIInferenceResult {
    /// rawValue: the parsed domain value; message: optional human-readable explanation.
    case success(rawValue: Int, message: String?)
    case failure(category: AIInferenceFailureCategory, message: String)
}

// ---------------------------------------------------------------------------
// MARK: - Top-level runtime protocol
// ---------------------------------------------------------------------------

/// The single protocol your app calls to run an AI inference request.
/// Swap implementations (stub ↔ real) via dependency injection at the
/// CameraBootstrapViewModel / app composition root level.
protocol AIInferenceRuntime {
    /// Analyse a camera frame and return an inference result.
    /// This call is synchronous and blocking — invoke it off the main thread.
    func analyze(
        sampleBuffer: CMSampleBuffer,
        orientation: CGImagePropertyOrientation
    ) -> AIInferenceResult
}

// ---------------------------------------------------------------------------
// MARK: - Image payload
// ---------------------------------------------------------------------------

/// A prepared image payload ready to pass into the inference engine.
struct AIImagePayload {
    let pixelBuffer: CVPixelBuffer
    let orientation: CGImagePropertyOrientation
    let width: Int
    let height: Int
}

// ---------------------------------------------------------------------------
// MARK: - Probe modes (image resolution variants for debugging)
// ---------------------------------------------------------------------------

/// Controls what image, and at what resolution, is attached to the inference
/// request. Useful for benchmarking quality vs. latency trade-offs on device.
enum AIRuntimeProbeMode: String, CaseIterable {
    /// Full resolution up to 672 px on the longest side (default).
    case standard
    /// Text-only prompt, no image — baseline latency measurement.
    case noImageAttachment
    /// Down-scaled to 448 px on the longest side.
    case image448
    /// Down-scaled to 336 px on the longest side.
    case image336

    var debugLabel: String {
        switch self {
        case .standard:          return "Standard"
        case .noImageAttachment: return "No image"
        case .image448:          return "Image 448"
        case .image336:          return "Image 336"
        }
    }

    var shouldAttachImage: Bool {
        switch self {
        case .noImageAttachment: return false
        default:                 return true
        }
    }

    var maxImageDimension: Int {
        switch self {
        case .standard, .noImageAttachment: return 672
        case .image448:                     return 448
        case .image336:                     return 336
        }
    }
}

// ---------------------------------------------------------------------------
// MARK: - Component protocols
// ---------------------------------------------------------------------------

/// Prepares a raw CMSampleBuffer into an AIImagePayload.
/// The default implementation (SampleBufferImagePreparer) should suit most uses.
protocol AIImagePreparing {
    func prepareImage(
        from sampleBuffer: CMSampleBuffer,
        orientation: CGImagePropertyOrientation
    ) -> AIImagePayload?
}

/// Builds the prompt string sent to the model.
/// **Implement this protocol for your domain** — it is the primary
/// customisation point. See ExamplePromptBuilder below.
protocol AIPromptBuilding {
    func makePrompt() -> String
}

/// Parses raw model text output into a domain value.
/// **Implement this protocol for your domain** alongside AIPromptBuilding.
protocol AIResponseParsing {
    func parseResult(from modelOutput: String) -> Int?
}

/// Executes an inference request and returns a raw text result.
/// Not typically implemented directly — use AIEngineBridge instead.
protocol AIModelExecuting {
    func execute(
        image: AIImagePayload,
        prompt: String
    ) -> AIExecutionResult
}

/// The bridge between the runtime and the underlying llama.cpp engine.
/// In production, wired to LlamaEngineClient. In development, wired to
/// LocalGGUFUnavailableBridge so the app builds without a real engine.
protocol AIEngineBridge {
    func runInference(
        modelID: String,
        modelArtifactPath: String,
        modelDescriptor: AIModelDescriptor?,
        mmProjArtifactPath: String?,
        image: AIImagePayload,
        prompt: String,
        probeMode: AIRuntimeProbeMode
    ) -> AIExecutionResult
}

// ---------------------------------------------------------------------------
// MARK: - Execution result (engine → runtime)
// ---------------------------------------------------------------------------

enum AIExecutionResult {
    case success(String)
    case failure(category: AIInferenceFailureCategory?, message: String)
}

// ---------------------------------------------------------------------------
// MARK: - Default image preparer
// ---------------------------------------------------------------------------

struct SampleBufferImagePreparer: AIImagePreparing {
    func prepareImage(
        from sampleBuffer: CMSampleBuffer,
        orientation: CGImagePropertyOrientation
    ) -> AIImagePayload? {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return nil }
        return AIImagePayload(
            pixelBuffer: pixelBuffer,
            orientation: orientation,
            width: CVPixelBufferGetWidth(pixelBuffer),
            height: CVPixelBufferGetHeight(pixelBuffer)
        )
    }
}

// ---------------------------------------------------------------------------
// MARK: - Example prompt and parser (replace with your domain implementations)
// ---------------------------------------------------------------------------

/// EXAMPLE — replace with your task-specific prompt.
/// The model receives this text (plus an optional image) and its output is
/// passed to your AIResponseParsing implementation.
struct ExamplePromptBuilder: AIPromptBuilding {
    // swiftlint:disable:next line_length
    func makePrompt() -> String {
        "Analyse the image and return a single integer representing the count of the primary subject. Return only the integer, no other text."
    }
}

/// Parses a plain integer from model output.
/// Handles common noise: surrounding quotes, trailing punctuation, extra whitespace.
/// Reusable for any task where the model output is expected to be a single integer.
struct IntegerResponseParser: AIResponseParsing {
    private let validRange = 0...500
    private let trailingPunctuation = CharacterSet(charactersIn: ".,;:!?")

    func parseResult(from modelOutput: String) -> Int? {
        let trimmed = modelOutput.trimmingCharacters(in: .whitespacesAndNewlines)
        let normalized = normalizedNumericCandidate(from: trimmed)
        guard !normalized.isEmpty,
              normalized.range(of: #"^\d+$"#, options: .regularExpression) != nil,
              let parsed = Int(normalized),
              validRange.contains(parsed) else {
            return nil
        }
        return parsed
    }

    private func normalizedNumericCandidate(from output: String) -> String {
        guard !output.isEmpty else { return output }
        var candidate = output
        if candidate.count >= 2,
           let first = candidate.first,
           let last = candidate.last,
           (first == "\"" && last == "\"") || (first == "'" && last == "'") {
            candidate.removeFirst()
            candidate.removeLast()
            candidate = candidate.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if let lastScalar = candidate.unicodeScalars.last,
           trailingPunctuation.contains(lastScalar) {
            candidate.removeLast()
            candidate = candidate.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return candidate
    }
}

// ---------------------------------------------------------------------------
// MARK: - Stub engine (development / testing)
// ---------------------------------------------------------------------------

/// Controls LocalGGUFInferenceRuntime behaviour when no real engine is linked.
enum LocalGGUFStubMode {
    /// Returns runtimeUnavailable — the default for pre-engine builds.
    case unavailable
    /// Returns a simulated successful output string (for UI/parse testing).
    case simulatedOutput(String)
    /// Returns a simulated failure (for error-path testing).
    case simulatedFailure(category: AIInferenceFailureCategory, message: String)
}

// ---------------------------------------------------------------------------
// MARK: - Local GGUF runtime (main implementation)
// ---------------------------------------------------------------------------

/// The primary AIInferenceRuntime implementation.
///
/// Dependency-inject your AIPromptBuilding and AIResponseParsing implementations.
/// Wire `engineBridge` to a LlamaEngineClient when the llama.cpp bridge is ready.
/// Until then, leave `mode: .unavailable` so the app builds and runs cleanly.
struct LocalGGUFInferenceRuntime: AIInferenceRuntime {
    private static let parseFailureMessage = "Unable to parse a result from model output."
    private static let unknownFailureMessage = "AI execution failed without a categorised error."
    private static let timeoutFailureMessage = "AI execution timed out."

    private let mode: LocalGGUFStubMode
    private let promptBuilder: any AIPromptBuilding
    private let responseParser: any AIResponseParsing
    private let imagePreparer: any AIImagePreparing
    private let modelExecutor: any AIModelExecuting
    private let engineBridge: (any AIEngineBridge)?
    private let activeModelIDProvider: () -> String?
    private let activeModelArtifactPathProvider: () -> String?
    private let activeMmProjArtifactPathProvider: (String) -> String?
    private let activeModelDescriptorProvider: () -> AIModelDescriptor?
    private let probeModeProvider: () -> AIRuntimeProbeMode
    private let requiresActiveModel: Bool

    init(
        mode: LocalGGUFStubMode = .unavailable,
        promptBuilder: any AIPromptBuilding = ExamplePromptBuilder(),
        responseParser: any AIResponseParsing = IntegerResponseParser(),
        imagePreparer: any AIImagePreparing = SampleBufferImagePreparer(),
        modelExecutor: (any AIModelExecuting)? = nil,
        engineBridge: (any AIEngineBridge)? = nil,
        requiresActiveModel: Bool = true,
        activeModelIDProvider: @escaping () -> String? = { nil },
        activeModelArtifactPathProvider: @escaping () -> String? = { nil },
        activeMmProjArtifactPathProvider: @escaping (String) -> String? = { _ in nil },
        activeModelDescriptorProvider: @escaping () -> AIModelDescriptor? = { nil },
        probeModeProvider: @escaping () -> AIRuntimeProbeMode = { .standard }
    ) {
        self.mode = mode
        self.promptBuilder = promptBuilder
        self.responseParser = responseParser
        self.imagePreparer = imagePreparer
        self.modelExecutor = modelExecutor ?? LocalGGUFStubExecutor(mode: mode)
        self.engineBridge = engineBridge
        self.requiresActiveModel = requiresActiveModel
        self.activeModelIDProvider = activeModelIDProvider
        self.activeModelArtifactPathProvider = activeModelArtifactPathProvider
        self.activeMmProjArtifactPathProvider = activeMmProjArtifactPathProvider
        self.activeModelDescriptorProvider = activeModelDescriptorProvider
        self.probeModeProvider = probeModeProvider
    }

    func analyze(
        sampleBuffer: CMSampleBuffer,
        orientation: CGImagePropertyOrientation
    ) -> AIInferenceResult {
        let prompt = promptBuilder.makePrompt()
        let activeModelID = activeModelIDProvider()
        if requiresActiveModel && activeModelID == nil {
            return .failure(
                category: .modelUnavailable,
                message: "No active local model is available for inference."
            )
        }
        guard let imagePayload = imagePreparer.prepareImage(from: sampleBuffer, orientation: orientation) else {
            return .failure(
                category: .unknown,
                message: "Unable to prepare image payload from camera frame."
            )
        }
        let execution: AIExecutionResult
        if let engineBridge, let activeModelID {
            guard let modelArtifactPath = activeModelArtifactPathProvider() else {
                return .failure(
                    category: .modelUnavailable,
                    message: "Active model artifact is unavailable on disk."
                )
            }
            execution = engineBridge.runInference(
                modelID: activeModelID,
                modelArtifactPath: modelArtifactPath,
                modelDescriptor: activeModelDescriptorProvider(),
                mmProjArtifactPath: activeMmProjArtifactPathProvider(activeModelID),
                image: imagePayload,
                prompt: prompt,
                probeMode: probeModeProvider()
            )
        } else {
            execution = modelExecutor.execute(image: imagePayload, prompt: prompt)
        }
        switch execution {
        case let .failure(category, message):
            return mapExecutorFailure(category: category, message: message)
        case let .success(output):
            guard let value = responseParser.parseResult(from: output) else {
                return .failure(
                    category: .parseFailure,
                    message: "\(Self.parseFailureMessage) Output: \(Self.outputPreview(from: output))"
                )
            }
            return .success(rawValue: value, message: "Inference complete")
        }
    }

    private static func outputPreview(from output: String) -> String {
        let normalized = output
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: "\n", with: " ")
            .split(whereSeparator: \.isWhitespace)
            .joined(separator: " ")
        guard !normalized.isEmpty else { return "\"\"" }
        let limit = 120
        if normalized.count <= limit { return "\"\(normalized)\"" }
        let end = normalized.index(normalized.startIndex, offsetBy: limit)
        return "\"\(normalized[..<end])...\""
    }

    private func mapExecutorFailure(
        category: AIInferenceFailureCategory?,
        message: String
    ) -> AIInferenceResult {
        let normalizedCategory: AIInferenceFailureCategory = {
            if let category {
                if category != .timeout,
                   message.localizedCaseInsensitiveContains("timed out") ||
                   message.localizedCaseInsensitiveContains("timeout") {
                    return .timeout
                }
                return category
            }
            if message.localizedCaseInsensitiveContains("timed out") ||
               message.localizedCaseInsensitiveContains("timeout") {
                return .timeout
            }
            return .unknown
        }()
        let trimmedMessage = message.trimmingCharacters(in: .whitespacesAndNewlines)
        let normalizedMessage: String
        if !trimmedMessage.isEmpty {
            normalizedMessage = trimmedMessage
        } else if normalizedCategory == .timeout {
            normalizedMessage = Self.timeoutFailureMessage
        } else {
            normalizedMessage = Self.unknownFailureMessage
        }
        return .failure(category: normalizedCategory, message: normalizedMessage)
    }
}

// ---------------------------------------------------------------------------
// MARK: - Stub executor (used when no engine bridge is wired)
// ---------------------------------------------------------------------------

struct LocalGGUFStubExecutor: AIModelExecuting {
    let mode: LocalGGUFStubMode

    func execute(image: AIImagePayload, prompt: String) -> AIExecutionResult {
        _ = image; _ = prompt
        switch mode {
        case .unavailable:
            return .failure(
                category: .runtimeUnavailable,
                message: "AI runtime is not integrated yet for local GGUF models."
            )
        case let .simulatedFailure(category, message):
            return .failure(category: category, message: message)
        case let .simulatedOutput(output):
            return .success(output)
        }
    }
}

// ---------------------------------------------------------------------------
// MARK: - Unavailable bridge (placeholder until engine is linked)
// ---------------------------------------------------------------------------

struct LocalGGUFUnavailableBridge: AIEngineBridge {
    func runInference(
        modelID: String, modelArtifactPath: String, modelDescriptor: AIModelDescriptor?,
        mmProjArtifactPath: String?, image: AIImagePayload,
        prompt: String, probeMode: AIRuntimeProbeMode
    ) -> AIExecutionResult {
        .failure(category: .runtimeUnavailable, message: "GGUF engine bridge is not integrated yet.")
    }
}

// ---------------------------------------------------------------------------
// MARK: - Engine invoker layer
// ---------------------------------------------------------------------------

protocol LocalGGUFEngineInvoking {
    func infer(
        modelID: String, modelArtifactPath: String, modelDescriptor: AIModelDescriptor?,
        mmProjArtifactPath: String?, prompt: String, image: AIImagePayload,
        probeMode: AIRuntimeProbeMode
    ) -> AIExecutionResult
}

struct LocalGGUFEngineInvocationRequest {
    let modelID: String
    let modelArtifactPath: String
    let modelDescriptor: AIModelDescriptor?
    let mmProjArtifactPath: String?
    let prompt: String
    let image: AIImagePayload
    let timeoutMS: Int
    let probeMode: AIRuntimeProbeMode
}

/// The concrete client protocol that the llama.cpp bridge implements.
/// Wire your LlamaEngineClient here.
protocol LocalGGUFEngineClient {
    func run(_ request: LocalGGUFEngineInvocationRequest) -> AIExecutionResult
}

struct LocalGGUFEngineUnavailableClient: LocalGGUFEngineClient {
    func run(_ request: LocalGGUFEngineInvocationRequest) -> AIExecutionResult {
        _ = request
        return .failure(category: .runtimeUnavailable, message: "GGUF engine runtime is not linked.")
    }
}

struct LocalGGUFEngineClientInvoker: LocalGGUFEngineInvoking {
    private let client: any LocalGGUFEngineClient
    private let timeoutMS: Int

    init(client: any LocalGGUFEngineClient = LocalGGUFEngineUnavailableClient(), timeoutMS: Int = 8000) {
        self.client = client
        self.timeoutMS = max(1, timeoutMS)
    }

    func infer(
        modelID: String, modelArtifactPath: String, modelDescriptor: AIModelDescriptor?,
        mmProjArtifactPath: String?, prompt: String, image: AIImagePayload,
        probeMode: AIRuntimeProbeMode
    ) -> AIExecutionResult {
        let path = modelArtifactPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !path.isEmpty else {
            return .failure(category: .modelUnavailable, message: "Active model artifact path is empty.")
        }
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: path, isDirectory: &isDir),
              !isDir.boolValue else {
            return .failure(category: .modelUnavailable, message: "Active model artifact is unavailable on disk.")
        }
        guard path.lowercased().hasSuffix(".gguf") else {
            return .failure(category: .modelUnavailable, message: "Artifact has unexpected extension (expected .gguf).")
        }
        if let size = (try? FileManager.default.attributesOfItem(atPath: path)[.size] as? NSNumber)?.int64Value,
           size <= 0 {
            return .failure(category: .modelUnavailable, message: "Model artifact is empty on disk.")
        }
        let req = LocalGGUFEngineInvocationRequest(
            modelID: modelID, modelArtifactPath: path, modelDescriptor: modelDescriptor,
            mmProjArtifactPath: mmProjArtifactPath, prompt: prompt, image: image,
            timeoutMS: timeoutMS, probeMode: probeMode
        )
        return client.run(req)
    }
}

struct LocalGGUFEngineUnavailableInvoker: LocalGGUFEngineInvoking {
    private let clientInvoker = LocalGGUFEngineClientInvoker(client: LocalGGUFEngineUnavailableClient())
    func infer(
        modelID: String, modelArtifactPath: String, modelDescriptor: AIModelDescriptor?,
        mmProjArtifactPath: String?, prompt: String, image: AIImagePayload,
        probeMode: AIRuntimeProbeMode
    ) -> AIExecutionResult {
        clientInvoker.infer(
            modelID: modelID, modelArtifactPath: modelArtifactPath,
            modelDescriptor: modelDescriptor, mmProjArtifactPath: mmProjArtifactPath,
            prompt: prompt, image: image, probeMode: probeMode
        )
    }
}

/// The AIEngineBridge implementation that attempts real llama.cpp inference.
/// Instantiate with a real LocalGGUFEngineClient (LlamaEngineClient) in production.
struct LocalGGUFEngineBridge: AIEngineBridge {
    private let invoker: any LocalGGUFEngineInvoking

    init(invoker: any LocalGGUFEngineInvoking = LocalGGUFEngineUnavailableInvoker()) {
        self.invoker = invoker
    }

    init(client: any LocalGGUFEngineClient, timeoutMS: Int = 8000) {
        self.invoker = LocalGGUFEngineClientInvoker(client: client, timeoutMS: timeoutMS)
    }

    func runInference(
        modelID: String, modelArtifactPath: String, modelDescriptor: AIModelDescriptor?,
        mmProjArtifactPath: String?, image: AIImagePayload,
        prompt: String, probeMode: AIRuntimeProbeMode
    ) -> AIExecutionResult {
        invoker.infer(
            modelID: modelID, modelArtifactPath: modelArtifactPath,
            modelDescriptor: modelDescriptor, mmProjArtifactPath: mmProjArtifactPath,
            prompt: prompt, image: image, probeMode: probeMode
        )
    }
}
