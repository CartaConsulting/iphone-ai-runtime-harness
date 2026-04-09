// LlamaEngineClient.swift
// iphone-ai-runtime-harness
//
// Concrete LocalGGUFEngineClient backed by a direct llama.cpp bridge package.
//
// SETUP REQUIRED
// ──────────────
// This file imports `HarnessLlamaBridge` — a thin Swift wrapper around the
// llama.cpp C API that you must provide. The bridge exposes:
//
//   TDDCLlamaBridgeImage  →  rename to HarnessLlamaBridgeImage in your bridge
//   TDDCLlamaBridgeRequest → rename to HarnessLlamaBridgeRequest
//   TDDCLlamaBridge.run()  → rename to HarnessLlamaBridge.run()
//
// The bridge used in the TDDC reference project is a local Swift package at
//   Train Dominos Dot Counter/TDDCLlamaBridge/
// You can copy and rename it, or replace it with any llama.cpp Swift wrapper
// that provides the same three-symbol surface area.
//
// Image pipeline:
//   CVPixelBuffer → CIImage (oriented + scaled) → raw RGB bytes → bridge
// The mmproj.gguf file is expected alongside the main GGUF in the model
// directory (AIModelStore downloads it there automatically for LLaVA-style
// models with mmProjFilename set).
//
// Session lifecycle:
//   A fresh bridge invocation loads model/context per inference call to avoid
//   context accumulation across manual captures. llama.cpp memory-maps model
//   weights, so repeated opens are relatively cheap due to the OS file cache.

import CoreImage
import Foundation
// import HarnessLlamaBridge   ← uncomment once your bridge package is linked
import UIKit

// Placeholder type aliases — replace with your bridge's actual types once linked.
// Delete these and uncomment the import above when the bridge is ready.
typealias HarnessLlamaBridgeImage = _HarnessLlamaBridgeImagePlaceholder
typealias HarnessLlamaBridgeRequest = _HarnessLlamaBridgeRequestPlaceholder
struct _HarnessLlamaBridgeImagePlaceholder { let width: Int; let height: Int; let rgbBytes: Data }
struct _HarnessLlamaBridgeRequestPlaceholder {
    let modelPath: String; let mmprojPath: String?; let prompt: String
    let image: HarnessLlamaBridgeImage?; let maxTokens: Int; let contextLength: Int
}
enum _HarnessLlamaBridge {
    static func run(request: HarnessLlamaBridgeRequest) throws -> String {
        throw NSError(domain: "HarnessLlamaBridge", code: -1,
                      userInfo: [NSLocalizedDescriptionKey: "Bridge not linked — replace placeholder types."])
    }
}

// ─────────────────────────────────────────────────────────────────────────────

final class LlamaEngineClient: LocalGGUFEngineClient {
    private let bridgeContextLength = 4096
    private let bridgeMaxTokens = 32

    // MARK: - LocalGGUFEngineClient

    func run(_ request: LocalGGUFEngineInvocationRequest) -> AIExecutionResult {
        let modelURL = URL(fileURLWithPath: request.modelArtifactPath)
        let mmprojURL = request.mmProjArtifactPath.map(URL.init(fileURLWithPath:))
        let imageWidth  = CVPixelBufferGetWidth(request.image.pixelBuffer)
        let imageHeight = CVPixelBufferGetHeight(request.image.pixelBuffer)

        guard FileManager.default.fileExists(atPath: modelURL.path) else {
            return .failure(
                category: .modelUnavailable,
                message: diagnostics(modelURL: modelURL, mmprojURL: mmprojURL,
                    descriptor: request.modelDescriptor, imageWidth: imageWidth,
                    imageHeight: imageHeight, attachmentSummary: "unknown",
                    probeMode: request.probeMode)
                    .message("Model file is missing on disk.", phase: "model-validation")
            )
        }
        if let size = (try? FileManager.default.attributesOfItem(atPath: modelURL.path)[.size] as? NSNumber)?.int64Value,
           size <= 0 {
            return .failure(
                category: .modelUnavailable,
                message: diagnostics(modelURL: modelURL, mmprojURL: mmprojURL,
                    descriptor: request.modelDescriptor, imageWidth: imageWidth,
                    imageHeight: imageHeight, attachmentSummary: "unknown",
                    probeMode: request.probeMode)
                    .message("Model file is empty on disk.", phase: "model-validation")
            )
        }

        let bridgeImage: HarnessLlamaBridgeImage?
        let attachmentSummary: String
        if request.probeMode.shouldAttachImage,
           let prepared = makeBridgeImage(from: request.image,
                                          maxLongestSide: request.probeMode.maxImageDimension) {
            bridgeImage = prepared
            attachmentSummary = "image-\(request.probeMode.maxImageDimension)"
        } else {
            bridgeImage = nil
            attachmentSummary = request.probeMode.shouldAttachImage ? "image-conversion-failed" : "none"
        }

        let diag = diagnostics(modelURL: modelURL, mmprojURL: mmprojURL,
            descriptor: request.modelDescriptor, imageWidth: imageWidth,
            imageHeight: imageHeight, attachmentSummary: attachmentSummary,
            probeMode: request.probeMode)

        var fullText = ""
        var inferenceError: Error?
        var failurePhase = "stream-setup"
        let semaphore = DispatchSemaphore(value: 0)

        DispatchQueue.global(qos: .userInitiated).async {
            do {
                failurePhase = "stream-setup"
                let bridgeRequest = HarnessLlamaBridgeRequest(
                    modelPath: request.modelArtifactPath,
                    mmprojPath: bridgeImage == nil ? nil : request.mmProjArtifactPath,
                    prompt: request.prompt,
                    image: bridgeImage,
                    maxTokens: self.bridgeMaxTokens,
                    contextLength: self.bridgeContextLength
                )
                failurePhase = "first-token-read"
                fullText = try _HarnessLlamaBridge.run(request: bridgeRequest)
            } catch {
                inferenceError = error
            }
            semaphore.signal()
        }

        let waitResult = semaphore.wait(timeout: .now() + .milliseconds(request.timeoutMS))
        if waitResult == .timedOut {
            return .failure(
                category: .timeout,
                message: diag.message("Inference timed out after \(request.timeoutMS) ms.", phase: failurePhase)
            )
        }
        if let error = inferenceError {
            return .failure(
                category: .runtimeUnavailable,
                message: diag.message(Self.describeError(error, phase: failurePhase), phase: failurePhase)
            )
        }
        guard !fullText.isEmpty else {
            return .failure(
                category: .runtimeUnavailable,
                message: diag.message("Model produced no output.", phase: "stream-read")
            )
        }
        return .success(fullText)
    }

    // MARK: - Diagnostics

    private struct Diagnostics {
        let modelName, modelPath, modelSizeSummary, modelRepository: String
        let modelSourceFilename, mmprojState, mmprojPath, mmprojSizeSummary: String
        let mmprojSourceFilename, imageSummary, attachmentSummary, probeSummary: String

        func message(_ detail: String, phase: String? = nil) -> String {
            "[model=\(modelName) modelSize=\(modelSizeSummary) repo=\(modelRepository) " +
            "sourceModel=\(modelSourceFilename) modelPath=\(modelPath) " +
            "mmproj=\(mmprojState) mmprojSize=\(mmprojSizeSummary) " +
            "sourceMmproj=\(mmprojSourceFilename) mmprojPath=\(mmprojPath) " +
            "image=\(imageSummary) attachments=\(attachmentSummary) " +
            "probe=\(probeSummary) phase=\(phase ?? "unknown")] \(detail)"
        }
    }

    private func diagnostics(
        modelURL: URL, mmprojURL: URL?, descriptor: AIModelDescriptor?,
        imageWidth: Int, imageHeight: Int, attachmentSummary: String,
        probeMode: AIRuntimeProbeMode
    ) -> Diagnostics {
        Diagnostics(
            modelName: modelURL.lastPathComponent,
            modelPath: Self.sanitised(modelURL.path),
            modelSizeSummary: Self.fileSizeSummary(for: modelURL),
            modelRepository: Self.sanitised(descriptor?.repository ?? "unknown"),
            modelSourceFilename: Self.sanitised(descriptor?.ggufFilename ?? "unknown"),
            mmprojState: mmprojURL == nil ? "missing" : "present",
            mmprojPath: Self.sanitised(mmprojURL?.path ?? "missing"),
            mmprojSizeSummary: Self.fileSizeSummary(for: mmprojURL),
            mmprojSourceFilename: Self.sanitised(descriptor?.mmProjFilename ?? "none"),
            imageSummary: "\(imageWidth)x\(imageHeight)",
            attachmentSummary: attachmentSummary,
            probeSummary: probeMode.rawValue
        )
    }

    static func describeError(_ error: Error, phase: String) -> String {
        let ns = error as NSError
        let prefix: String
        switch phase {
        case "first-token-read":        prefix = "Generation failed before first token"
        case "continued-stream-read":   prefix = "Generation stream failed after output began"
        case "stream-setup":            prefix = "Generation stream setup failed"
        case "model-validation":        prefix = "Model validation failed"
        default:                        prefix = "Inference failed"
        }
        let desc = sanitised(ns.localizedDescription)
        var detail = desc.isEmpty ? prefix : "\(prefix): \(desc)"
        var meta = ["errorDomain=\(sanitised(ns.domain))", "errorCode=\(ns.code)"]
        if let reason = ns.localizedFailureReason, !reason.isEmpty {
            meta.append("reason=\(sanitised(reason))")
        }
        detail += " [\(meta.joined(separator: " "))]"
        return detail
    }

    static func fileSizeSummary(for url: URL?) -> String {
        guard let url else { return "missing" }
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir),
              !isDir.boolValue,
              let size = (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? NSNumber)?.int64Value
        else { return "missing" }
        if size <= 0 { return "0B" }
        if size < 1_000_000 { return "\(size)B" }
        return String(format: "%.1fMB", Double(size) / 1_000_000.0)
    }

    private static func sanitised(_ value: String) -> String {
        value.replacingOccurrences(of: "\n", with: " ")
             .replacingOccurrences(of: "\r", with: " ")
             .split(whereSeparator: \.isWhitespace)
             .joined(separator: " ")
    }

    // MARK: - Image conversion

    /// CVPixelBuffer + EXIF orientation → RGB bytes scaled to maxLongestSide.
    private func makeBridgeImage(from payload: AIImagePayload, maxLongestSide: Int) -> HarnessLlamaBridgeImage? {
        var ci = CIImage(cvPixelBuffer: payload.pixelBuffer).oriented(payload.orientation)
        let longest = max(ci.extent.width, ci.extent.height)
        if longest > CGFloat(maxLongestSide) {
            let scale = CGFloat(maxLongestSide) / longest
            ci = ci.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        }
        guard let cgImage = CIContext().createCGImage(ci, from: ci.extent),
              let rgbBytes = makeRGBBytes(from: cgImage) else { return nil }
        return HarnessLlamaBridgeImage(width: cgImage.width, height: cgImage.height, rgbBytes: rgbBytes)
    }

    private func makeRGBBytes(from cgImage: CGImage) -> Data? {
        let w = cgImage.width, h = cgImage.height
        guard w > 0, h > 0 else { return nil }
        let bytesPerRow = w * 4
        var rgba = Data(count: h * bytesPerRow)
        let drew = rgba.withUnsafeMutableBytes { buf -> Bool in
            guard let base = buf.baseAddress,
                  let ctx = CGContext(
                    data: base, width: w, height: h, bitsPerComponent: 8,
                    bytesPerRow: bytesPerRow,
                    space: CGColorSpaceCreateDeviceRGB(),
                    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue |
                                CGBitmapInfo.byteOrder32Big.rawValue
                  ) else { return false }
            ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard drew else { return nil }
        var rgb = Data(count: w * h * 3)
        rgba.withUnsafeBytes { rgbaBuf in
            rgb.withUnsafeMutableBytes { rgbBuf in
                let src = rgbaBuf.bindMemory(to: UInt8.self)
                let dst = rgbBuf.bindMemory(to: UInt8.self)
                for i in 0..<(w * h) {
                    dst[i * 3]     = src[i * 4]
                    dst[i * 3 + 1] = src[i * 4 + 1]
                    dst[i * 3 + 2] = src[i * 4 + 2]
                }
            }
        }
        return rgb
    }
}
