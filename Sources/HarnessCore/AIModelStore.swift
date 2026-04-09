//
//  AIModelStore.swift
//  iphone-ai-runtime-harness
//

import Combine
import Foundation

enum ModelDownloadStatus: Equatable {
    case notStarted
    case inProgress(progress: Double)
    case downloaded
    case failed(message: String)

    var isInProgress: Bool {
        if case .inProgress = self { return true }
        return false
    }
}

final class AIModelStore: ObservableObject {
    private static let placeholderGGUFHeader = Data([0x47, 0x47, 0x55, 0x46, 0x00])

    @Published private(set) var availableModels: [AIModelDescriptor]
    @Published private(set) var downloadedModelIDs: Set<String>
    @Published private(set) var activeModelID: String?
    @Published private(set) var downloadStatuses: [String: ModelDownloadStatus] = [:]

    private let defaults: UserDefaults
    private let persistenceEnabled: Bool
    private let downloadedModelsDefaultsKey: String
    private let activeModelDefaultsKey: String
    private let safetyBufferMB: Int
    private let modelArtifactsDirectoryURL: URL

    private var activeTasks: [String: URLSessionDownloadTask] = [:]
    private var progressObservers: [String: NSKeyValueObservation] = [:]
    private lazy var downloadSession: URLSession = {
        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 60
        config.timeoutIntervalForResource = 7200 // 2 hours for multi-GB models
        return URLSession(configuration: config)
    }()

    init(
        models: [AIModelDescriptor],
        defaults: UserDefaults = .standard,
        persistenceEnabled: Bool,
        downloadedModelsDefaultsKey: String,
        activeModelDefaultsKey: String,
        safetyBufferMB: Int,
        modelArtifactsDirectoryURL: URL? = nil
    ) {
        self.availableModels = models
        self.defaults = defaults
        self.persistenceEnabled = persistenceEnabled
        self.downloadedModelsDefaultsKey = downloadedModelsDefaultsKey
        self.activeModelDefaultsKey = activeModelDefaultsKey
        self.safetyBufferMB = safetyBufferMB
        if let modelArtifactsDirectoryURL {
            self.modelArtifactsDirectoryURL = modelArtifactsDirectoryURL
        } else {
            let documentsURL = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
                ?? URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
            self.modelArtifactsDirectoryURL = documentsURL.appendingPathComponent("ai-models", isDirectory: true)
        }
        self.downloadedModelIDs = []
        self.activeModelID = nil
        loadStoredState()
    }

    var activeModel: AIModelDescriptor? {
        guard let activeModelID else { return nil }
        return availableModels.first { $0.id == activeModelID }
    }

    var usedStorageMB: Int {
        availableModels
            .filter { downloadedModelIDs.contains($0.id) }
            .map(\.approximateSizeMB)
            .reduce(0, +)
    }

    var freeDeviceStorageMB: Int? {
        let docsURL = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
        guard let docsURL else { return nil }
        guard let values = try? docsURL.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]) else {
            return nil
        }
        guard let freeBytes = values.volumeAvailableCapacityForImportantUsage else { return nil }
        return Int(freeBytes / 1_000_000)
    }

    var deviceTotalRAMMB: Int {
        Int(ProcessInfo.processInfo.physicalMemory / 1_000_000)
    }

    func modelArtifactURL(for modelID: String) -> URL {
        modelArtifactsDirectoryURL
            .appendingPathComponent(modelID, isDirectory: true)
            .appendingPathComponent("model.gguf", isDirectory: false)
    }

    func mmProjArtifactURL(for modelID: String) -> URL {
        modelArtifactsDirectoryURL
            .appendingPathComponent(modelID, isDirectory: true)
            .appendingPathComponent("mmproj.gguf", isDirectory: false)
    }

    func resolvedActiveModelArtifactPath() -> String? {
        guard let activeModelID else { return nil }
        guard downloadedModelIDs.contains(activeModelID) else { return nil }
        if modelRequiresMmProj(activeModelID),
           resolvedMmProjArtifactPath(for: activeModelID) == nil {
            return nil
        }
        let artifactURL = modelArtifactURL(for: activeModelID)
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: artifactURL.path, isDirectory: &isDirectory),
              !isDirectory.boolValue else { return nil }
        if let fileSize = (try? FileManager.default.attributesOfItem(atPath: artifactURL.path)[.size] as? NSNumber)?.int64Value,
           fileSize <= 0 {
            return nil
        }
        return artifactURL.path
    }

    func resolvedMmProjArtifactPath(for modelID: String) -> String? {
        let url = mmProjArtifactURL(for: modelID)
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory),
              !isDirectory.boolValue else { return nil }
        if let fileSize = (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? NSNumber)?.int64Value,
           fileSize <= 0 {
            return nil
        }
        return url.path
    }

    func canDownload(_ model: AIModelDescriptor) -> (allowed: Bool, reason: String?) {
        if downloadedModelIDs.contains(model.id) {
            return (true, nil)
        }
        // RAM check: model runtime footprint ≈ 1.6× download size + 1.5 GB OS baseline.
        // Budget is capped at 85% of physical RAM to leave headroom for the app and OS.
        let requiredRAMMB = Int(Double(model.approximateSizeMB) * 1.6) + 1500
        let budgetRAMMB = Int(Double(deviceTotalRAMMB) * 0.85)
        if requiredRAMMB > budgetRAMMB {
            return (
                false,
                "This model requires ~\(requiredRAMMB / 1000) GB of RAM to run but this device has \(deviceTotalRAMMB / 1000) GB."
            )
        }
        let requiredStorageMB = model.approximateSizeMB + safetyBufferMB
        guard let freeMB = freeDeviceStorageMB else {
            return (true, nil)
        }
        if freeMB < requiredStorageMB {
            return (
                false,
                "Not enough free storage. Need ~\(requiredStorageMB) MB available including safety buffer."
            )
        }
        return (true, nil)
    }

    /// Starts a real network download of the GGUF model file(s) from HuggingFace.
    /// Progress is reported via `downloadStatuses[id]`.
    /// Call `cancelDownload(id:)` to abort.
    func startDownload(id: String) {
        guard let model = availableModels.first(where: { $0.id == id }) else { return }
        guard !(downloadStatuses[id]?.isInProgress ?? false) else { return }

        let availability = canDownload(model)
        guard availability.allowed else {
            downloadStatuses[id] = .failed(message: availability.reason ?? "Download not allowed.")
            return
        }

        let artifactURL = modelArtifactURL(for: id)
        do {
            try FileManager.default.createDirectory(
                at: artifactURL.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
        } catch {
            downloadStatuses[id] = .failed(message: "Could not prepare artifact directory.")
            return
        }

        downloadStatuses[id] = .inProgress(progress: 0)

        let primaryURL = model.primaryDownloadURL
        let task = downloadSession.downloadTask(with: primaryURL) { [weak self] tempURL, _, error in
            guard let self else { return }
            if let error {
                DispatchQueue.main.async {
                    self.downloadStatuses[id] = .failed(message: error.localizedDescription)
                    self.cleanupTask(id: id)
                }
                return
            }
            guard let tempURL else {
                DispatchQueue.main.async {
                    self.downloadStatuses[id] = .failed(message: "Download failed: no file received.")
                    self.cleanupTask(id: id)
                }
                return
            }
            do {
                if FileManager.default.fileExists(atPath: artifactURL.path) {
                    try FileManager.default.removeItem(at: artifactURL)
                }
                try FileManager.default.moveItem(at: tempURL, to: artifactURL)
            } catch {
                DispatchQueue.main.async {
                    self.downloadStatuses[id] = .failed(message: "Failed to save model file: \(error.localizedDescription)")
                    self.cleanupTask(id: id)
                }
                return
            }

            // If model needs a separate mmproj, start that download next.
            if model.mmProjFilename != nil, let mmProjURL = model.mmProjDownloadURL {
                self.downloadMmProj(modelID: id, from: mmProjURL)
            } else {
                DispatchQueue.main.async {
                    self.markDownloaded(id: id)
                }
            }
        }

        let observer = task.progress.observe(\.fractionCompleted) { [weak self] progress, _ in
            DispatchQueue.main.async {
                self?.downloadStatuses[id] = .inProgress(progress: progress.fractionCompleted * 0.9)
            }
        }

        activeTasks[id] = task
        progressObservers[id] = observer
        task.resume()
    }

    func cancelDownload(id: String) {
        activeTasks[id]?.cancel()
        cleanupTask(id: id)
        downloadStatuses[id] = .notStarted
    }

    /// Synchronous placeholder download used by tests and for state bootstrapping.
    /// Writes a minimal GGUF placeholder to disk so the model appears "ready" in the UI
    /// for simulator testing. On a real device, use `startDownload(id:)`.
    @discardableResult
    func downloadModel(id: String) -> (success: Bool, reason: String?) {
        guard let model = availableModels.first(where: { $0.id == id }) else {
            return (false, "Model is not in the curated registry.")
        }
        let availability = canDownload(model)
        guard availability.allowed else {
            return (false, availability.reason)
        }
        let artifactURL = modelArtifactURL(for: id)
        do {
            try FileManager.default.createDirectory(
                at: artifactURL.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            try ensurePlaceholderArtifact(at: artifactURL)
            if model.mmProjFilename != nil {
                try ensurePlaceholderArtifact(at: mmProjArtifactURL(for: id))
            }
        } catch {
            return (false, "Unable to prepare local model artifact on disk.")
        }
        downloadedModelIDs.insert(id)
        downloadStatuses[id] = .downloaded
        if activeModelID == nil {
            activeModelID = id
        }
        persistStateIfAllowed()
        return (true, nil)
    }

    func deleteModel(id: String) {
        cancelDownload(id: id)
        let artifactDirectory = modelArtifactURL(for: id).deletingLastPathComponent()
        try? FileManager.default.removeItem(at: artifactDirectory)
        downloadedModelIDs.remove(id)
        downloadStatuses[id] = .notStarted
        if activeModelID == id {
            activeModelID = nil
        }
        persistStateIfAllowed()
    }

    func selectActiveModel(id: String) {
        guard downloadedModelIDs.contains(id) else { return }
        activeModelID = id
        persistStateIfAllowed()
    }

    // MARK: - Private

    private func downloadMmProj(modelID: String, from url: URL) {
        let destURL = mmProjArtifactURL(for: modelID)
        let task = downloadSession.downloadTask(with: url) { [weak self] tempURL, _, error in
            guard let self else { return }
            if let error {
                DispatchQueue.main.async {
                    self.markDownloadFailed(
                        id: modelID,
                        message: "Failed to download vision projector file: \(error.localizedDescription)"
                    )
                }
                return
            }
            guard let tempURL else {
                DispatchQueue.main.async {
                    self.markDownloadFailed(id: modelID, message: "Download failed: no vision projector file received.")
                }
                return
            }
            do {
                if FileManager.default.fileExists(atPath: destURL.path) {
                    try FileManager.default.removeItem(at: destURL)
                }
                try FileManager.default.moveItem(at: tempURL, to: destURL)
            } catch {
                DispatchQueue.main.async {
                    self.markDownloadFailed(
                        id: modelID,
                        message: "Failed to save vision projector file: \(error.localizedDescription)"
                    )
                }
                return
            }
            DispatchQueue.main.async {
                self.markDownloaded(id: modelID)
            }
        }

        let observer = task.progress.observe(\.fractionCompleted) { [weak self] progress, _ in
            DispatchQueue.main.async {
                // mmproj is the last 10% of total download progress
                self?.downloadStatuses[modelID] = .inProgress(progress: 0.9 + progress.fractionCompleted * 0.1)
            }
        }

        activeTasks["\(modelID)-mmproj"] = task
        progressObservers["\(modelID)-mmproj"] = observer
        task.resume()
    }

    private func markDownloaded(id: String) {
        downloadedModelIDs.insert(id)
        downloadStatuses[id] = .downloaded
        if activeModelID == nil {
            activeModelID = id
        }
        persistStateIfAllowed()
        cleanupTask(id: id)
        cleanupTask(id: "\(id)-mmproj")
    }

    private func markDownloadFailed(id: String, message: String) {
        downloadedModelIDs.remove(id)
        if activeModelID == id {
            activeModelID = nil
        }
        downloadStatuses[id] = .failed(message: message)
        persistStateIfAllowed()
        cleanupTask(id: id)
        cleanupTask(id: "\(id)-mmproj")
    }

    private func cleanupTask(id: String) {
        activeTasks.removeValue(forKey: id)
        progressObservers.removeValue(forKey: id)
    }

    private func persistStateIfAllowed() {
        guard persistenceEnabled else { return }
        defaults.set(Array(downloadedModelIDs), forKey: downloadedModelsDefaultsKey)
        defaults.set(activeModelID, forKey: activeModelDefaultsKey)
    }

    private func loadStoredState() {
        pruneOrphanedArtifacts()
        guard persistenceEnabled else { return }
        let knownIDs = Set(availableModels.map(\.id))
        if let storedDownloads = defaults.array(forKey: downloadedModelsDefaultsKey) as? [String] {
            downloadedModelIDs = Set(storedDownloads).intersection(knownIDs)
            for id in downloadedModelIDs {
                downloadStatuses[id] = .downloaded
            }
        }
        if let storedActiveModelID = defaults.string(forKey: activeModelDefaultsKey),
           downloadedModelIDs.contains(storedActiveModelID) {
            activeModelID = storedActiveModelID
        }
    }

    /// Deletes any model artifact directory whose ID is not in the current catalog.
    /// Runs at startup so files from removed or renamed catalog entries are cleaned up
    /// automatically and never silently consume device storage.
    private func pruneOrphanedArtifacts() {
        let knownIDs = Set(availableModels.map(\.id))
        let fm = FileManager.default
        guard let contents = try? fm.contentsOfDirectory(
            at: modelArtifactsDirectoryURL,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: .skipsHiddenFiles
        ) else { return }
        for url in contents {
            let isDir = (try? url.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory ?? false
            guard isDir, !knownIDs.contains(url.lastPathComponent) else { continue }
            try? fm.removeItem(at: url)
        }
    }

    private func ensurePlaceholderArtifact(at artifactURL: URL) throws {
        let path = artifactURL.path
        var isDirectory: ObjCBool = false
        let exists = FileManager.default.fileExists(atPath: path, isDirectory: &isDirectory)
        if exists && !isDirectory.boolValue {
            if let data = try? Data(contentsOf: artifactURL),
               data.starts(with: Self.placeholderGGUFHeader.prefix(4)),
               !data.isEmpty {
                return
            }
        }
        try Self.placeholderGGUFHeader.write(to: artifactURL, options: .atomic)
    }

    private func modelRequiresMmProj(_ modelID: String) -> Bool {
        availableModels.first(where: { $0.id == modelID })?.mmProjFilename != nil
    }
}
