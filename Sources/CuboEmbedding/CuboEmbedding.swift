import Foundation

// PCA, k-means and the diffraction-pattern featurisation behind them. The primary entry points follow scikit-learn 1.4.2;
// the numerics of mac4DSTEM's diffraction-embedding pipeline are separate, explicitly named options.

/// Why an embedding computation was refused.
public enum EmbeddingError: Error, Sendable, Equatable, CustomStringConvertible {
    /// The data length does not equal rows × columns, a dimension is zero, or too few rows were given.
    case invalidShape(String)
    /// The requested component or cluster count is outside what the chosen variant accepts.
    case invalidCount(String)
    /// A value is NaN or infinite.
    case nonFinite
    /// LAPACK reported a failure (its `info` value).
    case solverFailed(Int)

    public var description: String {
        switch self {
        case .invalidShape(let m): return "Invalid shape: \(m)"
        case .invalidCount(let m): return "Invalid count: \(m)"
        case .nonFinite: return "The data contain non-finite values."
        case .solverFailed(let info): return "The eigensolver failed (LAPACK info \(info))."
        }
    }
}

/// Whether `count` values fill a `rows × columns` matrix: false, not a trap, for a negative extent or a product past `Int`.
func fills(_ count: Int, rows: Int, columns: Int) -> Bool {
    guard rows >= 0, columns >= 0 else { return false }
    let (product, overflow) = rows.multipliedReportingOverflow(by: columns)
    return !overflow && product == count
}

/// A limit in a refusal: "2.0 GB".
func gigabytes(_ bytes: Int) -> String { String(format: "%.1f GB", Double(bytes) / 1e9) }

/// Whether `matrices` of `rows × columns` Doubles are worth asking the memory for: their size fits an `Int` and `limit` bytes
/// (half of the physical memory by default). An allocation beyond the memory ends the program, so a slip in a count is refused before it.
func isAllocatable(rows: Int, columns: Int, matrices: Int = 1,
                   limit: Int = Int(clamping: ProcessInfo.processInfo.physicalMemory / 2)) -> Bool {
    let (one, tooLarge) = rows.multipliedReportingOverflow(by: columns)
    let (all, tooMany) = one.multipliedReportingOverflow(by: matrices)
    return !tooLarge && !tooMany && all <= limit / MemoryLayout<Double>.stride
}
