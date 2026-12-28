//
//  Results.swift
//  What CuboVirtual returns: Double images that record the path that made them.
//
//  Double on purpose: py4DSTEM's virtual image of an integer cube is an exact integer sum (NumPy sums uint16 × bool in
//  uint64); a Float32 result would round it above 2^24, and a kit whose numbers are the reference cannot round where the
//  reference does not.
//

import CuboCore
import Foundation

/// Where a reduction ran. There is no automatic choice: a number never depends on the hardware unless the caller asks.
public enum ComputePath: String, Sendable, Hashable, Codable, CaseIterable {
    /// Accelerate on the CPU, Double accumulation: the reference path.
    case cpu
    /// Metal compute kernels, Float32 accumulation, Double combination across tiles; within relative 1e-5 of
    /// the CPU path.
    case metal
}

/// A real-space image, one value per scan position, `scanRows × scanColumns`, row-major.
public struct ScanImage: Sendable, Equatable {
    public let scanRows: Int
    public let scanColumns: Int
    public let values: [Double]
    public let path: ComputePath

    /// Throws `CuboVirtualError.sizeMismatch` unless `values` holds `scanRows * scanColumns` numbers.
    public init(scanRows: Int, scanColumns: Int, values: [Double], path: ComputePath) throws {
        guard fills(values.count, rows: scanRows, columns: scanColumns) else {
            throw CuboVirtualError.sizeMismatch(rows: scanRows, columns: scanColumns, received: values.count)
        }
        self.init(uncheckedRows: scanRows, columns: scanColumns, values: values, path: path)
    }

    /// For the kit's own results, whose length follows from the extents.
    package init(uncheckedRows scanRows: Int, columns scanColumns: Int, values: [Double], path: ComputePath) {
        assert(values.count == scanRows * scanColumns)
        self.scanRows = scanRows
        self.scanColumns = scanColumns
        self.values = values
        self.path = path
    }

    public subscript(row: Int, column: Int) -> Double { values[row * scanColumns + column] }
}

/// A diffraction-space image, one value per detector pixel, `detectorRows × detectorColumns`, row-major.
public struct DetectorImage: Sendable, Equatable {
    public let detectorRows: Int
    public let detectorColumns: Int
    public let values: [Double]
    public let path: ComputePath

    /// Throws `CuboVirtualError.sizeMismatch` unless `values` holds `detectorRows * detectorColumns` numbers.
    public init(detectorRows: Int, detectorColumns: Int, values: [Double], path: ComputePath) throws {
        guard fills(values.count, rows: detectorRows, columns: detectorColumns) else {
            throw CuboVirtualError.sizeMismatch(rows: detectorRows, columns: detectorColumns, received: values.count)
        }
        self.init(uncheckedRows: detectorRows, columns: detectorColumns, values: values, path: path)
    }

    /// For the kit's own results, whose length follows from the extents.
    package init(uncheckedRows detectorRows: Int, columns detectorColumns: Int, values: [Double], path: ComputePath) {
        assert(values.count == detectorRows * detectorColumns)
        self.detectorRows = detectorRows
        self.detectorColumns = detectorColumns
        self.values = values
        self.path = path
    }

    public subscript(row: Int, column: Int) -> Double { values[row * detectorColumns + column] }
}

public enum CuboVirtualError: Error, Equatable, Sendable, LocalizedError {
    case innerNotBelowOuter(inner: Double, outer: Double)
    case negativeRadius(Double)
    case negativeRectangleBound
    case nonFiniteGeometry
    case pointOutsideDetector(row: Int, column: Int)
    case maskLengthMismatch(expected: Int, received: Int)
    /// An image was given a number of values that is not its rows times its columns.
    case sizeMismatch(rows: Int, columns: Int, received: Int)
    /// A Metal path was asked for on a machine without a Metal device; the caller may run `.cpu` instead.
    case noMetalDevice
    case metal(String)
    /// py4DSTEM's probe-size estimate found no trusted radius or centre (it returns NaN there).
    case probeNotFound(String)
    case invalidRadius(Double)
    case invalidPixelSize(Double)
    /// py4DSTEM adds the origin in pixels and then divides by the pixel size; the kit refuses the combination.
    case centeredAndCalibrated
    case originMapMismatch(String)
    case unsupportedOnMetal(String)
    /// An argument py4DSTEM would turn into NaN, ∞ or an exception (an empty selection, an upsampling factor of 2, ...).
    case invalidInput(String)

    public var errorDescription: String? {
        switch self {
        case .innerNotBelowOuter(let i, let o): "The annulus's outer radius (\(o)) must exceed its inner radius (\(i))."
        case .negativeRadius(let r): "A detector radius cannot be negative (\(r))."
        case .negativeRectangleBound: "A rectangle bound cannot round below zero."
        case .nonFiniteGeometry: "A detector geometry needs finite values."
        case .pointOutsideDetector(let r, let c): "The point (\(r), \(c)) is outside the detector."
        case .maskLengthMismatch(let e, let r): "A mask needs \(e) weights, one per detector pixel; got \(r)."
        case .sizeMismatch(let r, let c, let n): "An image of \(r) × \(c) cannot hold \(n) values."
        case .noMetalDevice: "No Metal device is available; run the CPU path."
        case .metal(let detail): "The Metal path failed: \(detail)."
        case .probeNotFound(let why): "No probe disk was found in the pattern: \(why)."
        case .invalidRadius(let r): "The disk radius must be positive and finite (\(r))."
        case .invalidPixelSize(let p): "The pixel size must be positive and finite (\(p))."
        case .centeredAndCalibrated: "Give the geometry either centred on the origin (pixels) or calibrated (Å⁻¹), not both."
        case .originMapMismatch(let why): "The origin map does not fit the cube: \(why)."
        case .unsupportedOnMetal(let what): "\(what) runs on the CPU only; use the .cpu path."
        case .invalidInput(let why): "Invalid input: \(why)."
        }
    }
}
