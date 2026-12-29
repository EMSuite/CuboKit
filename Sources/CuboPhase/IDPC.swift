import Foundation
import CuboCore

/// Boundary assumptions for Fourier integration of a scan-frame vector field.
public enum IDPCBoundary: Sendable, Equatable {
    /// Solve on the native scan grid, with opposite edges adjacent.
    case periodic
    /// Center the field in a zero-valued grid, enlarged by an integer factor.
    case zeroPadded(factor: Int)
    /// Continue the phase beyond every edge as its mirror image: the field is extended to twice the rows and columns, each
    /// component changing its sign across the edges it points at (Bon, Monneret and Wattellier, Applied Optics 51, 5698,
    /// 2012). The phase needs neither to vanish nor to repeat at the edges.
    case mirrored
}

/// Physical calibration converting detector-pixel CoM shifts to projected phase.
public struct IDPCPhysicalCalibration: Sendable, Equatable {
    /// Scan sampling in Å per scan pixel.
    public let rowSamplingAngstrom: Double, columnSamplingAngstrom: Double
    /// Reciprocal sampling in Å⁻¹ per detector pixel.
    public let reciprocalAngstromPerDetectorPixel: Double
    /// Requires finite positive sampling on all three axes.
    public init(rowSamplingAngstrom: Double, columnSamplingAngstrom: Double,
                reciprocalAngstromPerDetectorPixel: Double) throws {
        guard [rowSamplingAngstrom,columnSamplingAngstrom,reciprocalAngstromPerDetectorPixel].allSatisfy({$0.isFinite && $0 > 0}) else {
            throw CuboPhaseError.invalidParameter("iDPC calibration must be positive and finite")
        }
        self.rowSamplingAngstrom = rowSamplingAngstrom; self.columnSamplingAngstrom = columnSamplingAngstrom
        self.reciprocalAngstromPerDetectorPixel = reciprocalAngstromPerDetectorPixel
    }
}

/// Fourier least-squares integration, distinct from iterative ``DPC``.
public enum IDPC {
    /// Integrates a scan-frame field into a row-major, zero-mean scalar map.
    /// Solves φ̂ = −i(q·F̂)/(2π(q²+εq²max)), with q²max=(0.5/dr)²+(0.5/dc)².
    /// Mean-subtracts each component before padding and the phase after cropping.
    /// Sampling sets spatial units; `gradientScale` converts input values to a gradient.
    /// The field must already be rotated/transposed into the scan frame by the caller.
    ///
    /// `regularization` is ε. Without a value it is 1e-4 for `.periodic` and `.zeroPadded`, and 0 for `.mirrored`. An ε above
    /// 0 weakens wide features: at 1e-4 the map of a 256 x 256 scan holds 72 % of a blob of sigma 10 scan positions and
    /// 46 % of a step, so it shows a lattice on an even background and is no phase in radians. `.mirrored` with ε = 0
    /// loses no height, up to the mean slope of the phase, which goes with the mean of the field. It also shows whatever is
    /// wrong with the shifts at large distances: a slope left by descan bends the whole map.
    /// ``CenterOfMassReference/planeFit`` takes the slope off, and with it height of features that are not small against
    /// the scan (2 % at a tenth of its width, half at half); an origin measured apart from the specimen does not.
    /// A padded grid that needs more than `memoryLimit` bytes (32 a point; half the physical memory by default) throws
    /// `MemoryCapExceeded`. The work space of the Fourier transform comes on top, up to another 32 a point.
    public static func integrate(_ field: ScanVectorField, rowSampling: Double = 1,
                                 columnSampling: Double = 1, gradientScale: Double = 1,
                                 regularization: Double? = nil,
                                 boundary: IDPCBoundary = .zeroPadded(factor:2),
                                 memoryLimit: Int = MemoryCapExceeded.defaultCap()) throws -> [Double] {
        let rows = field.scanRows, columns = field.scanColumns, mirrored = boundary == .mirrored
        let regularization = regularization ?? (mirrored ? 0 : 1e-4)
        guard rows > 1, columns > 1,
              rowSampling.isFinite, rowSampling > 0, columnSampling.isFinite, columnSampling > 0,
              gradientScale.isFinite, regularization.isFinite, regularization >= 0,
              field.row.allSatisfy(\.isFinite), field.column.allSatisfy(\.isFinite) else {
            throw CuboPhaseError.invalidParameter("iDPC needs a finite field, positive sampling and nonnegative regularization")
        }
        let factor: Int
        switch boundary {
        case .periodic: factor = 1
        case .zeroPadded(let value): factor = value
        case .mirrored: factor = 2
        }
        guard factor > 0, rows <= Int.max/factor, columns <= Int.max/factor else {
            throw CuboPhaseError.invalidParameter("iDPC padded dimensions overflow or factor is not positive")
        }
        let nr = rows*factor, nc = columns*factor
        guard nr <= Int.max/nc, nr*nc <= Int.max/MemoryLayout<Double>.stride else {
            throw CuboPhaseError.invalidParameter("iDPC padded element count overflows")
        }
        _ = try checkedMapCount("The iDPC grid", rows: nr, columns: nc, elementBytes: 4 * MemoryLayout<Double>.stride,
                                cap: memoryLimit)
        let qmax = pow(0.5/rowSampling,2)+pow(0.5/columnSampling,2)
        let epsilon = regularization*qmax
        guard qmax.isFinite, qmax > 0, epsilon.isFinite else {
            throw CuboPhaseError.invalidParameter("iDPC frequency scale overflows or underflows")
        }
        let ro = mirrored ? 0 : (nr-rows)/2, co = mirrored ? 0 : (nc-columns)/2
        let row = field.row.map{$0*gradientScale}, column = field.column.map{$0*gradientScale}
        guard row.allSatisfy(\.isFinite), column.allSatisfy(\.isFinite) else {
            throw CuboPhaseError.invalidParameter("iDPC gradient conversion overflow")
        }
        let meanRow = NumPySum.mean(row), meanColumn = NumPySum.mean(column)
        var ar = [Double](repeating:0,count:nr*nc), ai = ar, br = ar, bi = ar
        for r in 0..<rows { for c in 0..<columns {
            let k = (r+ro)*nc+c+co, j = r*columns+c
            ar[k] = row[j]-meanRow; br[k] = column[j]-meanColumn
        } }
        if mirrored { extendByMirroring(&ar, &br, rows: rows, columns: columns) }
        let fft = FFT2D(rows:nr,columns:nc)
        fft.transform(&ar,&ai,inverse:false); fft.transform(&br,&bi,inverse:false)
        for r in 0..<nr { for c in 0..<nc {
            let qr = Double(r < (nr+1)/2 ? r : r-nr)/Double(nr)/rowSampling
            let qc = Double(c < (nc+1)/2 ? c : c-nc)/Double(nc)/columnSampling
            let k = r*nc+c, q2 = qr*qr+qc*qc
            if q2 == 0 { ar[k] = 0; ai[k] = 0; continue }
            let denominator = 2 * Double.pi * (q2+epsilon)
            let re = qr*ar[k]+qc*br[k], im = qr*ai[k]+qc*bi[k]
            ar[k] = im/denominator; ai[k] = -re/denominator
        } }
        fft.transform(&ar,&ai,inverse:true)
        var result = [Double](repeating:0,count:rows*columns)
        for r in 0..<rows { for c in 0..<columns { result[r*columns+c] = ar[(r+ro)*nc+c+co] } }
        let mean = NumPySum.mean(result)
        result = result.map{$0-mean}
        guard result.allSatisfy(\.isFinite) else { throw CuboPhaseError.invalidParameter("iDPC integration overflow") }
        return result
    }

    /// Fills a grid of 2 rows x 2 columns whose first quarter holds the gradient of a phase, so that it is the gradient of
    /// that phase mirrored at both edges: a component changes its sign along its own direction and keeps it along the other.
    private static func extendByMirroring(_ row: inout [Double], _ column: inout [Double], rows: Int, columns: Int) {
        let width = 2 * columns
        for r in 0..<rows {
            let top = r * width, bottom = (2 * rows - 1 - r) * width
            for c in 0..<columns {
                let opposite = width - 1 - c
                let a = row[top + c], b = column[top + c]
                row[top + opposite] = a; column[top + opposite] = -b
                row[bottom + c] = -a; column[bottom + c] = b
                row[bottom + opposite] = -a; column[bottom + opposite] = -b
            }
        }
    }

    /// Returns projected phase in radians, using ∇φ=2π·Q_sampling·CoM.
    /// Sampling is in Å per scan pixel and Å⁻¹ per detector pixel. What the map loses of the
    /// phase's height depends on the regularization and on what was taken off the field; see `integrate`.
    public static func integratePhysical(_ field: ScanVectorField, calibration: IDPCPhysicalCalibration,
                                         regularization: Double? = nil,
                                         boundary: IDPCBoundary = .zeroPadded(factor:2),
                                         memoryLimit: Int = MemoryCapExceeded.defaultCap()) throws -> [Double] {
        try integrate(field,rowSampling:calibration.rowSamplingAngstrom,
                      columnSampling:calibration.columnSamplingAngstrom,
                      gradientScale:2 * .pi * calibration.reciprocalAngstromPerDetectorPixel,
                      regularization:regularization,boundary:boundary,memoryLimit:memoryLimit)
    }
}
