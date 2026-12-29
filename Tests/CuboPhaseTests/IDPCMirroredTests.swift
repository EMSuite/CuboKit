import CuboCore
import CuboPhase
import Foundation
import Testing

/// `.mirrored`: the phase continues beyond the edges as its mirror image. The truths are planted phases with their exact
/// derivatives, so no other program's answer is needed.
@Suite struct IDPCMirroredTests {
    /// Every cosine that fits a mirrored scan is recovered to rounding, on an odd, oblong scan with unequal steps. Left out
    /// are the single waves along one axis whose slope has a mean, because the call takes that mean off.
    @Test func everyCosineOfTheScanComesBack() throws {
        let rows = 7, columns = 10, rowStep = 0.8, columnStep = 1.1, scale = 2 * Double.pi * 0.17
        var truth = [Double](repeating: 0, count: rows * columns)
        var row = truth, column = truth
        for k in 0..<rows {
            for m in 0..<columns where !(k == 0 && m % 2 == 1) && !(m == 0 && k % 2 == 1) {
                let a = cos(Double(3 * k * k + 7 * m + 1))
                let kr = Double.pi * Double(k) / Double(rows), kc = Double.pi * Double(m) / Double(columns)
                for r in 0..<rows {
                    let u = kr * (Double(r) + 0.5)
                    for c in 0..<columns {
                        let v = kc * (Double(c) + 0.5), j = r * columns + c
                        truth[j] += a * cos(u) * cos(v)
                        row[j] -= a * kr / rowStep * sin(u) * cos(v)
                        column[j] -= a * kc / columnStep * cos(u) * sin(v)
                    }
                }
            }
        }
        let field = try ScanVectorField(scanRows: rows, scanColumns: columns, row: row.map { $0 / scale + 2 },
                                        column: column.map { $0 / scale - 3 })
        let calibration = try IDPCPhysicalCalibration(rowSamplingAngstrom: rowStep, columnSamplingAngstrom: columnStep,
                                                      reciprocalAngstromPerDetectorPixel: 0.17)
        let mean = truth.reduce(0, +) / Double(truth.count)
        for map in [try IDPC.integratePhysical(field, calibration: calibration, boundary: .mirrored),
                    try IDPC.integrate(field, rowSampling: rowStep, columnSampling: columnStep, gradientScale: scale,
                                       regularization: 0, boundary: .mirrored)] {
            let gap = zip(map, truth).map { abs($0 - $1 + mean) }.max() ?? .infinity
            #expect(gap < 1e-12)
        }
    }

    /// Wide features at full height, where the defaults show about half of them (issue 149). A lattice is right in both.
    @Test(arguments: ["blob", "blob at the edge", "step", "lattice"]) func fullHeight(_ name: String) throws {
        let size = 128, truth = Planted.make(name, size: size)
        let field = try ScanVectorField(scanRows: size, scanColumns: size, row: truth.row, column: truth.column)
        let whole = Planted.share(try IDPC.integrate(field, boundary: .mirrored), of: truth.phase, size: size)
        let damped = Planted.share(try IDPC.integrate(field), of: truth.phase, size: size)
        #expect(abs(whole - 1) < 0.01)
        if name == "lattice" { #expect(damped > 0.95) } else { #expect(damped < 0.7) }
        // The choice of a damped map remains, and it says what it is by its number.
        let asked = Planted.share(try IDPC.integrate(field, regularization: 1e-4, boundary: .mirrored), of: truth.phase, size: size)
        if name == "lattice" { #expect(asked > 0.95) } else { #expect(asked < 0.8) }
    }

    /// A constant left in the shifts does nothing. A slope, as descan leaves it, bends the map into the bowl that has this
    /// slope, and the plane fit takes it off again.
    @Test func whatTheShiftsMustNotHold() throws {
        let size = 128, truth = Planted.make("blob", size: size)
        func field(_ offset: Double, _ slope: Double) throws -> ScanVectorField {
            var row = truth.row, column = truth.column
            for r in 0..<size {
                for c in 0..<size {
                    row[r * size + c] += offset + slope * Double(r)
                    column[r * size + c] += offset + slope * Double(c)
                }
            }
            return try ScanVectorField(scanRows: size, scanColumns: size, row: row, column: column)
        }
        let clean = try IDPC.integrate(field(0, 0), boundary: .mirrored)
        let shifted = try IDPC.integrate(field(0.05, 0), boundary: .mirrored)
        #expect(zip(clean, shifted).allSatisfy { abs($0 - $1) < 1e-12 })

        let slope = 0.05 / Double(size - 1), bent = try IDPC.integrate(field(0, slope), boundary: .mirrored)
        let bowl = zip(bent, clean).map { $0 - $1 }
        let height = (bowl.max() ?? 0) - (bowl.min() ?? 0), half = Double(size) / 2, expected = slope * half * half
        #expect(abs(height / expected - 1) < 0.03)

        let flat = try CenterOfMassReference.normalize(field(0.05, slope), reference: .planeFit).normalized
        let flatClean = try CenterOfMassReference.normalize(field(0, 0), reference: .planeFit).normalized
        let a = try IDPC.integrate(flat, boundary: .mirrored), b = try IDPC.integrate(flatClean, boundary: .mirrored)
        #expect(zip(a, b).allSatisfy { abs($0 - $1) < 1e-10 })
        // It takes height of a blob this wide with it, as py4DSTEM's default does (docs/idpc.md: 0.55).
        #expect(abs(Planted.share(b, of: truth.phase, size: size) - 0.55) < 0.01)
    }

    /// Without a value the regularization is 1e-4 as before for the other boundaries and 0 here.
    @Test func theRegularizationNobodyNamed() throws {
        let field = try ScanVectorField(scanRows: 6, scanColumns: 5, row: (0..<30).map { sin(Double($0)) },
                                        column: (0..<30).map { cos(Double($0) * 0.7) })
        for (boundary, value) in [(IDPCBoundary.periodic, 1e-4), (.zeroPadded(factor: 2), 1e-4), (.mirrored, 0)] {
            #expect(try IDPC.integrate(field, boundary: boundary)
                == IDPC.integrate(field, regularization: value, boundary: boundary))
        }
    }

    /// The mirrored grid has twice the rows and columns, so it needs what padding by 2 needs.
    @Test func theMirroredGridCounts() throws {
        let field = try ScanVectorField(scanRows: 6, scanColumns: 5, row: [Double](repeating: 1, count: 30),
                                        column: [Double](repeating: 1, count: 30))
        #expect(throws: Never.self) { try IDPC.integrate(field, boundary: .mirrored, memoryLimit: 3840) }
        #expect(throws: MemoryCapExceeded(what: "The iDPC grid of 12 x 10", bytes: 3840, cap: 3839)) {
            try IDPC.integrate(field, boundary: .mirrored, memoryLimit: 3839)
        }
    }
}

/// Phases of known height with their exact derivatives, one scan step apart.
private struct Planted {
    var phase: [Double], row: [Double], column: [Double]

    static func make(_ name: String, size: Int) -> Planted {
        var out = Planted(phase: [], row: [], column: [])
        let middle = Double(size) / 2
        for r in 0..<size {
            for c in 0..<size {
                let y = Double(r), x = Double(c)
                let value: (Double, Double, Double)
                switch name {
                case "blob": value = blob(y - middle + 3, x - middle - 5, sigma: 25)
                case "blob at the edge": value = blob(y - middle, x - 4, sigma: 15)
                case "step":
                    let u = (x - 0.45 * Double(size)) / 3, slope = 0.5 / (cosh(u) * cosh(u)) / 3
                    value = (0.5 * (1 + tanh(u)), 0, slope)
                default:
                    let k = 2 * Double.pi / 8
                    value = (cos(k * x) * cos(k * y), -k * cos(k * x) * sin(k * y), -k * sin(k * x) * cos(k * y))
                }
                out.phase.append(value.0); out.row.append(value.1); out.column.append(value.2)
            }
        }
        return out
    }

    private static func blob(_ y: Double, _ x: Double, sigma: Double) -> (Double, Double, Double) {
        let width = sigma * sigma, height = exp(-(y * y + x * x) / (2 * width))
        return (height, -y / width * height, -x / width * height)
    }

    /// The share of the true height that a map holds, by least squares, a plane taken off both.
    static func share(_ map: [Double], of truth: [Double], size: Int) -> Double {
        let a = flat(map, size), b = flat(truth, size)
        var product = 0.0, square = 0.0
        for i in a.indices { product += a[i] * b[i]; square += b[i] * b[i] }
        return product / square
    }

    private static func flat(_ map: [Double], _ size: Int) -> [Double] {
        let middle = Double(size - 1) / 2, count = Double(size * size)
        let squares = count * (Double(size * size) - 1) / 12
        var sum = 0.0, down = 0.0, across = 0.0
        for r in 0..<size {
            for c in 0..<size {
                let v = map[r * size + c]
                sum += v; down += v * (Double(r) - middle); across += v * (Double(c) - middle)
            }
        }
        var out = map
        for r in 0..<size {
            for c in 0..<size {
                let y = Double(r) - middle, x = Double(c) - middle
                out[r * size + c] -= sum / count + down / squares * y + across / squares * x
            }
        }
        return out
    }
}
