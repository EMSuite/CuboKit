import CuboCore
import Foundation
import Synchronization

// The engines are full batch: within one iteration nothing they read changes, and every position only adds to sums. So the
// positions are transformed side by side, a batch at a time, and then added up by parts of the sums (strips of object rows, of
// probe rows), each part taking the positions in scan order. Every element of a sum receives the same terms in the same order as
// in a loop over the positions, so the result is bit identical to that loop whatever the batch size and the number of cores.

/// The batches of one iteration over `count` positions.
package struct PositionBatches: Sendable {
    /// Fixed sizes in place of the machine's, for the tests that show that they do not matter.
    package struct Sizes: Sendable {
        package let batch: Int, workers: Int
        package init(batch: Int, workers: Int) { self.batch = max(batch, 1); self.workers = max(workers, 1) }
    }
    @TaskLocal package static var fixedSizes: Sizes?

    /// Positions per batch (the slots a caller holds buffers for) and the number of concurrent workers.
    package let count: Int, size: Int, workers: Int
    /// What the buffers of a batch may take, unless a single position needs more.
    package static let maxBytes = 256 << 20
    /// The number of parts a sum over `length` rows is split into.
    func parts(of length: Int) -> Int { min(max(length, 1), workers) }

    /// Four positions per core, fewer when their buffers (`bytesPerPosition` each) would pass `maxBytes`.
    package init(count: Int, bytesPerPosition: Int, maxBytes: Int = Self.maxBytes) {
        self.count = count
        if let fixed = Self.fixedSizes {
            size = min(fixed.batch, max(count, 1)); workers = min(fixed.workers, size)
        } else {
            let cores = max(ProcessInfo.processInfo.activeProcessorCount, 1)
            size = min(4 * cores, max(maxBytes / max(bytesPerPosition, 1), 1), max(count, 1))
            workers = min(cores, size)
        }
    }

    /// Calls `transform(position, slot, worker)` for every position of a batch, concurrently (a worker runs one at a time, a slot
    /// belongs to one position; all positions, or those of `positions`), then `add(positions, part)` for every part, concurrently,
    /// then goes to the next batch.
    /// `check` is called on the caller's thread before each batch and stops the pass by throwing.
    package func run(_ positions: Range<Int>? = nil, check: () throws -> Void,
                     transform: @Sendable (_ position: Int, _ slot: Int, _ worker: Int) -> Void,
                     parts: Int, add: @Sendable (_ positions: Range<Int>, _ part: Int) -> Void) throws {
        let positions = positions ?? 0..<count
        var first = positions.lowerBound
        while first < positions.upperBound {
            try check()
            let batch = first..<min(first + size, positions.upperBound)
            let next = Atomic<Int>(batch.lowerBound)
            DispatchQueue.concurrentPerform(iterations: min(workers, batch.count)) { worker in
                while true {
                    let position = next.wrappingAdd(1, ordering: .relaxed).oldValue
                    if position >= batch.upperBound { return }
                    transform(position, position - batch.lowerBound, worker)
                }
            }
            if parts > 0 { DispatchQueue.concurrentPerform(iterations: parts) { add(batch, $0) } }
            first = batch.upperBound
        }
    }

    /// The distance between two slots of a buffer that holds `count` elements for each: `count` rounded up, so that every slot starts
    /// as aligned as the buffer itself and vDSP sees the same alignment in each.
    static func stride(_ count: Int) -> Int { (count + 15) & ~15 }

    /// The rows of part `part` of `parts` over `length` rows.
    static func rows(_ part: Int, of parts: Int, length: Int) -> Range<Int> {
        length * part / parts ..< length * (part + 1) / parts
    }
}

/// A zeroed buffer owned by hand, so that the hot loops use plain pointers and the workers write their own parts of it.
struct OwnedBuffer<Element: BinaryFloatingPoint & Sendable>: @unchecked Sendable {
    let pointer: UnsafeMutablePointer<Element>
    let count: Int
    init(_ count: Int) {
        self.count = count
        pointer = .allocate(capacity: max(count, 1))
        pointer.initialize(repeating: 0, count: max(count, 1))
    }
    init(_ values: [Double]) {
        self.init(values.count)
        for k in values.indices { pointer[k] = Element(values[k]) }
    }
    func zero() { pointer.update(repeating: 0, count: count) }
    func free() { pointer.deallocate() }
    /// The largest element, as `Array.max()` finds it.
    var maximum: Element { UnsafeBufferPointer(start: pointer, count: count).max()! }
    var doubles: [Double] { (0..<count).map { Double(pointer[$0]) } }
}

/// Where the patch of each slot lies in the periodic object: the object row of every probe row and the object column of every
/// probe column.
struct PatchIndices: @unchecked Sendable {
    let rows: Int, columns: Int, objectRows: Int, objectColumns: Int
    private let objectRow: UnsafeMutablePointer<Int>, objectColumn: UnsafeMutablePointer<Int>

    init(slots: Int, rows: Int, columns: Int, objectRows: Int, objectColumns: Int) {
        self.rows = rows; self.columns = columns; self.objectRows = objectRows; self.objectColumns = objectColumns
        objectRow = .allocate(capacity: slots * rows); objectRow.initialize(repeating: 0, count: slots * rows)
        objectColumn = .allocate(capacity: slots * columns); objectColumn.initialize(repeating: 0, count: slots * columns)
    }
    func free() { objectRow.deallocate(); objectColumn.deallocate() }

    /// The patch centred on the object pixel (`row`, `column`).
    func set(slot: Int, row: Int, column: Int) {
        func wrapped(_ v: Int, _ n: Int) -> Int { let m = v % n; return m < 0 ? m + n : m }
        for r in 0..<rows { objectRow[slot * rows + r] = wrapped(row + (r < (rows + 1) / 2 ? r : r - rows), objectRows) }
        for c in 0..<columns {
            objectColumn[slot * columns + c] = wrapped(column + (c < (columns + 1) / 2 ? c : c - columns), objectColumns)
        }
    }
    /// Calls `body` with every probe pixel of the patch and the object pixel under it.
    @inline(__always) func forEachPixel(slot: Int, _ body: (_ probe: Int, _ object: Int) -> Void) {
        let rowOf = rowPointer(slot: slot), columnOf = columnPointer(slot: slot)
        for r in 0..<rows {
            let base = r * columns, rowStart = rowOf[r] * objectColumns
            for c in 0..<columns { body(base + c, rowStart + columnOf[c]) }
        }
    }
    func rowPointer(slot: Int) -> UnsafePointer<Int> { UnsafePointer(objectRow + slot * rows) }
    func columnPointer(slot: Int) -> UnsafePointer<Int> { UnsafePointer(objectColumn + slot * columns) }
}

/// A position's nearest pixel (ties to even) and the fraction left.
func nearestPixel(_ p: PtychographyPosition) -> (row: Int, column: Int, rowFraction: Double, columnFraction: Double) {
    let r = Int(p.row.rounded(.toNearestOrEven)), c = Int(p.column.rounded(.toNearestOrEven))
    return (r, c, p.row - Double(r), p.column - Double(c))
}

/// A complex grid for every slot of a batch: slots `stride` elements apart, the pixels of a grid `step` apart (2 when real and
/// imaginary parts alternate, as on the GPU).
struct SlotFields<Element: Sendable>: @unchecked Sendable {
    let re: UnsafePointer<Element>, im: UnsafePointer<Element>, stride: Int, step: Int
    /// The first pixel of row `r` of a slot's grid.
    @inline(__always) func row(_ slot: Int, _ r: Int, _ columns: Int) -> (UnsafePointer<Element>, UnsafePointer<Element>) {
        let base = slot * stride + r * columns * step
        return (re + base, im + base)
    }
}

extension SlotFields where Element: BinaryFloatingPoint {
    /// The grids of `count` pixels in two buffers made for a batch.
    init(_ re: OwnedBuffer<Element>, _ im: OwnedBuffer<Element>, count: Int) {
        self.init(re: UnsafePointer(re.pointer), im: UnsafePointer(im.pointer), stride: PositionBatches.stride(count), step: 1)
    }
}

/// The sums of the object update (gradient, probe intensity) and of the probe update (gradient, object intensity).
struct UpdateSums<Element: BinaryFloatingPoint & Sendable>: Sendable {
    let objectRe: OwnedBuffer<Element>, objectIm: OwnedBuffer<Element>, probeIntensity: OwnedBuffer<Element>
    let probeRe: OwnedBuffer<Element>, probeIm: OwnedBuffer<Element>, objectIntensity: OwnedBuffer<Element>
    init(objectCount: Int, probeCount: Int) {
        objectRe = .init(objectCount); objectIm = .init(objectCount); probeIntensity = .init(objectCount)
        probeRe = .init(probeCount); probeIm = .init(probeCount); objectIntensity = .init(probeCount)
    }
    private var all: [OwnedBuffer<Element>] { [objectRe, objectIm, probeIntensity, probeRe, probeIm, objectIntensity] }
    func zero() { all.forEach { $0.zero() } }
    func free() { all.forEach { $0.free() } }
}

extension UpdateSums {
    /// The parts the two sets of sums are added up in: strips of object rows, then strips of probe rows.
    static func parts(_ batches: PositionBatches, _ patches: PatchIndices) -> (object: Int, probe: Int) {
        (batches.parts(of: patches.objectRows), batches.parts(of: patches.rows))
    }

    /// Adds the slots `0..<slots`, in order, to part `part`: with the shifted probe `s`, the difference wave `f` and the object
    /// patch `o`, `conj(s) f` and `|s|^2` to the object's sums, `conj(o) f` and `|o|^2` to the probe's.
    func add(slots: Int, part: Int, of parts: (object: Int, probe: Int), patches: PatchIndices,
             object: (re: OwnedBuffer<Element>, im: OwnedBuffer<Element>),
             shifted: SlotFields<Element>, difference: SlotFields<Element>) {
        let rows = patches.rows, columns = patches.columns, objectColumns = patches.objectColumns
        if part < parts.object {
            let strip = PositionBatches.rows(part, of: parts.object, length: patches.objectRows)
            for slot in 0..<slots {
                let rowOf = patches.rowPointer(slot: slot), columnOf = patches.columnPointer(slot: slot)
                for r in 0..<rows where strip.contains(rowOf[r]) {
                    let rowStart = rowOf[r] * objectColumns
                    let (sr, si) = shifted.row(slot, r, columns), (fr, fi) = difference.row(slot, r, columns), step = difference.step
                    let gr = objectRe.pointer + rowStart, gi = objectIm.pointer + rowStart, w = probeIntensity.pointer + rowStart
                    for c in 0..<columns {
                        let j = columnOf[c], k = c * step, s0 = sr[k], s1 = si[k], f0 = fr[k], f1 = fi[k]
                        gr[j] += s0 * f0 + s1 * f1; gi[j] += s0 * f1 - s1 * f0
                        w[j] += s0 * s0 + s1 * s1
                    }
                }
            }
        } else {
            let strip = PositionBatches.rows(part - parts.object, of: parts.probe, length: rows)
            for slot in 0..<slots {
                let rowOf = patches.rowPointer(slot: slot), columnOf = patches.columnPointer(slot: slot)
                for r in strip {
                    let rowStart = rowOf[r] * objectColumns
                    let (fr, fi) = difference.row(slot, r, columns), step = difference.step
                    let or = object.re.pointer + rowStart, oi = object.im.pointer + rowStart
                    let gr = probeRe.pointer + r * columns, gi = probeIm.pointer + r * columns
                    let w = objectIntensity.pointer + r * columns
                    for c in 0..<columns {
                        let j = columnOf[c], k = c * step, o0 = or[j], o1 = oi[j], f0 = fr[k], f1 = fi[k]
                        gr[c] += o0 * f0 + o1 * f1; gi[c] += o0 * f1 - o1 * f0
                        w[c] += o0 * o0 + o1 * o1
                    }
                }
            }
        }
    }
}

/// The sums of the engines with several layers, and what every position of a batch adds to them. A layer is a slice, with an object
/// plane of its own, or a probe state, all of which add to the one plane in the order of the states.
struct LayeredSums: Sendable {
    let layers: Int, planes: Int, probes: Int, count: Int, planeCount: Int
    let batches: PositionBatches, patches: PatchIndices
    private let stride: Int
    /// The object gradient and probe intensity of every plane, the gradient of every probe and the object intensity.
    let objectRe: OwnedBuffer<Double>, objectIm: OwnedBuffer<Double>, weight: OwnedBuffer<Double>
    let probeRe: OwnedBuffer<Double>, probeIm: OwnedBuffer<Double>, objectIntensity: OwnedBuffer<Double>
    private let terms: OwnedBuffer<Double>, scratch: OwnedBuffer<Double>, scratchCount: Int, error: OwnedBuffer<Double>

    init(positions: Int, layers: Int, planes: Int, probes: Int, rows: Int, columns: Int, objectRows: Int, objectColumns: Int, scratch: Bool) {
        self.layers = layers; self.planes = planes; self.probes = probes
        count = rows * columns; planeCount = objectRows * objectColumns; stride = PositionBatches.stride(count)
        let grids = Terms.grids(layers: layers, probes: probes)
        batches = PositionBatches(count: positions, bytesPerPosition: Self.bytesPerPosition(layers: layers, probes: probes, count: count))
        patches = PatchIndices(slots: batches.size, rows: rows, columns: columns, objectRows: objectRows, objectColumns: objectColumns)
        objectRe = .init(planes * planeCount); objectIm = .init(planes * planeCount); weight = .init(planes * planeCount)
        probeRe = .init(probes * count); probeIm = .init(probes * count); objectIntensity = .init(count)
        terms = .init(batches.size * grids * stride); error = .init(1)
        scratchCount = scratch ? 4 * count : 0; self.scratch = .init(scratchCount * batches.workers)
    }
    /// The terms of one position and a transform's scratch, for grids of `count` pixels.
    static func bytesPerPosition(layers: Int, probes: Int, count: Int) -> Int {
        (Terms.grids(layers: layers, probes: probes) + 4) * count * MemoryLayout<Double>.stride
    }
    /// The bytes of the buffers of a batch.
    var batchBytes: Int { (terms.count + scratch.count) * MemoryLayout<Double>.stride }
    func free() {
        for b in [objectRe, objectIm, weight, probeRe, probeIm, objectIntensity, terms, scratch, error] { b.free() }
        patches.free()
    }

    /// What one position adds, each a grid of the probe's size: to its layers' object planes, to the probes, to the object intensity
    /// and to the error.
    struct Terms {
        fileprivate let base: UnsafeMutablePointer<Double>, stride: Int, layers: Int, probes: Int
        /// The transform's scratch of the worker.
        let scratch: UnsafeMutablePointer<Double>
        fileprivate static func grids(layers: Int, probes: Int) -> Int { 3 * layers + 2 * probes + 2 }
        func objectRe(_ layer: Int) -> UnsafeMutablePointer<Double> { base + 3 * layer * stride }
        func objectIm(_ layer: Int) -> UnsafeMutablePointer<Double> { base + (3 * layer + 1) * stride }
        func weight(_ layer: Int) -> UnsafeMutablePointer<Double> { base + (3 * layer + 2) * stride }
        func probeRe(_ probe: Int) -> UnsafeMutablePointer<Double> { base + (3 * layers + 2 * probe) * stride }
        func probeIm(_ probe: Int) -> UnsafeMutablePointer<Double> { base + (3 * layers + 2 * probe + 1) * stride }
        var objectIntensity: UnsafeMutablePointer<Double> { base + (3 * layers + 2 * probes) * stride }
        var error: UnsafeMutablePointer<Double> { base + (3 * layers + 2 * probes + 1) * stride }
    }
    private func terms(slot: Int, worker: Int) -> Terms {
        Terms(base: terms.pointer + slot * Terms.grids(layers: layers, probes: probes) * stride, stride: stride, layers: layers,
              probes: probes, scratch: scratch.pointer + worker * scratchCount)
    }

    /// One iteration: `transform` sets the patch of `slot` and fills its terms for every position, from the object's samples; the terms
    /// are added up in scan order. Returns the summed error.
    func iterate(object: ([Double], [Double]), check: () throws -> Void,
                 transform: @Sendable (_ position: Int, _ slot: Int, _ terms: Terms, _ objectRe: UnsafePointer<Double>,
                                       _ objectIm: UnsafePointer<Double>) -> Void) throws -> Double {
        for b in [objectRe, objectIm, weight, probeRe, probeIm, objectIntensity, error] { b.zero() }
        let objectParts = batches.parts(of: patches.objectRows), probeParts = batches.parts(of: patches.rows)
        try batches.run(check: check, transform: { position, slot, worker in
            object.0.withUnsafeBufferPointer { re in object.1.withUnsafeBufferPointer { im in
                transform(position, slot, terms(slot: slot, worker: worker), re.baseAddress!, im.baseAddress!)
            } }
        }, parts: objectParts + probeParts + 1, add: { batch, part in
            if part < objectParts {
                let strip = PositionBatches.rows(part, of: objectParts, length: patches.objectRows)
                for slot in 0..<batch.count { addToObject(slot: slot, strip: strip) }
            } else if part < objectParts + probeParts {
                let strip = PositionBatches.rows(part - objectParts, of: probeParts, length: patches.rows)
                for slot in 0..<batch.count { addToProbes(slot: slot, strip: strip) }
            } else {      // one running sum over every pixel, as the loop over the positions has it
                var sum = error.pointer[0]
                for slot in 0..<batch.count {
                    let term = terms(slot: slot, worker: 0).error
                    for k in 0..<count { sum += term[k] }
                }
                error.pointer[0] = sum
            }
        })
        return error.pointer[0]
    }

    private func addToObject(slot: Int, strip: Range<Int>) {
        let term = terms(slot: slot, worker: 0), rowOf = patches.rowPointer(slot: slot), columnOf = patches.columnPointer(slot: slot)
        for layer in 0..<layers {
            let first = planes == 1 ? 0 : layer * planeCount
            for r in 0..<patches.rows where strip.contains(rowOf[r]) {
                let base = r * patches.columns, rowStart = first + rowOf[r] * patches.objectColumns
                let tr = term.objectRe(layer) + base, ti = term.objectIm(layer) + base, tw = term.weight(layer) + base
                let gr = objectRe.pointer + rowStart, gi = objectIm.pointer + rowStart, w = weight.pointer + rowStart
                for c in 0..<patches.columns { let j = columnOf[c]; gr[j] += tr[c]; gi[j] += ti[c]; w[j] += tw[c] }
            }
        }
    }

    private func addToProbes(slot: Int, strip: Range<Int>) {
        let term = terms(slot: slot, worker: 0), pixels = strip.lowerBound * patches.columns ..< strip.upperBound * patches.columns
        for probe in 0..<probes {
            let tr = term.probeRe(probe), ti = term.probeIm(probe), gr = probeRe.pointer + probe * count, gi = probeIm.pointer + probe * count
            for k in pixels { gr[k] += tr[k]; gi[k] += ti[k] }
        }
        let intensity = term.objectIntensity, sum = objectIntensity.pointer
        for k in pixels { sum[k] += intensity[k] }
    }
}
