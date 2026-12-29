//
//  CheckedArithmetic.swift
//  Sizes and indices that come from a caller: arithmetic that answers nil where Swift's own would trap.
//

/// `a * b` for two sizes, or nil when either is negative or the product does not fit an `Int`.
package func checkedProduct(_ a: Int, _ b: Int) -> Int? {
    guard a >= 0, b >= 0 else { return nil }
    let (product, overflow) = a.multipliedReportingOverflow(by: b)
    return overflow ? nil : product
}

/// Whether `count` values fill a `rows x columns` map (false for a negative extent or a product that does not fit an `Int`).
package func fills(_ count: Int, rows: Int, columns: Int) -> Bool { checkedProduct(rows, columns) == count }

/// The whole number `value`, or nil when it is not finite or does not fit an `Int` (where `Int(_:)` traps).
package func checkedInt(_ value: Double) -> Int? { Int(exactly: value) }

/// The element count of a `rows x columns` map a call is about to allocate. Throws `CuboError.invalidShape` unless both extents are
/// positive and their product fits an `Int`, and ``MemoryCapExceeded`` for a map larger than `cap` (half the physical memory),
/// so a slip in a size is refused before the memory is asked for.
package func checkedMapCount(_ what: String, rows: Int, columns: Int, elementBytes: Int,
                             cap: Int = MemoryCapExceeded.defaultCap()) throws -> Int {
    guard rows > 0, columns > 0, let count = checkedProduct(rows, columns) else { throw CuboError.invalidShape([rows, columns]) }
    try MemoryCapExceeded.check("\(what) of \(rows) x \(columns)", count: count, elementBytes: elementBytes, cap: cap)
    return count
}
