@testable import CuboVirtual
import Metal
import Testing

/// Which GPUs the kit's kernels are given to (CuboKit#141).
struct UsableMetalDeviceTests {
    static func answer(_ device: String?, _ families: Set<MTLGPUFamily>) -> Result<String, CuboVirtualError> {
        UsableMetalDevice.check(device, supports: { families.contains($0) })
    }

    @Test func aGPUOlderThanAppleFamily4IsRefused() throws {
        // the A10 of the 7th-generation iPad, which iPadOS 18 runs on
        let old = Self.answer("A10", [.apple1, .apple2, .apple3, .common1, .common2])
        guard case .failure(.metal(let why)) = old else { Issue.record("\(old)"); return }
        #expect(why.contains("A11"))
    }

    @Test func theOthersAreTaken() {
        #expect(Self.answer("A11", [.apple1, .apple2, .apple3, .apple4, .common1, .common2]) == .success("A11"))
        #expect(Self.answer("Mac", [.mac2, .common1, .common2, .common3]) == .success("Mac"))
        #expect(Self.answer(nil, [.apple4, .mac2]) == .failure(.noMetalDevice))
    }

    /// Every Mac of macOS 15 qualifies, GitHub's virtual ones too, and the Simulator's device is not asked. Without this the Metal tests,
    /// which run where `metalIsAvailable` is true, could be skipped without a word.
    #if os(macOS) || os(Linux) || targetEnvironment(simulator)
    @Test func aMacsDeviceIsNeverRefused() {
        #expect(VirtualDiffraction.metalIsAvailable == (MTLCreateSystemDefaultDevice() != nil))
    }
    #endif
}
