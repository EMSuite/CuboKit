//
//  UsableMetalDevice.swift
//  The Metal device the kit's passes run on, or the reason they cannot: one answer for every module.
//

import Metal

package enum UsableMetalDevice {
    /// The machine's device. Found in an instant: no kernel is compiled for it.
    package static let shared: Result<any MTLDevice, CuboVirtualError> = {
        let device = MTLCreateSystemDefaultDevice()
        #if targetEnvironment(simulator)
        // The Simulator's device reports an older family than it can do: CuboVirtual's passes run there. CuboPtycho refuses it itself.
        return check(device, supports: { _ in true })
        #else
        return check(device, supports: { family in device?.supportsFamily(family) ?? false })
        #endif
    }()

    /// The passes use `dispatchThreads` with a grid that is not a multiple of the threadgroup, which Apple's Metal Feature Set Tables
    /// list ("nonuniform threadgroup size") from the family Apple4 (A11). iPadOS 18 also runs on the A10, an Apple3. Mac2 takes in the
    /// Intel Macs of macOS 15, which the current tables no longer list.
    static func check<Device>(_ device: Device?, supports: (MTLGPUFamily) -> Bool) -> Result<Device, CuboVirtualError> {
        guard let device else { return .failure(.noMetalDevice) }
        guard supports(.apple4) || supports(.mac2) else {
            return .failure(.metal("the GPU is older than the kit's kernels need (Apple family 4, the A11, or Mac family 2)"))
        }
        return .success(device)
    }
}
