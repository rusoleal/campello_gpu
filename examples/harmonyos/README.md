# HarmonyOS triangle

A spinning triangle drawn with campello_gpu on HarmonyOS 5.0 (API 12) or later. It follows your finger, and shows the driver's Vulkan version and extensions on screen and in the log (tag `campello_triangle`).

The HarmonyOS emulator has no Vulkan: this needs a real device.

## What to check on a device

- The triangle spins smoothly, with red, green and blue corners.
- It follows a finger, with no offset.
- After rotating the screen it isn't stretched, and "surface" and "drawing" show the same size.
- It is still there after going to the home screen and back.
- There is no `ERROR` line at the top.

## Build

CI builds an unsigned package on every change: the `harmonyos-triangle` artifact of the "HarmonyOS example" workflow.

Locally, open this folder in DevEco Studio, or use Huawei's command line tools:

```sh
ohpm install --all
hvigorw assembleHap --mode module -p product=default -p buildMode=debug --no-daemon
```

The package is `entry/build/default/outputs/default/entry-default-unsigned.hap`. Devices only install signed packages: sign it with a debug certificate and profile from AppGallery Connect, or let DevEco Studio sign automatically. Don't commit signing files.

## Layout

- `entry/src/main/ets`: the ArkTS page, an `XComponent` whose surface goes to the native code.
- `entry/src/main/cpp/renderer.cpp`: the campello_gpu part, on its own thread, paced by `OH_NativeVSync`.
- `entry/src/main/cpp/shaders`: GLSL sources; `compile.sh` regenerates the SPIR-V headers.
