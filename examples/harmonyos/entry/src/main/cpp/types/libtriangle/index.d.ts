/** The XComponent's surface exists: start rendering to it. */
export const surfaceCreated: (surfaceId: bigint) => void;
/** The surface's size in physical pixels, first and after each change. */
export const surfaceChanged: (width: number, height: number) => void;
/** Stops rendering; returns once the surface is no longer used. */
export const surfaceDestroyed: () => void;
/** Moves the triangle to this point, in physical pixels of the surface. */
export const touch: (x: number, y: number) => void;
/** One line about the running app: size, frame rate, last error. */
export const getStatus: () => string;
/** The device's Vulkan driver: versions, limits, extensions. */
export const getReport: () => string;
