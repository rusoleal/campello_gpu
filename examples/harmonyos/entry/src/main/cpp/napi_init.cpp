#include <napi/native_api.h>
#include <hilog/log.h>

#include <algorithm>
#include <string>

#include "renderer.hpp"
#include "vulkan_report.hpp"

// The functions declared in types/libtriangle/index.d.ts.
namespace {

Renderer &renderer() {
    static Renderer instance;
    return instance;
}

napi_value toJs(napi_env env, const std::string &text) {
    napi_value value = nullptr;
    napi_create_string_utf8(env, text.c_str(), text.size(), &value);
    return value;
}

// Both arguments of a (number, number) call.
bool twoNumbers(napi_env env, napi_callback_info info, double out[2]) {
    size_t count = 2;
    napi_value args[2] = {};
    napi_get_cb_info(env, info, &count, args, nullptr, nullptr);
    return count == 2 && napi_get_value_double(env, args[0], &out[0]) == napi_ok &&
           napi_get_value_double(env, args[1], &out[1]) == napi_ok;
}

napi_value surfaceCreated(napi_env env, napi_callback_info info) {
    size_t count = 1;
    napi_value arg = nullptr;
    napi_get_cb_info(env, info, &count, &arg, nullptr, nullptr);
    uint64_t surfaceId = 0;
    bool lossless = false;
    if (count == 1 && napi_get_value_bigint_uint64(env, arg, &surfaceId, &lossless) == napi_ok)
        renderer().start(surfaceId);
    return nullptr;
}

napi_value surfaceChanged(napi_env env, napi_callback_info info) {
    double size[2];
    if (twoNumbers(env, info, size))
        renderer().resize(static_cast<uint32_t>(std::max(0.0, size[0])), static_cast<uint32_t>(std::max(0.0, size[1])));
    return nullptr;
}

napi_value surfaceDestroyed(napi_env, napi_callback_info) {
    renderer().stop();
    return nullptr;
}

napi_value touch(napi_env env, napi_callback_info info) {
    double point[2];
    if (twoNumbers(env, info, point)) renderer().touch(static_cast<float>(point[0]), static_cast<float>(point[1]));
    return nullptr;
}

napi_value getStatus(napi_env env, napi_callback_info) { return toJs(env, renderer().status()); }

napi_value getReport(napi_env env, napi_callback_info) {
    const std::string report = vulkanReport();
    // Line by line: hilog cuts long messages.
    for (size_t at = 0; at < report.size();) {
        const size_t end = std::min(report.find('\n', at), report.size());
        OH_LOG_Print(LOG_APP, LOG_INFO, 0, "campello_triangle", "%{public}s", report.substr(at, end - at).c_str());
        at = end + 1;
    }
    return toJs(env, report);
}

napi_value init(napi_env env, napi_value exports) {
    const napi_property_descriptor functions[] = {
        {"surfaceCreated", nullptr, surfaceCreated, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"surfaceChanged", nullptr, surfaceChanged, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"surfaceDestroyed", nullptr, surfaceDestroyed, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"touch", nullptr, touch, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"getStatus", nullptr, getStatus, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"getReport", nullptr, getReport, nullptr, nullptr, nullptr, napi_default, nullptr},
    };
    napi_define_properties(env, exports, sizeof(functions) / sizeof(functions[0]), functions);
    return exports;
}

napi_module triangleModule = {
    .nm_version       = 1,
    .nm_flags         = 0,
    .nm_filename      = nullptr,
    .nm_register_func = init,
    .nm_modname       = "triangle",
    .nm_priv          = nullptr,
    .reserved         = {nullptr},
};

} // namespace

extern "C" __attribute__((constructor)) void registerTriangleModule() { napi_module_register(&triangleModule); }
