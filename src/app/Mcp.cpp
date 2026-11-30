// ara-engine: MCP control surface — JSON-RPC 2.0 over stdio, one message per line
//
// Protocol rules that matter for this file:
//   * stdout carries JSON-RPC frames and nothing else (the log goes to stderr);
//   * a malformed message gets an error response and the server keeps running;
//   * tools are the same path the game takes (steps the real offscreen frame,
//     captures through the same readback + PNG writer), never a debug side door.

#include "app/Mcp.h"

#include "app/Application.h"
#include "app/Json.h"
#include "core/Log.h"
#include "core/Signals.h"

#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <poll.h>
#include <unistd.h>

namespace {

using ara::json::Value;

// Newest first: initialize echoes the client's version when supported, and
// falls back to the newest one otherwise.
constexpr const char *kProtocolVersions[] = {"2025-06-18", "2025-03-26", "2024-11-05"};

constexpr i64 kMaxFramesPerCall = 1'000'000;
constexpr i64 kDefaultRunTimeoutMs = 10'000;
constexpr i64 kMaxRunTimeoutMs = 3'600'000;

// Longest JSON-RPC line the server buffers: one message must fit in 1 MiB.
// Without a cap a client that streams bytes with no '\n' grows the line buffer
// without bound (minutes of CPU, hundreds of MB of RSS). Past the cap the line
// is answered with -32700, its remaining bytes are dropped up to the next '\n',
// and the server keeps serving.
constexpr std::size_t kMaxLineBytes = std::size_t{1} << 20; // 1 MiB

std::string formatDouble(f64 value, int decimals) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.*f", decimals, value);
    return buffer;
}

Value makeNumber(u64 value) { return Value::makeNumber(std::to_string(value)); }
Value makeNumber(i64 value) { return Value::makeNumber(std::to_string(value)); }

std::string errorResponse(const Value *id, int code, const std::string &message) {
    Value response = Value::makeObject();
    response.object.emplace_back("jsonrpc", Value::makeString("2.0"));
    response.object.emplace_back("id", id != nullptr ? *id : Value::makeNull());
    Value error = Value::makeObject();
    error.object.emplace_back("code", makeNumber(static_cast<i64>(code)));
    error.object.emplace_back("message", Value::makeString(message));
    response.object.emplace_back("error", std::move(error));
    return ara::json::dump(response);
}

std::string successResponse(const Value &id, Value result) {
    Value response = Value::makeObject();
    response.object.emplace_back("jsonrpc", Value::makeString("2.0"));
    response.object.emplace_back("id", id);
    response.object.emplace_back("result", std::move(result));
    return ara::json::dump(response);
}

// What every tools/call returns: one text content block with compact JSON.
Value toolResult(bool isError, std::string text) {
    Value content = Value::makeObject();
    content.object.emplace_back("type", Value::makeString("text"));
    content.object.emplace_back("text", Value::makeString(std::move(text)));

    Value contentList = Value::makeArray();
    contentList.array.push_back(std::move(content));

    Value result = Value::makeObject();
    result.object.emplace_back("content", std::move(contentList));
    result.object.emplace_back("isError", Value::makeBool(isError));
    return result;
}

std::string errorPayload(const std::string &message) {
    Value payload = Value::makeObject();
    payload.object.emplace_back("error", Value::makeString(message));
    return ara::json::dump(payload);
}

Value toolSchema(const char *name, const char *description, Value properties, Value required) {
    Value schema = Value::makeObject();
    schema.object.emplace_back("type", Value::makeString("object"));
    schema.object.emplace_back("properties", std::move(properties));
    if (!required.array.empty()) {
        schema.object.emplace_back("required", std::move(required));
    }

    Value tool = Value::makeObject();
    tool.object.emplace_back("name", Value::makeString(name));
    tool.object.emplace_back("description", Value::makeString(description));
    tool.object.emplace_back("inputSchema", std::move(schema));
    return tool;
}

Value requiredList(std::initializer_list<const char *> names) {
    Value list = Value::makeArray();
    for (const char *name : names) {
        list.array.push_back(Value::makeString(name));
    }
    return list;
}

// `camera` as both state.get and camera.set report it: metres and degrees, so an
// agent reads and writes the same numbers.
Value cameraJson(const ara::Camera &camera) {
    Value position = Value::makeArray();
    position.array.push_back(Value::makeNumber(formatDouble(camera.position.x, 4)));
    position.array.push_back(Value::makeNumber(formatDouble(camera.position.y, 4)));
    position.array.push_back(Value::makeNumber(formatDouble(camera.position.z, 4)));

    Value object = Value::makeObject();
    object.object.emplace_back("pos", std::move(position));
    object.object.emplace_back("yaw", Value::makeNumber(formatDouble(camera.yaw, 3)));
    object.object.emplace_back("pitch", Value::makeNumber(formatDouble(camera.pitch, 3)));
    return object;
}

// Reads a 3-element array of finite numbers into `out` (after the f32 cast, so a
// double that overflows f32 is rejected too). Returns false on a bad shape.
bool readVec3(const Value &value, Vec3 &out) {
    if (!value.isArray() || value.array.size() != 3) {
        return false;
    }
    f32 components[3] = {0.0f, 0.0f, 0.0f};
    for (std::size_t i = 0; i < 3; ++i) {
        f64 raw = 0.0;
        if (!value.array[i].asDouble(raw) || !std::isfinite(raw)) {
            return false;
        }
        components[i] = static_cast<f32>(raw);
        if (!std::isfinite(components[i])) {
            return false; // finite as f64 but out of f32 range
        }
    }
    out = Vec3{components[0], components[1], components[2]};
    return true;
}

Value toolsList() {
    Value tools = Value::makeArray();

    Value empty = Value::makeObject();
    tools.array.push_back(toolSchema("state.get",
                                     "Frame counter, simulated and wall time, fps, extent, "
                                     "capture state, camera and world stats.",
                                     empty, requiredList({})));

    Value cameraSetProperties = Value::makeObject();
    Value posProperty = Value::makeObject();
    posProperty.object.emplace_back("type", Value::makeString("array"));
    Value posItem = Value::makeObject();
    posItem.object.emplace_back("type", Value::makeString("number"));
    posProperty.object.emplace_back("items", std::move(posItem));
    posProperty.object.emplace_back("minItems", makeNumber(static_cast<i64>(3)));
    posProperty.object.emplace_back("maxItems", makeNumber(static_cast<i64>(3)));
    cameraSetProperties.object.emplace_back("pos", std::move(posProperty));
    Value yawProperty = Value::makeObject();
    yawProperty.object.emplace_back("type", Value::makeString("number"));
    yawProperty.object.emplace_back("description",
                                    Value::makeString("degrees around +Y; 0 looks down -Z"));
    cameraSetProperties.object.emplace_back("yaw", std::move(yawProperty));
    Value pitchProperty = Value::makeObject();
    pitchProperty.object.emplace_back("type", Value::makeString("number"));
    pitchProperty.object.emplace_back(
        "description", Value::makeString("degrees around +X, positive looks up (clamped to 89)"));
    cameraSetProperties.object.emplace_back("pitch", std::move(pitchProperty));
    tools.array.push_back(
        toolSchema("camera.set",
                   "Place the camera immediately (metres, degrees). Deterministic: this is how "
                   "an agent frames a golden capture.",
                   std::move(cameraSetProperties), requiredList({"pos", "yaw", "pitch"})));

    const auto makeVec3Property = [] {
        Value property = Value::makeObject();
        property.object.emplace_back("type", Value::makeString("array"));
        Value item = Value::makeObject();
        item.object.emplace_back("type", Value::makeString("number"));
        property.object.emplace_back("items", std::move(item));
        property.object.emplace_back("minItems", makeNumber(static_cast<i64>(3)));
        property.object.emplace_back("maxItems", makeNumber(static_cast<i64>(3)));
        return property;
    };
    Value vec3Property = makeVec3Property();

    Value raycastProperties = Value::makeObject();
    raycastProperties.object.emplace_back("origin", vec3Property);
    Value dirProperty = vec3Property;
    dirProperty.object.emplace_back("description",
                                    Value::makeString("direction; any non-zero length, normalised "
                                                      "internally"));
    raycastProperties.object.emplace_back("dir", std::move(dirProperty));
    Value maxDistanceProperty = Value::makeObject();
    maxDistanceProperty.object.emplace_back("type", Value::makeString("number"));
    maxDistanceProperty.object.emplace_back(
        "description", Value::makeString("metres; defaults to 1000 (the camera far plane)"));
    raycastProperties.object.emplace_back("max_distance", std::move(maxDistanceProperty));
    tools.array.push_back(toolSchema(
        "raycast",
        "CPU voxel raycast over the resident world: the oracle the GPU visibility pass is "
        "checked against.",
        std::move(raycastProperties), requiredList({"origin", "dir"})));

    Value gbufferProperties = Value::makeObject();
    Value xProperty = Value::makeObject();
    xProperty.object.emplace_back("type", Value::makeString("integer"));
    xProperty.object.emplace_back("minimum", makeNumber(static_cast<i64>(0)));
    gbufferProperties.object.emplace_back("x", std::move(xProperty));
    Value yProperty = Value::makeObject();
    yProperty.object.emplace_back("type", Value::makeString("integer"));
    yProperty.object.emplace_back("minimum", makeNumber(static_cast<i64>(0)));
    gbufferProperties.object.emplace_back("y", std::move(yProperty));
    tools.array.push_back(toolSchema(
        "gbuffer.sample",
        "Reads one texel of the last frame's G-buffer (hit, distance, depth, material, face, "
        "normal). This is the only tool that reads the frame back outside capture.",
        std::move(gbufferProperties), requiredList({"x", "y"})));

    Value runProperties = Value::makeObject();
    Value nProperty = Value::makeObject();
    nProperty.object.emplace_back("type", Value::makeString("integer"));
    nProperty.object.emplace_back("minimum", makeNumber(static_cast<i64>(1)));
    nProperty.object.emplace_back("maximum", makeNumber(kMaxFramesPerCall));
    runProperties.object.emplace_back("n", std::move(nProperty));
    Value timeoutProperty = Value::makeObject();
    timeoutProperty.object.emplace_back("type", Value::makeString("integer"));
    timeoutProperty.object.emplace_back("minimum", makeNumber(static_cast<i64>(1)));
    timeoutProperty.object.emplace_back("maximum", makeNumber(kMaxRunTimeoutMs));
    timeoutProperty.object.emplace_back("default", makeNumber(kDefaultRunTimeoutMs));
    runProperties.object.emplace_back("timeout_ms", std::move(timeoutProperty));
    tools.array.push_back(toolSchema("run.frames", "Advance the headless loop by n frames.",
                                     std::move(runProperties), requiredList({"n"})));

    Value captureProperties = Value::makeObject();
    Value pathProperty = Value::makeObject();
    pathProperty.object.emplace_back("type", Value::makeString("string"));
    captureProperties.object.emplace_back("path", std::move(pathProperty));
    tools.array.push_back(toolSchema("capture", "Write the current output image as a PNG.",
                                     std::move(captureProperties), requiredList({"path"})));

    Value quitProperties = Value::makeObject();
    tools.array.push_back(toolSchema("quit", "Shut the server down cleanly (same path as SIGTERM).",
                                     std::move(quitProperties), requiredList({})));

    Value result = Value::makeObject();
    result.object.emplace_back("tools", std::move(tools));
    return result;
}

class Session {
  public:
    explicit Session(Application &app) : m_app(app) {}

    // One parsed JSON-RPC message → one response line (empty for notifications).
    std::string handleMessage(const Value &message);

    [[nodiscard]] bool quitRequested() const { return m_quit; }
    [[nodiscard]] bool fatal() const { return m_fatal; }
    [[nodiscard]] ErrorCode fatalCode() const { return m_fatalCode; }

  private:
    std::string handleRequest(const Value &id, const std::string &method, const Value *params);
    std::string callTool(const Value &id, const Value *params);
    std::string toolStateGet(const Value &id);
    std::string toolCameraSet(const Value &id, const Value &arguments);
    std::string toolRaycast(const Value &id, const Value &arguments);
    std::string toolGbufferSample(const Value &id, const Value &arguments);
    std::string toolRunFrames(const Value &id, const Value &arguments);
    std::string toolCapture(const Value &id, const Value &arguments);
    std::string toolQuit(const Value &id);
    void markFatal(ErrorCode code) {
        m_fatal = true;
        m_fatalCode = code;
    }

    Application &m_app;
    bool m_quit = false;
    bool m_fatal = false;
    ErrorCode m_fatalCode = ErrorCode::Success;
};

std::string Session::handleMessage(const Value &message) {
    const Value *id = message.find("id");

    const Value *version = message.find("jsonrpc");
    if (!message.isObject() || version == nullptr || !version->isString() ||
        version->text != "2.0") {
        return errorResponse(id, -32600, "invalid JSON-RPC request");
    }

    const Value *methodValue = message.find("method");
    if (methodValue == nullptr || !methodValue->isString()) {
        return errorResponse(id, -32600, "invalid JSON-RPC request: missing method");
    }

    // No id: a notification (notifications/initialized and friends). It never
    // gets a response, including the unknown ones.
    if (id == nullptr) {
        return {};
    }

    return handleRequest(*id, methodValue->text, message.find("params"));
}

std::string Session::handleRequest(const Value &id, const std::string &method,
                                   const Value *params) {
    if (method == "initialize") {
        std::string protocolVersion = kProtocolVersions[0];
        if (params != nullptr) {
            if (const Value *requested = params->find("protocolVersion");
                requested != nullptr && requested->isString()) {
                for (const char *supported : kProtocolVersions) {
                    if (requested->text == supported) {
                        protocolVersion = supported;
                        break;
                    }
                }
            }
        }

        Value serverInfo = Value::makeObject();
        serverInfo.object.emplace_back("name", Value::makeString("ara"));
        serverInfo.object.emplace_back("version", Value::makeString("0.1.0"));

        Value toolsCapability = Value::makeObject();
        Value capabilities = Value::makeObject();
        capabilities.object.emplace_back("tools", std::move(toolsCapability));

        Value result = Value::makeObject();
        result.object.emplace_back("protocolVersion", Value::makeString(protocolVersion));
        result.object.emplace_back("capabilities", std::move(capabilities));
        result.object.emplace_back("serverInfo", std::move(serverInfo));
        return successResponse(id, std::move(result));
    }

    if (method == "ping") {
        return successResponse(id, Value::makeObject());
    }

    if (method == "tools/list") {
        return successResponse(id, toolsList());
    }

    if (method == "tools/call") {
        return callTool(id, params);
    }

    return errorResponse(&id, -32601, "method not found: " + method);
}

std::string Session::callTool(const Value &id, const Value *params) {
    if (params == nullptr || !params->isObject()) {
        return errorResponse(&id, -32602, "tools/call expects an object with name/arguments");
    }
    const Value *name = params->find("name");
    if (name == nullptr || !name->isString()) {
        return errorResponse(&id, -32602, "tools/call needs a tool name");
    }
    const Value *arguments = params->find("arguments");
    if (arguments != nullptr && !arguments->isObject()) {
        return errorResponse(&id, -32602, "tool arguments must be an object");
    }
    const Value emptyArguments = Value::makeObject();
    const Value &args = arguments != nullptr ? *arguments : emptyArguments;

    if (name->text == "state.get") {
        return toolStateGet(id);
    }
    if (name->text == "camera.set") {
        return toolCameraSet(id, args);
    }
    if (name->text == "raycast") {
        return toolRaycast(id, args);
    }
    if (name->text == "gbuffer.sample") {
        return toolGbufferSample(id, args);
    }
    if (name->text == "run.frames") {
        return toolRunFrames(id, args);
    }
    if (name->text == "capture") {
        return toolCapture(id, args);
    }
    if (name->text == "quit") {
        return toolQuit(id);
    }
    return errorResponse(&id, -32602, "unknown tool '" + name->text + "'");
}

std::string Session::toolStateGet(const Value &id) {
    const u64 frames = m_app.frameCount();
    const f64 wall = m_app.wallTimeSeconds();
    const f64 fps = wall > 0.0 ? static_cast<f64>(frames) / wall : 0.0;
    const VkExtent2D extent = m_app.outputExtent();

    Value size = Value::makeObject();
    size.object.emplace_back("width", makeNumber(static_cast<u64>(extent.width)));
    size.object.emplace_back("height", makeNumber(static_cast<u64>(extent.height)));

    Value world = Value::makeObject();
    world.object.emplace_back("bricks_allocated",
                              makeNumber(static_cast<u64>(m_app.worldBricksAllocated())));
    world.object.emplace_back("capacity_pages",
                              makeNumber(static_cast<u64>(m_app.worldCapacityPages())));
    world.object.emplace_back("capacity_bricks",
                              makeNumber(static_cast<u64>(m_app.worldBrickCapacity())));
    world.object.emplace_back("pages_resident",
                              makeNumber(static_cast<u64>(m_app.worldPagesResident())));
    world.object.emplace_back("seed", makeNumber(static_cast<u64>(m_app.worldSeed())));
    world.object.emplace_back("radius_bricks",
                              makeNumber(static_cast<i64>(m_app.worldRadiusBricks())));
    char worldHashText[17];
    std::snprintf(worldHashText, sizeof worldHashText, "%016llx",
                  static_cast<unsigned long long>(m_app.worldHash()));
    world.object.emplace_back("world_hash", Value::makeString(worldHashText));
    const ara::TerrainBounds &bounds = m_app.worldBounds();
    Value boundsObject = Value::makeObject();
    Value minBrick = Value::makeArray();
    Value maxBrick = Value::makeArray();
    const IVec3 minValues = bounds.minBrick;
    const IVec3 maxValues = bounds.maxBrick;
    minBrick.array.push_back(makeNumber(static_cast<i64>(minValues.x)));
    minBrick.array.push_back(makeNumber(static_cast<i64>(minValues.y)));
    minBrick.array.push_back(makeNumber(static_cast<i64>(minValues.z)));
    maxBrick.array.push_back(makeNumber(static_cast<i64>(maxValues.x)));
    maxBrick.array.push_back(makeNumber(static_cast<i64>(maxValues.y)));
    maxBrick.array.push_back(makeNumber(static_cast<i64>(maxValues.z)));
    boundsObject.object.emplace_back("min", std::move(minBrick));
    boundsObject.object.emplace_back("max", std::move(maxBrick));
    world.object.emplace_back("bounds", std::move(boundsObject));

    Value state = Value::makeObject();
    state.object.emplace_back("frame", makeNumber(frames));
    state.object.emplace_back("sim_time_s",
                              Value::makeNumber(formatDouble(m_app.simulatedTime(), 6)));
    state.object.emplace_back("wall_time_s", Value::makeNumber(formatDouble(wall, 6)));
    state.object.emplace_back("fps", Value::makeNumber(formatDouble(fps, 3)));
    state.object.emplace_back("mode", Value::makeString("mcp"));
    state.object.emplace_back("headless", Value::makeBool(true));
    state.object.emplace_back("validation", Value::makeBool(m_app.validationEnabled()));
    state.object.emplace_back("extent", std::move(size));
    state.object.emplace_back("capture_done", Value::makeBool(m_app.captureDone()));
    state.object.emplace_back("camera", cameraJson(m_app.camera()));
    state.object.emplace_back("world", std::move(world));

    return successResponse(id, toolResult(false, ara::json::dump(state)));
}

std::string Session::toolCameraSet(const Value &id, const Value &arguments) {
    const Value *positionValue = arguments.find("pos");
    Vec3 position{0.0f};
    if (positionValue == nullptr || !readVec3(*positionValue, position)) {
        return errorResponse(&id, -32602, "camera.set needs pos as three finite f32 numbers");
    }

    // Validate the f32 values, not just the f64 ones: a double like 1e308 is
    // finite but becomes inf when cast, which would poison the matrices and turn
    // the frame into a single flat colour with a success response.
    const Value *yawValue = arguments.find("yaw");
    f64 yawRaw = 0.0;
    if (yawValue == nullptr || !yawValue->asDouble(yawRaw) || !std::isfinite(yawRaw)) {
        return errorResponse(&id, -32602, "camera.set needs a finite yaw in degrees");
    }
    const f32 yaw = static_cast<f32>(yawRaw);
    if (!std::isfinite(yaw)) {
        return errorResponse(&id, -32602, "camera.set yaw is out of f32 range");
    }

    const Value *pitchValue = arguments.find("pitch");
    f64 pitchRaw = 0.0;
    if (pitchValue == nullptr || !pitchValue->asDouble(pitchRaw) || !std::isfinite(pitchRaw)) {
        return errorResponse(&id, -32602, "camera.set needs a finite pitch in degrees");
    }
    const f32 pitch = static_cast<f32>(pitchRaw);
    if (!std::isfinite(pitch)) {
        return errorResponse(&id, -32602, "camera.set pitch is out of f32 range");
    }

    // State is untouched until every argument passed, so a rejected call leaves
    // the camera exactly where it was.
    m_app.setCamera(position, yaw, pitch);

    return successResponse(id, toolResult(false, ara::json::dump(cameraJson(m_app.camera()))));
}

std::string Session::toolRaycast(const Value &id, const Value &arguments) {
    const Value *originValue = arguments.find("origin");
    const Value *dirValue = arguments.find("dir");
    Vec3 origin{0.0f};
    Vec3 direction{0.0f};
    if (originValue == nullptr || !readVec3(*originValue, origin)) {
        return errorResponse(&id, -32602, "raycast needs origin as three finite numbers");
    }
    if (dirValue == nullptr || !readVec3(*dirValue, direction)) {
        return errorResponse(&id, -32602, "raycast needs dir as three finite numbers");
    }
    if (!(glm::length(direction) > 1e-6f)) {
        return errorResponse(&id, -32602, "raycast dir must be non-zero");
    }

    f32 maxDistance = 1000.0f; // the camera far plane
    if (const Value *maxValue = arguments.find("max_distance"); maxValue != nullptr) {
        f64 raw = 0.0;
        if (!maxValue->asDouble(raw) || !std::isfinite(raw)) {
            return errorResponse(&id, -32602, "raycast max_distance must be a finite number");
        }
        maxDistance = static_cast<f32>(raw);
        if (!std::isfinite(maxDistance) || !(maxDistance > 0.0f)) {
            return errorResponse(&id, -32602, "raycast max_distance must be positive");
        }
    }

    const ara::RaycastHit hit = m_app.raycast(origin, direction, maxDistance);

    Value result = Value::makeObject();
    result.object.emplace_back("hit", Value::makeBool(hit.hit));
    result.object.emplace_back("t", Value::makeNumber(formatDouble(hit.t, 6)));
    Value voxel = Value::makeArray();
    voxel.array.push_back(makeNumber(static_cast<i64>(hit.voxel.x)));
    voxel.array.push_back(makeNumber(static_cast<i64>(hit.voxel.y)));
    voxel.array.push_back(makeNumber(static_cast<i64>(hit.voxel.z)));
    result.object.emplace_back("voxel", std::move(voxel));
    result.object.emplace_back("face", makeNumber(static_cast<i64>(hit.face)));
    result.object.emplace_back("material", makeNumber(static_cast<i64>(hit.material)));
    return successResponse(id, toolResult(false, ara::json::dump(result)));
}

std::string Session::toolGbufferSample(const Value &id, const Value &arguments) {
    const Value *xValue = arguments.find("x");
    const Value *yValue = arguments.find("y");
    i64 x = 0;
    i64 y = 0;
    if (xValue == nullptr || !xValue->asInt(x) || x < 0) {
        return errorResponse(&id, -32602, "gbuffer.sample needs a non-negative integer x");
    }
    if (yValue == nullptr || !yValue->asInt(y) || y < 0) {
        return errorResponse(&id, -32602, "gbuffer.sample needs a non-negative integer y");
    }
    // Range-check as i64, before narrowing to u32: (u32)4294967301 wraps to 5
    // and would silently sample the wrong texel with a success response.
    const VkExtent2D extent = m_app.gbufferExtent();
    if (x >= static_cast<i64>(extent.width) || y >= static_cast<i64>(extent.height)) {
        return errorResponse(&id, -32602, "gbuffer.sample is outside the frame extent");
    }
    if (m_app.frameCount() == 0) {
        return successResponse(
            id, toolResult(true, errorPayload("no frame rendered yet; call run.frames first")));
    }

    auto sampled = m_app.sampleGbuffer(static_cast<u32>(x), static_cast<u32>(y));
    if (!sampled) {
        return errorResponse(&id, -32602, "gbuffer.sample is outside the frame extent");
    }
    const GBufferSample &sample = *sampled;

    Value normal = Value::makeArray();
    normal.array.push_back(Value::makeNumber(formatDouble(sample.normal.x, 4)));
    normal.array.push_back(Value::makeNumber(formatDouble(sample.normal.y, 4)));
    normal.array.push_back(Value::makeNumber(formatDouble(sample.normal.z, 4)));

    Value result = Value::makeObject();
    result.object.emplace_back("hit", Value::makeBool(sample.hit));
    result.object.emplace_back("distance", Value::makeNumber(formatDouble(sample.distance, 6)));
    result.object.emplace_back("depth", Value::makeNumber(formatDouble(sample.depth, 6)));
    result.object.emplace_back("material", makeNumber(static_cast<i64>(sample.material)));
    result.object.emplace_back("face", makeNumber(static_cast<i64>(sample.face)));
    result.object.emplace_back("normal", std::move(normal));
    return successResponse(id, toolResult(false, ara::json::dump(result)));
}

std::string Session::toolRunFrames(const Value &id, const Value &arguments) {
    const Value *nValue = arguments.find("n");
    i64 count = 0;
    if (nValue == nullptr || !nValue->asInt(count)) {
        return errorResponse(&id, -32602, "run.frames needs an integer n");
    }
    if (count < 1 || count > kMaxFramesPerCall) {
        return errorResponse(&id, -32602, "run.frames n must be between 1 and 1000000");
    }

    i64 timeoutMs = kDefaultRunTimeoutMs;
    if (const Value *timeoutValue = arguments.find("timeout_ms"); timeoutValue != nullptr) {
        if (!timeoutValue->asInt(timeoutMs) || timeoutMs < 1 || timeoutMs > kMaxRunTimeoutMs) {
            return errorResponse(&id, -32602,
                                 "run.frames timeout_ms must be between 1 and 3600000");
        }
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    u64 advanced = 0;
    bool timedOut = false;

    while (advanced < static_cast<u64>(count)) {
        // The quit flag and the deadline are checked between frames, never inside
        // one: the frame path itself is unchanged.
        if (ara::g_quitRequested != 0) {
            break;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            timedOut = true;
            break;
        }
        auto stepped = m_app.stepOffscreenFrame();
        if (!stepped) {
            LOG_ERROR("run.frames failed after %llu frames: %s",
                      static_cast<unsigned long long>(advanced), errorString(stepped.error()));
            markFatal(stepped.error());
            return successResponse(id,
                                   toolResult(true, errorPayload(errorString(stepped.error()))));
        }
        ++advanced;
    }

    Value result = Value::makeObject();
    result.object.emplace_back("frame", makeNumber(m_app.frameCount()));
    result.object.emplace_back("advanced", makeNumber(advanced));
    result.object.emplace_back("timed_out", Value::makeBool(timedOut));
    return successResponse(id, toolResult(false, ara::json::dump(result)));
}

std::string Session::toolCapture(const Value &id, const Value &arguments) {
    const Value *pathValue = arguments.find("path");
    if (pathValue == nullptr || !pathValue->isString() || pathValue->text.empty()) {
        return errorResponse(&id, -32602, "capture needs a non-empty path");
    }

    if (m_app.frameCount() == 0) {
        return successResponse(
            id, toolResult(true, errorPayload("no frame rendered yet; call run.frames first")));
    }

    auto captured = m_app.captureOutputImage(pathValue->text);
    if (!captured) {
        LOG_ERROR("capture tool failed: %s", errorString(captured.error()));
        return successResponse(id, toolResult(true, errorPayload(errorString(captured.error()))));
    }

    std::error_code sizeError;
    const auto bytes = std::filesystem::file_size(pathValue->text, sizeError);
    const VkExtent2D extent = m_app.outputExtent();

    Value result = Value::makeObject();
    result.object.emplace_back("path", Value::makeString(pathValue->text));
    result.object.emplace_back("width", makeNumber(static_cast<u64>(extent.width)));
    result.object.emplace_back("height", makeNumber(static_cast<u64>(extent.height)));
    result.object.emplace_back(
        "bytes", makeNumber(sizeError ? static_cast<u64>(0) : static_cast<u64>(bytes)));
    return successResponse(id, toolResult(false, ara::json::dump(result)));
}

std::string Session::toolQuit(const Value &id) {
    m_quit = true;
    Value result = Value::makeObject();
    result.object.emplace_back("ok", Value::makeBool(true));
    return successResponse(id, toolResult(false, ara::json::dump(result)));
}

bool writeResponse(const std::string &response) {
    if (response.empty()) {
        return true;
    }
    const std::size_t written = std::fwrite(response.data(), 1, response.size(), stdout);
    if (written != response.size() || std::fputc('\n', stdout) == EOF) {
        return false;
    }
    return std::fflush(stdout) == 0;
}

void serveLine(Session &session, std::string_view line, bool &stdoutBroken, int &stdoutError) {
    if (line.empty()) {
        return; // blank keepalive lines are not messages
    }

    std::string response;
    Value message;
    std::string parseError;
    if (!ara::json::parse(line, message, parseError)) {
        response = errorResponse(nullptr, -32700, "parse error: " + parseError);
    } else {
        response = session.handleMessage(message);
    }

    if (!writeResponse(response)) {
        stdoutBroken = true;
        stdoutError = errno; // EPIPE when the client closed the pipe
    }
}

} // namespace

McpServer::McpServer(Application &app) : m_app(app) {}

Result<void> Application::runMcp() { return McpServer(*this).serve(); }

Result<void> McpServer::serve() {
    LOG_INFO("MCP server listening on stdio");

    Session session(m_app);
    std::string pending;      // bytes of the current line, consumed prefix included
    std::size_t consumed = 0; // where the current line starts in `pending`
    std::size_t scanned = 0;  // pending[0..scanned) is known to hold no '\n'
    bool discarding = false;  // an oversized line is being dropped up to its '\n'
    bool eof = false;
    bool stdoutBroken = false;
    int stdoutError = 0;

    while (!session.quitRequested() && !session.fatal() && ara::g_quitRequested == 0) {
        struct pollfd stdinPoll{};
        stdinPoll.fd = STDIN_FILENO;
        stdinPoll.events = POLLIN;

        // A 200 ms timeout is what makes SIGTERM land quickly: SA_RESTART would
        // otherwise restart a blocking read and the process would never leave.
        const int ready = ::poll(&stdinPoll, 1, 200);
        if (ready < 0) {
            if (errno == EINTR) {
                continue;
            }
            LOG_ERROR("poll(stdin) failed: %s", std::strerror(errno));
            m_app.shutdown();
            return std::unexpected(ErrorCode::InvalidArgument);
        }
        if (ready == 0) {
            continue;
        }

        char buffer[4096];
        const ssize_t got = ::read(STDIN_FILENO, buffer, sizeof(buffer));
        if (got < 0) {
            if (errno == EINTR) {
                continue;
            }
            LOG_ERROR("read(stdin) failed: %s", std::strerror(errno));
            m_app.shutdown();
            return std::unexpected(ErrorCode::InvalidArgument);
        }
        if (got == 0) {
            eof = true;
        } else {
            std::string_view chunk(buffer, static_cast<std::size_t>(got));
            if (discarding) {
                // Dropping an oversized line: skip bytes up to its '\n' without
                // buffering anything, so memory stays flat however big it is.
                const std::size_t newline = chunk.find('\n');
                if (newline == std::string_view::npos) {
                    chunk = {};
                } else {
                    discarding = false;
                    chunk.remove_prefix(newline + 1);
                }
            }
            pending.append(chunk);
        }

        // Hand over the complete lines. Each byte is scanned once (the search
        // resumes at `scanned`) and the consumed prefix is erased once per read,
        // so buffering stays amortized O(1) per byte instead of rescanning the
        // whole buffer after every read.
        std::size_t newline = 0;
        while ((newline = pending.find('\n', scanned)) != std::string::npos) {
            if (newline - consumed > kMaxLineBytes) {
                // A complete but oversized line: reject it once and drop it.
                if (!writeResponse(errorResponse(nullptr, -32700,
                                                 "parse error: line exceeds the 1 MiB limit"))) {
                    stdoutBroken = true;
                    stdoutError = errno;
                    break;
                }
                consumed = newline + 1;
                scanned = consumed;
                continue;
            }
            std::string_view line(pending.data() + consumed, newline - consumed);
            consumed = newline + 1;
            scanned = consumed;
            if (!line.empty() && line.back() == '\r') {
                line.remove_suffix(1);
            }
            serveLine(session, line, stdoutBroken, stdoutError);
            if (session.quitRequested() || session.fatal() || stdoutBroken) {
                break;
            }
        }

        if (consumed > 0) {
            pending.erase(0, consumed);
            scanned -= consumed;
            consumed = 0;
        }
        if (stdoutBroken) {
            break;
        }

        // A line already over the cap with no '\n' in sight can never complete:
        // reject it and drop the rest up to the next '\n'. Bytes that arrive
        // meanwhile are skipped above, never buffered.
        if (!discarding && pending.size() > kMaxLineBytes) {
            LOG_WARN("rejecting a JSON-RPC line longer than %zu bytes", kMaxLineBytes);
            pending.clear();
            scanned = 0;
            discarding = true;
            if (!writeResponse(
                    errorResponse(nullptr, -32700, "parse error: line exceeds the 1 MiB limit"))) {
                stdoutBroken = true;
                stdoutError = errno;
                break;
            }
        }

        if (eof) {
            // A final message without a trailing newline still counts.
            if (!pending.empty() && !discarding && !session.quitRequested()) {
                std::string_view line(pending.data(), pending.size());
                if (line.back() == '\r') {
                    line.remove_suffix(1);
                }
                serveLine(session, line, stdoutBroken, stdoutError);
                pending.clear();
            }
            break;
        }
    }

    if (session.fatal()) {
        m_app.shutdown();
        return std::unexpected(session.fatalCode());
    }
    if (stdoutBroken) {
        if (stdoutError == EPIPE) {
            LOG_ERROR("stdout pipe closed (EPIPE): the client went away; shutting down");
        } else {
            LOG_ERROR("Could not write a JSON-RPC response to stdout: %s",
                      std::strerror(stdoutError));
        }
        m_app.shutdown();
        return std::unexpected(ErrorCode::InvalidArgument);
    }

    // Normal end (quit tool, stdin EOF or SIGTERM): same shutdown path as the CLI.
    m_app.shutdown();
    return {};
}
