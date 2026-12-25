package worldforge.fabricbridge;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParseException;
import com.google.gson.JsonParser;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.CancellationException;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import worldforge.fabricbridge.WorldBridgeBackend.ApplyBatchResult;
import worldforge.fabricbridge.WorldBridgeBackend.BlockEntry;
import worldforge.fabricbridge.WorldBridgeBackend.BlockOperation;
import worldforge.fabricbridge.WorldBridgeBackend.Capabilities;
import worldforge.fabricbridge.WorldBridgeBackend.DroppedItem;
import worldforge.fabricbridge.WorldBridgeBackend.FailedOperation;

/**
 * JDK 標準 {@link HttpServer} によるループバック限定 HTTP 契約サーバー。
 *
 * Python 側 {@code FabricBridgeAdapter} と一致する 3 エンドポイント
 * ({@code GET /v1/capabilities}, {@code GET /v1/region}, {@code POST /v1/apply}) を提供する。
 */
public final class BridgeHttpServer implements AutoCloseable {
    private static final String BEARER_PREFIX = "Bearer ";
    private static final long REQUEST_TIMEOUT_SECONDS = TickBudgetedApplyQueue.TIMEOUT_SECONDS;
    private static final int MAX_BODY_BYTES = 16 * 1024 * 1024;
    private static final int MAX_OPS = 32768;
    private static final Gson GSON = new GsonBuilder().disableHtmlEscaping().create();

    private final BridgeConfig config;
    private final WorldBridgeBackend backend;
    private final TickBudgetedApplyQueue applyQueue;
    private final byte[] expectedTokenBytes;
    private final HttpServer server;
    private final ExecutorService executor;

    public BridgeHttpServer(
        BridgeConfig config,
        WorldBridgeBackend backend,
        TickBudgetedApplyQueue applyQueue
    ) throws IOException {
        this.config = Objects.requireNonNull(config, "config");
        this.backend = Objects.requireNonNull(backend, "backend");
        this.applyQueue = Objects.requireNonNull(applyQueue, "applyQueue");
        this.expectedTokenBytes = config.authToken().getBytes(StandardCharsets.UTF_8);

        InetAddress loopback = InetAddress.getByName(BridgeConfig.LOOPBACK_HOST);
        this.server = HttpServer.create(new InetSocketAddress(loopback, config.port()), 0);
        this.executor = Executors.newCachedThreadPool(r -> {
            Thread t = new Thread(r, "worldforge-bridge-http");
            t.setDaemon(true);
            return t;
        });
        this.server.setExecutor(this.executor);
        this.server.createContext("/v1/capabilities", this::handleCapabilities);
        this.server.createContext("/v1/region", this::handleRegion);
        this.server.createContext("/v1/apply", this::handleApply);
        this.server.createContext("/", this::handleNotFound);
    }

    public void start() {
        server.start();
    }

    public int getPort() {
        return server.getAddress().getPort();
    }

    public String getBaseUrl() {
        return "http://" + BridgeConfig.LOOPBACK_HOST + ":" + getPort();
    }

    public void stop() {
        server.stop(0);
        executor.shutdownNow();
    }

    @Override
    public void close() {
        stop();
    }

    private boolean authenticate(HttpExchange exchange) throws IOException {
        String header = exchange.getRequestHeaders().getFirst("Authorization");
        if (header != null && header.startsWith(BEARER_PREFIX)) {
            byte[] provided = header.substring(BEARER_PREFIX.length()).getBytes(StandardCharsets.UTF_8);
            if (MessageDigest.isEqual(expectedTokenBytes, provided)) {
                return true;
            }
        }
        sendError(exchange, 401, "unauthorized");
        return false;
    }

    private void handleNotFound(HttpExchange exchange) throws IOException {
        try {
            if (!authenticate(exchange)) {
                return;
            }
            sendError(exchange, 404, "not found");
        } finally {
            exchange.close();
        }
    }

    private void handleCapabilities(HttpExchange exchange) throws IOException {
        try {
            if (!authenticate(exchange)) {
                return;
            }
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                sendError(exchange, 405, "method not allowed");
                return;
            }
            if (!"/v1/capabilities".equals(exchange.getRequestURI().getPath())) {
                sendError(exchange, 404, "not found");
                return;
            }

            Capabilities caps = backend.capabilities(config.maxTickBudgetMs());
            JsonObject obj = new JsonObject();
            obj.addProperty("adapterName", caps.adapterName());
            obj.addProperty("mcVersion", caps.mcVersion());
            obj.addProperty("dataVersion", caps.dataVersion());
            obj.addProperty("supportsBlockEntityRead", caps.supportsBlockEntityRead());
            obj.addProperty("supportsBlockEntityWrite", caps.supportsBlockEntityWrite());
            obj.addProperty("supportsSuppressUpdates", caps.supportsSuppressUpdates());
            obj.addProperty("supportsChunkBatch", caps.supportsChunkBatch());
            obj.addProperty("maxTickBudgetMs", caps.maxTickBudgetMs());
            sendJson(exchange, 200, obj);
        } finally {
            exchange.close();
        }
    }

    private void handleRegion(HttpExchange exchange) throws IOException {
        try {
            if (!authenticate(exchange)) {
                return;
            }
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                sendError(exchange, 405, "method not allowed");
                return;
            }
            if (!"/v1/region".equals(exchange.getRequestURI().getPath())) {
                sendError(exchange, 404, "not found");
                return;
            }

            Map<String, String> query = parseQuery(exchange.getRequestURI().getRawQuery());
            int x;
            int y;
            int z;
            int dx;
            int dy;
            int dz;
            try {
                x = requireIntParam(query, "x");
                y = requireIntParam(query, "y");
                z = requireIntParam(query, "z");
                dx = requireIntParam(query, "dx");
                dy = requireIntParam(query, "dy");
                dz = requireIntParam(query, "dz");
            } catch (IllegalArgumentException ex) {
                sendError(exchange, 400, ex.getMessage());
                return;
            }
            if (dx <= 0 || dy <= 0 || dz <= 0) {
                sendError(exchange, 400, "dx, dy, dz must be positive integers");
                return;
            }
            if (dx > 512 || dy > 512 || dz > 512 || (long) dx * dy * dz > 262144) {
                sendError(exchange, 413, "region too large");
                return;
            }
            if ((long) x + dx > Integer.MAX_VALUE || (long) y + dy > Integer.MAX_VALUE
                || (long) z + dz > Integer.MAX_VALUE) {
                sendError(exchange, 400, "region endpoint overflow");
                return;
            }
            boolean includeNbt = !"false".equalsIgnoreCase(query.getOrDefault("includeNbt", "true"));
            String dimension = query.get("dimension");

            List<BlockEntry> entries;
            try {
                entries = backend.runOnServerThread(
                    () -> backend.readRegion(x, y, z, dx, dy, dz, includeNbt, dimension)
                ).get(REQUEST_TIMEOUT_SECONDS, TimeUnit.SECONDS);
            } catch (TimeoutException ex) {
                sendError(exchange, 504, "region read timed out");
                return;
            } catch (ExecutionException ex) {
                Throwable cause = ex.getCause() != null ? ex.getCause() : ex;
                int status = cause instanceof IllegalArgumentException ? 400 : 500;
                sendError(exchange, status, safeMessage(cause));
                return;
            } catch (InterruptedException ex) {
                Thread.currentThread().interrupt();
                sendError(exchange, 503, "interrupted");
                return;
            }

            JsonArray blocks = new JsonArray(entries.size());
            for (BlockEntry entry : entries) {
                JsonObject b = new JsonObject();
                b.addProperty("x", entry.x());
                b.addProperty("y", entry.y());
                b.addProperty("z", entry.z());
                b.addProperty("id", entry.id());
                if (entry.state() != null && !entry.state().isEmpty()) {
                    JsonObject st = new JsonObject();
                    for (Map.Entry<String, String> prop : entry.state().entrySet()) {
                        st.addProperty(prop.getKey(), prop.getValue());
                    }
                    b.add("state", st);
                }
                if (includeNbt && entry.nbt() != null && !entry.nbt().isJsonNull()) {
                    b.add("nbt", entry.nbt());
                }
                blocks.add(b);
            }

            JsonObject resp = new JsonObject();
            resp.add("blocks", blocks);
            sendJson(exchange, 200, resp);
        } finally {
            exchange.close();
        }
    }

    private void handleApply(HttpExchange exchange) throws IOException {
        try {
            if (!authenticate(exchange)) {
                return;
            }
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                sendError(exchange, 405, "method not allowed");
                return;
            }
            if (!"/v1/apply".equals(exchange.getRequestURI().getPath())) {
                sendError(exchange, 404, "not found");
                return;
            }

            JsonObject payload;
            try (InputStream in = exchange.getRequestBody()) {
                byte[] bytes = in.readNBytes(MAX_BODY_BYTES + 1);
                if (bytes.length > MAX_BODY_BYTES) {
                    sendError(exchange, 413, "request body too large");
                    return;
                }
                String raw = new String(bytes, StandardCharsets.UTF_8);
                JsonElement parsed = JsonParser.parseString(raw);
                if (!parsed.isJsonObject()) {
                    sendError(exchange, 400, "request body must be a JSON object");
                    return;
                }
                payload = parsed.getAsJsonObject();
            } catch (JsonParseException ex) {
                sendError(exchange, 400, "invalid JSON payload");
                return;
            }

            boolean suppressUpdates = getBooleanOrDefault(payload, "suppressUpdates", true);
            boolean spawnDrops = getBooleanOrDefault(payload, "spawnDrops", false);
            int tickBudgetMs = getIntOrDefault(payload, "tickBudgetMs", config.maxTickBudgetMs());
            String dimension = getStringOrNull(payload, "dimension");

            JsonElement opsElement = payload.has("ops") ? payload.get("ops") : payload.get("operations");
            if (opsElement == null || !opsElement.isJsonArray()) {
                sendError(exchange, 400, "missing ops/operations array");
                return;
            }

            if (opsElement.getAsJsonArray().size() > MAX_OPS) {
                sendError(exchange, 413, "too many operations");
                return;
            }
            List<BlockOperation> ops;
            try {
                ops = parseOperations(opsElement.getAsJsonArray());
            } catch (IllegalArgumentException ex) {
                sendError(exchange, 400, ex.getMessage());
                return;
            }

            ApplyBatchResult result;
            var future = applyQueue.submit(ops, suppressUpdates, spawnDrops, tickBudgetMs, dimension);
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(REQUEST_TIMEOUT_SECONDS);
            try {
                while (true) {
                    long remaining = deadline - System.nanoTime();
                    if (remaining <= 0) {
                        throw new TimeoutException();
                    }
                    try {
                        result = future.get(Math.min(remaining, 250_000_000L), TimeUnit.NANOSECONDS);
                        break;
                    } catch (TimeoutException waiting) {
                        // 待機中も JSON の先頭空白を書き込み、切断を検知する。
                        if (exchange.getResponseCode() < 0) {
                            exchange.getResponseHeaders().set("Content-Type", "application/json; charset=utf-8");
                            exchange.sendResponseHeaders(200, 0);
                        }
                        exchange.getResponseBody().write(' ');
                        exchange.getResponseBody().flush();
                    }
                }
            } catch (TimeoutException | CancellationException ex) {
                future.cancel(false);
                sendError(exchange, 504, "apply timed out waiting for server ticks");
                return;
            } catch (ExecutionException ex) {
                Throwable cause = ex.getCause() != null ? ex.getCause() : ex;
                sendError(exchange, 500, safeMessage(cause));
                return;
            } catch (IOException ex) {
                future.cancel(false);
                throw ex;
            } catch (InterruptedException ex) {
                future.cancel(false);
                Thread.currentThread().interrupt();
                sendError(exchange, 503, "interrupted");
                return;
            }

            JsonObject resp = new JsonObject();
            resp.addProperty("appliedCount", result.appliedCount());

            JsonArray failedArr = new JsonArray(result.failedOps().size());
            for (FailedOperation f : result.failedOps()) {
                JsonObject fo = new JsonObject();
                fo.addProperty("x", f.x());
                fo.addProperty("y", f.y());
                fo.addProperty("z", f.z());
                fo.addProperty("error", f.error());
                failedArr.add(fo);
            }
            resp.add("failedOps", failedArr);

            JsonArray dropsArr = new JsonArray(result.droppedItems().size());
            for (DroppedItem d : result.droppedItems()) {
                JsonObject di = new JsonObject();
                di.addProperty("x", d.x());
                di.addProperty("y", d.y());
                di.addProperty("z", d.z());
                di.addProperty("id", d.id());
                dropsArr.add(di);
            }
            resp.add("droppedItems", dropsArr);
            sendJson(exchange, 200, resp);
        } finally {
            exchange.close();
        }
    }

    private static List<BlockOperation> parseOperations(JsonArray array) {
        List<BlockOperation> ops = new ArrayList<>(array.size());
        for (int i = 0; i < array.size(); i++) {
            JsonElement elem = array.get(i);
            if (!elem.isJsonObject()) {
                throw new IllegalArgumentException("operation at index " + i + " must be an object");
            }
            JsonObject obj = elem.getAsJsonObject();
            int x = requireIntField(obj, "x", i);
            int y = requireIntField(obj, "y", i);
            int z = requireIntField(obj, "z", i);
            if (!obj.has("id") || !obj.get("id").isJsonPrimitive()) {
                throw new IllegalArgumentException("missing id at operation index " + i);
            }
            String id = obj.get("id").getAsString();

            Map<String, String> state = Collections.emptyMap();
            if (obj.has("state") && obj.get("state").isJsonObject()) {
                JsonObject stObj = obj.getAsJsonObject("state");
                Map<String, String> props = new LinkedHashMap<>();
                for (Map.Entry<String, JsonElement> entry : stObj.entrySet()) {
                    if (entry.getValue().isJsonPrimitive()) {
                        props.put(entry.getKey(), entry.getValue().getAsString());
                    }
                }
                state = Collections.unmodifiableMap(props);
            }

            JsonElement nbt = obj.has("nbt") && !obj.get("nbt").isJsonNull()
                ? obj.get("nbt").deepCopy()
                : null;
            ops.add(new BlockOperation(x, y, z, id, state, nbt));
        }
        return ops;
    }

    private static int requireIntField(JsonObject obj, String key, int index) {
        if (!obj.has(key) || !obj.get(key).isJsonPrimitive()) {
            throw new IllegalArgumentException("missing integer field '" + key + "' at index " + index);
        }
        try {
            return Integer.parseInt(obj.get(key).getAsString());
        } catch (RuntimeException ex) {
            throw new IllegalArgumentException("invalid integer field '" + key + "' at index " + index);
        }
    }

    private static boolean getBooleanOrDefault(JsonObject obj, String key, boolean fallback) {
        if (!obj.has(key) || obj.get(key).isJsonNull()) {
            return fallback;
        }
        return obj.get(key).getAsBoolean();
    }

    private static int getIntOrDefault(JsonObject obj, String key, int fallback) {
        if (!obj.has(key) || obj.get(key).isJsonNull()) {
            return fallback;
        }
        return obj.get(key).getAsInt();
    }

    private static String getStringOrNull(JsonObject obj, String key) {
        if (!obj.has(key) || obj.get(key).isJsonNull()) {
            return null;
        }
        return obj.get(key).getAsString();
    }

    private static Map<String, String> parseQuery(String rawQuery) {
        if (rawQuery == null || rawQuery.isEmpty()) {
            return Collections.emptyMap();
        }
        Map<String, String> params = new LinkedHashMap<>();
        for (String pair : rawQuery.split("&")) {
            if (pair.isEmpty()) {
                continue;
            }
            int eq = pair.indexOf('=');
            if (eq < 0) {
                params.put(urlDecode(pair), "");
            } else {
                params.put(urlDecode(pair.substring(0, eq)), urlDecode(pair.substring(eq + 1)));
            }
        }
        return params;
    }

    private static String urlDecode(String value) {
        return URLDecoder.decode(value, StandardCharsets.UTF_8);
    }

    private static int requireIntParam(Map<String, String> query, String key) {
        String raw = query.get(key);
        if (raw == null || raw.isBlank()) {
            throw new IllegalArgumentException("missing query parameter: " + key);
        }
        try {
            return Integer.parseInt(raw.trim());
        } catch (NumberFormatException ex) {
            throw new IllegalArgumentException("invalid integer query parameter: " + key);
        }
    }

    private static String safeMessage(Throwable ex) {
        String msg = ex.getMessage();
        return (msg == null || msg.isBlank()) ? ex.getClass().getSimpleName() : msg;
    }

    private static void sendError(HttpExchange exchange, int status, String message) throws IOException {
        JsonObject err = new JsonObject();
        err.addProperty("error", message);
        sendJson(exchange, status, err);
    }

    private static void sendJson(HttpExchange exchange, int status, JsonElement body) throws IOException {
        byte[] bytes = GSON.toJson(body).getBytes(StandardCharsets.UTF_8);
        if (exchange.getResponseCode() < 0) {
            exchange.getResponseHeaders().set("Content-Type", "application/json; charset=utf-8");
            exchange.sendResponseHeaders(status, bytes.length);
        }
        try (OutputStream out = exchange.getResponseBody()) {
            out.write(bytes);
        }
    }
}
