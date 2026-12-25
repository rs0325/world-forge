package worldforge.fabricbridge;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;
import org.junit.jupiter.api.Test;
import worldforge.fabricbridge.InMemoryWorldBridgeBackend.PosKey;
import worldforge.fabricbridge.WorldBridgeBackend.ApplyBatchResult;
import worldforge.fabricbridge.WorldBridgeBackend.BlockOperation;

final class BridgeServerContractTest {
    private static final String TEST_TOKEN = "wf-junit-secret-token-26-4-1";

    @Test
    void rejectsOversizedRequestsBeforeDispatch() throws Exception {
        var queue = new TickBudgetedApplyQueue(15);
        var cfg = new BridgeConfig(0, TEST_TOKEN, 15, false);
        try (var server = new BridgeHttpServer(cfg, new InMemoryWorldBridgeBackend(), queue);
             var client = HttpClient.newHttpClient()) {
            server.start();
            for (String query : List.of("x=2147483647&dx=1&dy=1", "x=0&dx=513&dy=1", "x=0&dx=512&dy=512")) {
                var req = HttpRequest.newBuilder(URI.create(server.getBaseUrl()
                    + "/v1/region?y=0&z=0&dz=2&" + query)).header("Authorization", "Bearer " + TEST_TOKEN).build();
                assertEquals(query.startsWith("x=0") ? 413 : 400, client.send(req, HttpResponse.BodyHandlers.discarding()).statusCode());
            }
            for (String body : List.of(" ".repeat(16777217), "{\"ops\":[" + "{},".repeat(32768) + "{}]}")) {
                var req = HttpRequest.newBuilder(URI.create(server.getBaseUrl() + "/v1/apply"))
                    .header("Authorization", "Bearer " + TEST_TOKEN).POST(HttpRequest.BodyPublishers.ofString(body)).build();
                assertEquals(413, client.send(req, HttpResponse.BodyHandlers.discarding()).statusCode());
            }
            assertEquals(0, queue.pendingBatchCount());
        }
    }

    @Test
    void cancelledAndExpiredBatchesNeverReachBackend() {
        var clock = new AtomicLong();
        var queue = new TickBudgetedApplyQueue(15, clock::get);
        var ops = List.of(new BlockOperation(0, 1, 0, "minecraft:stone", Map.of(), null));
        queue.submit(ops, true, false, 1, null).cancel(false);
        var expired = queue.submit(ops, true, false, 1, null);
        clock.set(TimeUnit.SECONDS.toNanos(60));
        assertEquals(0, queue.drainTick(new InMemoryWorldBridgeBackend()));
        assertTrue(expired.isCancelled());
        assertEquals(0, queue.pendingBatchCount());
    }

    @Test
    void disconnectCancelsWaitingBatch() throws Exception {
        var backend = new InMemoryWorldBridgeBackend();
        var queue = new TickBudgetedApplyQueue(15);
        var cfg = new BridgeConfig(0, TEST_TOKEN, 15, false);
        try (var server = new BridgeHttpServer(cfg, backend, queue);
             var client = HttpClient.newHttpClient()) {
            server.start();
            String body = """
                {"ops":[{"x":0,"y":1,"z":0,"id":"minecraft:stone"}]}
                """;
            var req = HttpRequest.newBuilder(URI.create(server.getBaseUrl() + "/v1/apply"))
                .header("Authorization", "Bearer " + TEST_TOKEN).POST(HttpRequest.BodyPublishers.ofString(body)).build();
            try (var stream = client.send(req, HttpResponse.BodyHandlers.ofInputStream()).body()) {
                assertEquals(32, stream.read());
                assertEquals(1, queue.pendingBatchCount());
            }
            for (int i = 0; i < 100 && queue.pendingBatchCount() > 0; i++) {
                Thread.sleep(50);
            }
            assertEquals(0, queue.pendingBatchCount());
            assertEquals(0, queue.drainTick(backend));
        }
    }

    @Test
    void failedWriteRestoresPreviousDataAndPropagatesFailure() {
        var data = new JsonObject();
        data.addProperty("snbt", "{count:4}");
        var saved = data.deepCopy();
        assertThrows(IllegalArgumentException.class, () -> MinecraftServerBackend.writeWithRollback(() -> {
            data.addProperty("snbt", "{broken:");
            MinecraftServerBackend.parseNbtElement(data);
        }, () -> data.add("snbt", saved.get("snbt"))));
        assertEquals(saved, data);
        var failure = assertThrows(IllegalStateException.class, () -> MinecraftServerBackend.writeWithRollback(
            () -> { throw new IllegalArgumentException("書込失敗"); },
            () -> { throw new IllegalStateException("復元不可"); }
        ));
        assertTrue(failure.getMessage().contains("復元不可"));
    }

    @Test
    void malformedSnbtIsRejected() {
        var nbt = new JsonObject();
        nbt.addProperty("snbt", "{broken:");
        assertThrows(IllegalArgumentException.class, () -> MinecraftServerBackend.parseNbtElement(nbt));
    }

    @Test
    void configDefaultsAndAutoGeneratedTokenRedaction() {
        BridgeConfig cfg = BridgeConfig.fromMap(Map.of());
        assertEquals("127.0.0.1", cfg.host());
        assertEquals(9100, cfg.port());
        assertEquals(15, cfg.maxTickBudgetMs());
        assertTrue(cfg.isTokenAutoGenerated());
        assertTrue(cfg.authToken().length() >= 43);
        assertFalse(cfg.toString().contains(cfg.authToken()));

        BridgeConfig custom = BridgeConfig.fromMap(Map.of(
            BridgeConfig.ENV_PORT, "9205",
            BridgeConfig.ENV_TOKEN, "explicit-token-value",
            BridgeConfig.ENV_MAX_TICK_BUDGET_MS, "12"
        ));
        assertEquals(9205, custom.port());
        assertEquals(12, custom.maxTickBudgetMs());
        assertFalse(custom.isTokenAutoGenerated());
        assertEquals("explicit-token-value", custom.authToken());
        assertFalse(custom.toString().contains("explicit-token-value"));
        assertNotEquals(cfg.authToken(), BridgeConfig.generateSecureToken());
    }

    @Test
    void rejectsUnauthorizedRequestsWithoutLeakingToken() throws Exception {
        InMemoryWorldBridgeBackend backend = new InMemoryWorldBridgeBackend();
        TickBudgetedApplyQueue queue = new TickBudgetedApplyQueue(15);
        BridgeConfig cfg = new BridgeConfig(0, TEST_TOKEN, 15, false);

        try (BridgeHttpServer server = new BridgeHttpServer(cfg, backend, queue)) {
            server.start();
            HttpClient client = HttpClient.newBuilder()
                .followRedirects(HttpClient.Redirect.NEVER)
                .build();

            HttpResponse<String> noAuth = client.send(
                HttpRequest.newBuilder(URI.create(server.getBaseUrl() + "/v1/capabilities")).GET().build(),
                HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8)
            );
            assertEquals(401, noAuth.statusCode());
            assertFalse(noAuth.body().contains(TEST_TOKEN));

            String wrongToken = "wrong-token-999";
            HttpResponse<String> badAuth = client.send(
                HttpRequest.newBuilder(URI.create(server.getBaseUrl() + "/v1/capabilities"))
                    .header("Authorization", "Bearer " + wrongToken)
                    .GET()
                    .build(),
                HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8)
            );
            assertEquals(401, badAuth.statusCode());
            assertFalse(badAuth.body().contains(wrongToken));
            assertFalse(badAuth.body().contains(TEST_TOKEN));
        }
    }

    @Test
    void capabilitiesRegionApplyFullNbtAndPartialFailureContract() throws Exception {
        InMemoryWorldBridgeBackend backend = new InMemoryWorldBridgeBackend();
        backend.addFailPosition(2, 1, 0);
        TickBudgetedApplyQueue queue = new TickBudgetedApplyQueue(15);
        BridgeConfig cfg = new BridgeConfig(0, TEST_TOKEN, 15, false);

        ScheduledExecutorService ticker = Executors.newSingleThreadScheduledExecutor();
        ticker.scheduleAtFixedRate(() -> queue.drainTick(backend), 0L, 5L, TimeUnit.MILLISECONDS);

        try (BridgeHttpServer server = new BridgeHttpServer(cfg, backend, queue)) {
            server.start();
            HttpClient client = HttpClient.newBuilder()
                .followRedirects(HttpClient.Redirect.NEVER)
                .build();

            // 1. GET /v1/capabilities
            HttpResponse<String> capResp = client.send(
                HttpRequest.newBuilder(URI.create(server.getBaseUrl() + "/v1/capabilities"))
                    .header("Authorization", "Bearer " + TEST_TOKEN)
                    .GET()
                    .build(),
                HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8)
            );
            assertEquals(200, capResp.statusCode());
            JsonObject caps = JsonParser.parseString(capResp.body()).getAsJsonObject();
            assertEquals("fabric-bridge", caps.get("adapterName").getAsString());
            assertEquals("26.4.1", caps.get("mcVersion").getAsString());
            assertEquals(5141, caps.get("dataVersion").getAsInt());
            assertTrue(caps.get("supportsBlockEntityRead").getAsBoolean());
            assertTrue(caps.get("supportsBlockEntityWrite").getAsBoolean());
            assertTrue(caps.get("supportsSuppressUpdates").getAsBoolean());
            assertTrue(caps.get("supportsChunkBatch").getAsBoolean());
            assertEquals(15, caps.get("maxTickBudgetMs").getAsInt());

            // 2. POST /v1/apply (chest with full NBT + partial failure coordinate)
            String applyBody = """
                {
                  "suppressUpdates": true,
                  "spawnDrops": false,
                  "tickBudgetMs": 15,
                  "ops": [
                    {
                      "x": 0, "y": 1, "z": 0,
                      "id": "minecraft:chest",
                      "state": {"facing": "south"},
                      "nbt": {"Items": [{"id": "minecraft:diamond", "Count": 7}]}
                    },
                    {
                      "x": 1, "y": 1, "z": 0,
                      "id": "minecraft:oak_planks"
                    },
                    {
                      "x": 2, "y": 1, "z": 0,
                      "id": "minecraft:stone"
                    }
                  ]
                }
                """;
            HttpResponse<String> applyResp = client.send(
                HttpRequest.newBuilder(URI.create(server.getBaseUrl() + "/v1/apply"))
                    .header("Authorization", "Bearer " + TEST_TOKEN)
                    .header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(applyBody, StandardCharsets.UTF_8))
                    .build(),
                HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8)
            );
            assertEquals(200, applyResp.statusCode());
            JsonObject applyJson = JsonParser.parseString(applyResp.body()).getAsJsonObject();
            assertEquals(2, applyJson.get("appliedCount").getAsInt());
            JsonArray failedOps = applyJson.getAsJsonArray("failedOps");
            assertEquals(1, failedOps.size());
            JsonObject failed = failedOps.get(0).getAsJsonObject();
            assertEquals(2, failed.get("x").getAsInt());
            assertEquals(1, failed.get("y").getAsInt());
            assertEquals(0, failed.get("z").getAsInt());
            assertTrue(failed.get("error").getAsString().contains("simulated write failure"));

            // 3. GET /v1/region -> verify block state + full BlockEntity NBT roundtrip
            HttpResponse<String> regionResp = client.send(
                HttpRequest.newBuilder(
                        URI.create(server.getBaseUrl() + "/v1/region?x=0&y=1&z=0&dx=3&dy=1&dz=1&includeNbt=true")
                    )
                    .header("Authorization", "Bearer " + TEST_TOKEN)
                    .GET()
                    .build(),
                HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8)
            );
            assertEquals(200, regionResp.statusCode());
            JsonObject regionJson = JsonParser.parseString(regionResp.body()).getAsJsonObject();
            JsonArray blocks = regionJson.getAsJsonArray("blocks");
            assertEquals(2, blocks.size());

            JsonObject chest = blocks.get(0).getAsJsonObject();
            assertEquals("minecraft:chest", chest.get("id").getAsString());
            assertEquals("south", chest.getAsJsonObject("state").get("facing").getAsString());
            JsonObject chestNbt = chest.getAsJsonObject("nbt");
            assertNotNull(chestNbt);
            assertEquals(
                "minecraft:diamond",
                chestNbt.getAsJsonArray("Items").get(0).getAsJsonObject().get("id").getAsString()
            );
            assertEquals(
                7,
                chestNbt.getAsJsonArray("Items").get(0).getAsJsonObject().get("Count").getAsInt()
            );

            // 4. POST /v1/apply also accepts "operations" alias
            String opsAliasBody = """
                {
                  "suppressUpdates": true,
                  "tickBudgetMs": 10,
                  "operations": [
                    {"x": 1, "y": 1, "z": 0, "id": "minecraft:cobblestone"}
                  ]
                }
                """;
            HttpResponse<String> aliasResp = client.send(
                HttpRequest.newBuilder(URI.create(server.getBaseUrl() + "/v1/apply"))
                    .header("Authorization", "Bearer " + TEST_TOKEN)
                    .header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(opsAliasBody, StandardCharsets.UTF_8))
                    .build(),
                HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8)
            );
            assertEquals(200, aliasResp.statusCode());
            assertEquals(1, JsonParser.parseString(aliasResp.body()).getAsJsonObject().get("appliedCount").getAsInt());
            assertEquals("minecraft:cobblestone", backend.getBlock(1, 1, 0).id());
        } finally {
            ticker.shutdownNow();
        }
    }

    @Test
    void tickBudgetedQueueSplitsAcrossMultipleTicksPreservingOrder() throws Exception {
        AtomicLong fakeClockNanos = new AtomicLong(0L);
        InMemoryWorldBridgeBackend backend = new InMemoryWorldBridgeBackend();
        WorldBridgeBackend timedBackend = new WorldBridgeBackend() {
            @Override
            public Capabilities capabilities(int maxTickBudgetMs) {
                return backend.capabilities(maxTickBudgetMs);
            }

            @Override
            public List<BlockEntry> readRegion(
                int x, int y, int z, int dx, int dy, int dz, boolean includeNbt, String dimension
            ) {
                return backend.readRegion(x, y, z, dx, dy, dz, includeNbt, dimension);
            }

            @Override
            public void applyOperation(
                BlockOperation op, boolean suppressUpdates, boolean spawnDrops, String dimension
            ) {
                backend.applyOperation(op, suppressUpdates, spawnDrops, dimension);
                // 1 操作あたり 4ms 消費を模擬
                fakeClockNanos.addAndGet(4_000_000L);
            }
        };

        TickBudgetedApplyQueue queue = new TickBudgetedApplyQueue(15, fakeClockNanos::get);
        List<BlockOperation> ops = List.of(
            new BlockOperation(0, 1, 0, "minecraft:stone", Map.of(), null),
            new BlockOperation(1, 1, 0, "minecraft:stone", Map.of(), null),
            new BlockOperation(2, 1, 0, "minecraft:stone", Map.of(), null),
            new BlockOperation(3, 1, 0, "minecraft:stone", Map.of(), null),
            new BlockOperation(4, 1, 0, "minecraft:stone", Map.of(), null)
        );

        // tickBudgetMs=8ms -> 1ティックあたり2操作(8ms)で打ち切り、3ティックに分割される
        CompletableFuture<ApplyBatchResult> future = queue.submit(ops, true, false, 8, null);
        assertFalse(future.isDone());

        int tick1 = queue.drainTick(timedBackend);
        assertEquals(2, tick1);
        assertFalse(future.isDone());

        int tick2 = queue.drainTick(timedBackend);
        assertEquals(2, tick2);
        assertFalse(future.isDone());

        int tick3 = queue.drainTick(timedBackend);
        assertEquals(1, tick3);
        assertTrue(future.isDone());

        ApplyBatchResult result = future.get(1, TimeUnit.SECONDS);
        assertEquals(5, result.appliedCount());
        assertTrue(result.failedOps().isEmpty());
        assertEquals(
            List.of(
                new PosKey(0, 1, 0),
                new PosKey(1, 1, 0),
                new PosKey(2, 1, 0),
                new PosKey(3, 1, 0),
                new PosKey(4, 1, 0)
            ),
            backend.appliedOrder()
        );
    }
}
