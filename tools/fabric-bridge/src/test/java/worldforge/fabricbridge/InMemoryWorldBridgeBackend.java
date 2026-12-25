package worldforge.fabricbridge;

import com.google.gson.JsonElement;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CopyOnWriteArrayList;

/**
 * テスト・クロス言語往復検証用のインメモリ {@link WorldBridgeBackend} 実装。
 */
public final class InMemoryWorldBridgeBackend implements WorldBridgeBackend {
    public record PosKey(int x, int y, int z) {}

    public record StoredBlock(String id, Map<String, String> state, JsonElement nbt) {}

    private final Map<PosKey, StoredBlock> blocks = new ConcurrentHashMap<>();
    private final Set<PosKey> failPositions = ConcurrentHashMap.newKeySet();
    private final List<PosKey> appliedOrder = new CopyOnWriteArrayList<>();

    public void setBlockDirect(int x, int y, int z, String id, Map<String, String> state, JsonElement nbt) {
        PosKey key = new PosKey(x, y, z);
        if (isAirId(id)) {
            blocks.remove(key);
        } else {
            Map<String, String> copiedState = state == null || state.isEmpty()
                ? Map.of()
                : Collections.unmodifiableMap(new LinkedHashMap<>(state));
            JsonElement copiedNbt = nbt == null || nbt.isJsonNull() ? null : nbt.deepCopy();
            blocks.put(key, new StoredBlock(id, copiedState, copiedNbt));
        }
    }

    public StoredBlock getBlock(int x, int y, int z) {
        return blocks.get(new PosKey(x, y, z));
    }

    public void addFailPosition(int x, int y, int z) {
        failPositions.add(new PosKey(x, y, z));
    }

    public void clearFailPositions() {
        failPositions.clear();
    }

    public List<PosKey> appliedOrder() {
        return List.copyOf(appliedOrder);
    }

    @Override
    public Capabilities capabilities(int maxTickBudgetMs) {
        return new Capabilities(
            ADAPTER_NAME,
            DEFAULT_MC_VERSION,
            DEFAULT_DATA_VERSION,
            true,
            true,
            true,
            true,
            maxTickBudgetMs
        );
    }

    @Override
    public List<BlockEntry> readRegion(
        int x0,
        int y0,
        int z0,
        int dx,
        int dy,
        int dz,
        boolean includeNbt,
        String dimension
    ) {
        List<BlockEntry> out = new ArrayList<>();
        for (int y = y0; y < y0 + dy; y++) {
            for (int z = z0; z < z0 + dz; z++) {
                for (int x = x0; x < x0 + dx; x++) {
                    StoredBlock stored = blocks.get(new PosKey(x, y, z));
                    if (stored == null) {
                        continue;
                    }
                    JsonElement nbt = includeNbt && stored.nbt() != null ? stored.nbt().deepCopy() : null;
                    out.add(new BlockEntry(x, y, z, stored.id(), stored.state(), nbt));
                }
            }
        }
        return out;
    }

    @Override
    public void applyOperation(
        BlockOperation op,
        boolean suppressUpdates,
        boolean spawnDrops,
        String dimension
    ) {
        PosKey key = new PosKey(op.x(), op.y(), op.z());
        if (failPositions.contains(key)) {
            throw new IllegalStateException("simulated write failure at " + op.x() + "," + op.y() + "," + op.z());
        }
        appliedOrder.add(key);
        setBlockDirect(op.x(), op.y(), op.z(), op.id(), op.state(), op.nbt());
    }

    private static boolean isAirId(String id) {
        return "minecraft:air".equals(id)
            || "minecraft:cave_air".equals(id)
            || "minecraft:void_air".equals(id)
            || "air".equals(id);
    }
}
