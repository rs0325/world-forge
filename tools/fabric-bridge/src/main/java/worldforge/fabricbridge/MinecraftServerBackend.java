package worldforge.fabricbridge;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.mojang.brigadier.exceptions.CommandSyntaxException;
import com.mojang.serialization.JsonOps;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.concurrent.CompletableFuture;
import java.util.function.Supplier;
import net.minecraft.SharedConstants;
import net.minecraft.WorldVersion;
import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.core.registries.Registries;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.NbtOps;
import net.minecraft.nbt.Tag;
import net.minecraft.nbt.TagParser;
import net.minecraft.resources.Identifier;
import net.minecraft.resources.ResourceKey;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.util.ProblemReporter;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.entity.BlockEntity;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.block.state.StateDefinition;
import net.minecraft.world.level.block.state.properties.Property;
import net.minecraft.world.level.storage.TagValueInput;
import net.minecraft.world.level.storage.ValueInput;

/**
 * Minecraft 26.4.1（非難読化）Fabric サーバー向け {@link WorldBridgeBackend} 実装。
 *
 * シングルプレイ統合サーバーおよび専用サーバーの両方で動作し、
 * ブロック状態のシリアライズ/パース、物理更新・ドロップ抑止フラグ適用、
 * および BlockEntity の完全 NBT 読取・復元を担当する。
 */
public final class MinecraftServerBackend implements WorldBridgeBackend {
    private final MinecraftServer server;

    public MinecraftServerBackend(MinecraftServer server) {
        this.server = Objects.requireNonNull(server, "server");
    }

    @Override
    public Capabilities capabilities(int maxTickBudgetMs) {
        String mcVersion = DEFAULT_MC_VERSION;
        int dataVersion = DEFAULT_DATA_VERSION;
        WorldVersion current = SharedConstants.getCurrentVersion();
        if (current != null) {
            if (current.id() != null && !current.id().isBlank()) {
                mcVersion = current.id();
            }
            if (current.dataVersion() != null) {
                dataVersion = current.dataVersion().version();
            }
        }
        return new Capabilities(
            ADAPTER_NAME,
            mcVersion,
            dataVersion,
            true,
            true,
            true,
            true,
            maxTickBudgetMs
        );
    }

    @Override
    public <T> CompletableFuture<T> runOnServerThread(Supplier<T> task) {
        return server.submit(task);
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
        ServerLevel level = resolveLevel(dimension);
        int endX = Math.addExact(x0, dx);
        int endY = Math.addExact(y0, dy);
        int endZ = Math.addExact(z0, dz);
        List<BlockEntry> entries = new ArrayList<>();
        BlockPos.MutableBlockPos cursor = new BlockPos.MutableBlockPos();

        for (int y = y0; y < endY; y++) {
            for (int z = z0; z < endZ; z++) {
                for (int x = x0; x < endX; x++) {
                    cursor.set(x, y, z);
                    BlockState state = level.getBlockState(cursor);
                    if (state.isAir()) {
                        continue;
                    }
                    String blockId = BuiltInRegistries.BLOCK.getKey(state.getBlock()).toString();
                    Map<String, String> props = serializeProperties(state);

                    JsonElement nbtJson = null;
                    if (includeNbt) {
                        BlockEntity be = level.getBlockEntity(cursor);
                        if (be != null) {
                            CompoundTag tag = be.saveWithFullMetadata(level.registryAccess());
                            if (!tag.isEmpty()) {
                                JsonObject wrapper = new JsonObject();
                                wrapper.addProperty("snbt", tag.toString());
                                nbtJson = wrapper;
                            }
                        }
                    }

                    entries.add(new BlockEntry(x, y, z, blockId, props, nbtJson));
                }
            }
        }
        return entries;
    }

    @Override
    public void applyOperation(
        BlockOperation op,
        boolean suppressUpdates,
        boolean spawnDrops,
        String dimension
    ) {
        ServerLevel level = resolveLevel(dimension);
        BlockState targetState = parseBlockState(op.id(), op.state());
        BlockPos pos = new BlockPos(op.x(), op.y(), op.z());

        int flags = computeSetBlockFlags(suppressUpdates, spawnDrops);
        CompoundTag tag = op.nbt() == null || op.nbt().isJsonNull() ? null : parseNbtElement(op.nbt());
        if (tag != null && !targetState.hasBlockEntity()) {
            throw new IllegalArgumentException("BlockEntity を持たないブロックです: " + op.id());
        }
        BlockState previous = level.getBlockState(pos);
        BlockEntity entity = level.getBlockEntity(pos);
        CompoundTag saved = entity == null ? null : entity.saveWithFullMetadata(level.registryAccess());
        writeWithRollback(
            () -> writeBlock(level, pos, targetState, flags, tag),
            () -> writeBlock(level, pos, previous, computeSetBlockFlags(true, false), saved)
        );
    }

    static void writeWithRollback(Runnable write, Runnable restore) {
        try {
            write.run();
        } catch (RuntimeException failure) {
            try {
                restore.run();
            } catch (RuntimeException rollback) {
                failure.addSuppressed(rollback);
                throw new IllegalStateException("復元失敗: " + rollback.getMessage() + " / " + failure.getMessage(), failure);
            }
            throw failure;
        }
    }

    private static void writeBlock(ServerLevel level, BlockPos pos, BlockState state, int flags, CompoundTag tag) {
        if (!level.getBlockState(pos).equals(state)) {
            boolean changed = level.setBlock(pos, state, flags);
            if (!level.getBlockState(pos).equals(state) || !changed) {
                throw new IllegalStateException("ブロック状態を設定できません: " + pos);
            }
        }
        if (tag != null) {
            BlockEntity be = level.getBlockEntity(pos);
            if (be == null) {
                throw new IllegalStateException("BlockEntity が存在しません: " + pos);
            }
            ProblemReporter.Collector problems = new ProblemReporter.Collector();
            ValueInput input = TagValueInput.create(problems, level.registryAccess(), tag);
            be.loadWithComponents(input);
            if (problems.hasErrors()) {
                throw new IllegalArgumentException(problems.getReport());
            }
            be.setChanged();
            level.sendBlockUpdated(pos, state, state, Block.UPDATE_CLIENTS);
        }
    }

    static int computeSetBlockFlags(boolean suppressUpdates, boolean spawnDrops) {
        int flags = Block.UPDATE_CLIENTS;
        if (suppressUpdates) {
            flags |= Block.UPDATE_KNOWN_SHAPE | Block.UPDATE_SKIP_ON_PLACE;
        } else {
            flags |= Block.UPDATE_NEIGHBORS;
        }
        if (!spawnDrops) {
            flags |= Block.UPDATE_SUPPRESS_DROPS | Block.UPDATE_SKIP_BLOCK_ENTITY_SIDEEFFECTS;
        }
        return flags;
    }

    private ServerLevel resolveLevel(String dimension) {
        if (dimension == null || dimension.isBlank()) {
            return server.overworld();
        }
        Identifier dimId = Identifier.tryParse(dimension.trim());
        if (dimId == null) {
            throw new IllegalArgumentException("不正なディメンション ID です: " + dimension);
        }
        ResourceKey<Level> key = ResourceKey.create(Registries.DIMENSION, dimId);
        ServerLevel level = server.getLevel(key);
        if (level == null) {
            throw new IllegalArgumentException("ディメンションが見つかりません: " + dimension);
        }
        return level;
    }

    private static BlockState parseBlockState(String rawId, Map<String, String> stateProps) {
        String blockIdStr = rawId;
        Map<String, String> mergedProps = new LinkedHashMap<>();
        int bracket = rawId.indexOf('[');
        if (bracket >= 0 && rawId.endsWith("]")) {
            blockIdStr = rawId.substring(0, bracket);
            String propBody = rawId.substring(bracket + 1, rawId.length() - 1);
            if (!propBody.isEmpty()) {
                for (String pair : propBody.split(",")) {
                    int eq = pair.indexOf('=');
                    if (eq > 0) {
                        mergedProps.put(pair.substring(0, eq).trim(), pair.substring(eq + 1).trim());
                    }
                }
            }
        }
        if (stateProps != null) {
            mergedProps.putAll(stateProps);
        }

        final String resolvedBlockId = blockIdStr;
        Identifier id = Identifier.tryParse(resolvedBlockId);
        if (id == null) {
            throw new IllegalArgumentException("不正なブロック ID です: " + rawId);
        }
        Block block = BuiltInRegistries.BLOCK
            .getOptional(id)
            .orElseThrow(() -> new IllegalArgumentException("未登録のブロック ID です: " + resolvedBlockId));

        BlockState state = block.defaultBlockState();
        StateDefinition<Block, BlockState> definition = block.getStateDefinition();
        for (Map.Entry<String, String> entry : mergedProps.entrySet()) {
            Property<?> prop = definition.getProperty(entry.getKey());
            if (prop == null) {
                throw new IllegalArgumentException(
                    "ブロック " + blockIdStr + " に存在しないプロパティです: " + entry.getKey()
                );
            }
            state = applyPropertyValue(state, prop, entry.getValue(), blockIdStr);
        }
        return state;
    }

    private static <T extends Comparable<T>> BlockState applyPropertyValue(
        BlockState state,
        Property<T> property,
        String rawValue,
        String blockId
    ) {
        Optional<T> parsed = property.getValue(rawValue);
        if (parsed.isEmpty()) {
            throw new IllegalArgumentException(
                "ブロック " + blockId + " のプロパティ " + property.getName() + " に不正な値です: " + rawValue
            );
        }
        return state.setValue(property, parsed.get());
    }

    private static Map<String, String> serializeProperties(BlockState state) {
        if (state.getProperties().isEmpty()) {
            return Map.of();
        }
        Map<String, String> out = new LinkedHashMap<>();
        for (Property<?> prop : state.getProperties()) {
            out.put(prop.getName(), getPropertyValueName(state, prop));
        }
        return out;
    }

    private static <T extends Comparable<T>> String getPropertyValueName(
        BlockState state,
        Property<T> prop
    ) {
        return prop.getName(state.getValue(prop));
    }

    static CompoundTag parseNbtElement(JsonElement element) {
        if (element.isJsonPrimitive() && element.getAsJsonPrimitive().isString()) {
            return parseSnbt(element.getAsString());
        }
        if (element.isJsonObject()) {
            JsonObject obj = element.getAsJsonObject();
            if (obj.size() == 1 && obj.has("snbt")) {
                if (!obj.get("snbt").isJsonPrimitive() || !obj.getAsJsonPrimitive("snbt").isString()) {
                    throw new IllegalArgumentException("SNBT は文字列で指定してください");
                }
                return parseSnbt(obj.get("snbt").getAsString());
            }
            Tag converted = JsonOps.INSTANCE.convertTo(NbtOps.INSTANCE, obj);
            if (converted instanceof CompoundTag compound) {
                return compound;
            }
        }
        throw new IllegalArgumentException("NBT は CompoundTag 互換の JSON オブジェクトまたは SNBT 文字列で指定してください");
    }

    private static CompoundTag parseSnbt(String snbt) {
        try {
            return TagParser.parseCompoundFully(snbt);
        } catch (CommandSyntaxException ex) {
            throw new IllegalArgumentException("SNBT の解析に失敗しました: " + ex.getMessage(), ex);
        }
    }
}
