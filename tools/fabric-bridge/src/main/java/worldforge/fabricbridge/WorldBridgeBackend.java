package worldforge.fabricbridge;

import com.google.gson.JsonElement;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.function.Supplier;

/**
 * HTTP サーバーと Minecraft ワールド実装を分離するバックエンド抽象インタフェース。
 */
public interface WorldBridgeBackend {
    String ADAPTER_NAME = "fabric-bridge";
    String DEFAULT_MC_VERSION = "26.4.1";
    int DEFAULT_DATA_VERSION = 5141;

    record Capabilities(
        String adapterName,
        String mcVersion,
        int dataVersion,
        boolean supportsBlockEntityRead,
        boolean supportsBlockEntityWrite,
        boolean supportsSuppressUpdates,
        boolean supportsChunkBatch,
        int maxTickBudgetMs
    ) {}

    record BlockEntry(
        int x,
        int y,
        int z,
        String id,
        Map<String, String> state,
        JsonElement nbt
    ) {}

    record BlockOperation(
        int x,
        int y,
        int z,
        String id,
        Map<String, String> state,
        JsonElement nbt
    ) {}

    record FailedOperation(int x, int y, int z, String error) {}

    record DroppedItem(int x, int y, int z, String id) {}

    record ApplyBatchResult(
        int appliedCount,
        List<FailedOperation> failedOps,
        List<DroppedItem> droppedItems
    ) {}

    Capabilities capabilities(int maxTickBudgetMs);

    List<BlockEntry> readRegion(
        int x,
        int y,
        int z,
        int dx,
        int dy,
        int dz,
        boolean includeNbt,
        String dimension
    );

    void applyOperation(
        BlockOperation op,
        boolean suppressUpdates,
        boolean spawnDrops,
        String dimension
    );

    /**
     * 読取等の同期処理をサーバーメインスレッドで実行する。
     * テスト用バックエンドでは即座に現在スレッドで完了させてよい。
     */
    default <T> CompletableFuture<T> runOnServerThread(Supplier<T> task) {
        try {
            return CompletableFuture.completedFuture(task.get());
        } catch (RuntimeException ex) {
            CompletableFuture<T> failed = new CompletableFuture<>();
            failed.completeExceptionally(ex);
            return failed;
        }
    }
}
