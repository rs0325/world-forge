package worldforge.fabricbridge;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Queue;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.LongSupplier;
import worldforge.fabricbridge.WorldBridgeBackend.ApplyBatchResult;
import worldforge.fabricbridge.WorldBridgeBackend.BlockOperation;
import worldforge.fabricbridge.WorldBridgeBackend.FailedOperation;

/**
 * 1 ティック当たりの予算（{@code tickBudgetMs}）以内で操作順序を厳守しながら
 * 分割実行し、残余を次ティックへ持ち越すスレッドセーフな適用キュー。
 */
public final class TickBudgetedApplyQueue {
    static final long TIMEOUT_SECONDS = 60;
    private static final long NANOS_PER_MILLI = 1_000_000L;

    private final int maxTickBudgetMs;
    private final LongSupplier nanoClock;
    private final Queue<PendingBatch> queue = new ConcurrentLinkedQueue<>();

    public TickBudgetedApplyQueue(int maxTickBudgetMs) {
        this(maxTickBudgetMs, System::nanoTime);
    }

    public TickBudgetedApplyQueue(int maxTickBudgetMs, LongSupplier nanoClock) {
        if (maxTickBudgetMs < 1) {
            throw new IllegalArgumentException("maxTickBudgetMs は 1 以上である必要があります: " + maxTickBudgetMs);
        }
        this.maxTickBudgetMs = maxTickBudgetMs;
        this.nanoClock = Objects.requireNonNull(nanoClock, "nanoClock");
    }

    public CompletableFuture<ApplyBatchResult> submit(
        List<BlockOperation> operations,
        boolean suppressUpdates,
        boolean spawnDrops,
        int requestedTickBudgetMs,
        String dimension
    ) {
        Objects.requireNonNull(operations, "operations");
        if (operations.isEmpty()) {
            return CompletableFuture.completedFuture(
                new ApplyBatchResult(0, List.of(), List.of())
            );
        }
        int effectiveBudgetMs = clampBudgetMs(requestedTickBudgetMs);
        PendingBatch batch = new PendingBatch(
            List.copyOf(operations),
            suppressUpdates,
            spawnDrops,
            effectiveBudgetMs,
            dimension,
            nanoClock.getAsLong() + TimeUnit.SECONDS.toNanos(TIMEOUT_SECONDS)
        );
        batch.future.whenComplete((result, error) -> {
            if (batch.future.isCancelled()) {
                batch.cancelled.set(true);
                queue.remove(batch);
            }
        });
        queue.add(batch);
        return batch.future;
    }

    /**
     * 1 ティック分の予算内でキュー先頭から順に操作を適用する。
     *
     * @return このティックで処理（成功・失敗含む）した操作数
     */
    public int drainTick(WorldBridgeBackend backend) {
        Objects.requireNonNull(backend, "backend");
        PendingBatch current = queue.peek();
        if (current == null) {
            return 0;
        }

        long tickStartNanos = nanoClock.getAsLong();
        int processedInTick = 0;

        while (current != null) {
            long budgetNanos = current.tickBudgetMs * NANOS_PER_MILLI;
            while (current.nextIndex < current.operations.size()) {
                long now = nanoClock.getAsLong();
                if (current.cancelled.get() || now - current.deadline >= 0) {
                    current.future.cancel(false);
                    break;
                }
                if (processedInTick > 0 && (now - tickStartNanos) >= budgetNanos) {
                    return processedInTick;
                }
                BlockOperation op = current.operations.get(current.nextIndex++);
                processedInTick++;
                try {
                    backend.applyOperation(
                        op,
                        current.suppressUpdates,
                        current.spawnDrops,
                        current.dimension
                    );
                    current.appliedCount++;
                } catch (RuntimeException ex) {
                    String msg = ex.getMessage();
                    if (msg == null || msg.isBlank()) {
                        msg = ex.getClass().getSimpleName();
                    }
                    current.failedOps.add(new FailedOperation(op.x(), op.y(), op.z(), msg));
                }
            }

            queue.remove(current);
            current.future.complete(
                new ApplyBatchResult(
                    current.appliedCount,
                    List.copyOf(current.failedOps),
                    List.of()
                )
            );
            current = queue.peek();
        }

        return processedInTick;
    }

    public void failAllPending(String reason) {
        PendingBatch batch;
        while ((batch = queue.poll()) != null) {
            while (batch.nextIndex < batch.operations.size()) {
                BlockOperation op = batch.operations.get(batch.nextIndex++);
                batch.failedOps.add(new FailedOperation(op.x(), op.y(), op.z(), reason));
            }
            batch.future.complete(
                new ApplyBatchResult(
                    batch.appliedCount,
                    List.copyOf(batch.failedOps),
                    List.of()
                )
            );
        }
    }

    public int pendingBatchCount() {
        return queue.size();
    }

    private int clampBudgetMs(int requested) {
        if (requested <= 0) {
            return maxTickBudgetMs;
        }
        return Math.min(requested, maxTickBudgetMs);
    }

    private static final class PendingBatch {
        final long deadline;
        final AtomicBoolean cancelled = new AtomicBoolean();
        final List<BlockOperation> operations;
        final boolean suppressUpdates;
        final boolean spawnDrops;
        final int tickBudgetMs;
        final String dimension;
        final CompletableFuture<ApplyBatchResult> future = new CompletableFuture<>();
        final List<FailedOperation> failedOps = new ArrayList<>();
        int nextIndex;
        int appliedCount;

        PendingBatch(
            List<BlockOperation> operations,
            boolean suppressUpdates,
            boolean spawnDrops,
            int tickBudgetMs,
            String dimension,
            long deadline
        ) {
            this.deadline = deadline;
            this.operations = operations;
            this.suppressUpdates = suppressUpdates;
            this.spawnDrops = spawnDrops;
            this.tickBudgetMs = tickBudgetMs;
            this.dimension = dimension;
        }
    }
}
