package worldforge.fabricbridge;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;

/**
 * Python クライアントとのクロス言語 HTTP 往復 E2E 検証用スタンドアロン起動エントリ。
 *
 * 実サーバーの 50ms ティックループを模擬して {@link TickBudgetedApplyQueue#drainTick} を駆動し、
 * 標準出力へ {@code READY port=<port>} のみを出力する（認証トークンは出力しない）。
 */
public final class BridgeTestServerMain {
    private BridgeTestServerMain() {}

    public static void main(String[] args) throws Exception {
        BridgeConfig config = BridgeConfig.fromEnvironment();
        InMemoryWorldBridgeBackend backend = new InMemoryWorldBridgeBackend();
        TickBudgetedApplyQueue queue = new TickBudgetedApplyQueue(config.maxTickBudgetMs());
        BridgeHttpServer server = new BridgeHttpServer(config, backend, queue);

        ScheduledExecutorService ticker = Executors.newSingleThreadScheduledExecutor(r -> {
            Thread t = new Thread(r, "worldforge-bridge-test-ticker");
            t.setDaemon(true);
            return t;
        });
        ticker.scheduleAtFixedRate(() -> queue.drainTick(backend), 0L, 10L, TimeUnit.MILLISECONDS);

        CountDownLatch shutdownLatch = new CountDownLatch(1);
        Runtime.getRuntime().addShutdownHook(new Thread(() -> {
            queue.failAllPending("shutdown");
            server.stop();
            ticker.shutdownNow();
            shutdownLatch.countDown();
        }, "worldforge-bridge-test-shutdown"));

        server.start();
        System.out.println("READY port=" + server.getPort());
        System.out.flush();

        // 標準入力が閉じられたら自動終了する
        Thread stdinWatcher = new Thread(() -> {
            try {
                while (System.in.read() != -1) {
                    // noop
                }
            } catch (Exception ignored) {
                // ignore
            } finally {
                queue.failAllPending("stdin closed");
                server.stop();
                ticker.shutdownNow();
                shutdownLatch.countDown();
            }
        }, "worldforge-bridge-stdin-watcher");
        stdinWatcher.setDaemon(true);
        stdinWatcher.start();

        shutdownLatch.await();
    }
}
