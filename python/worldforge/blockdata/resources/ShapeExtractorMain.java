package worldforge.shapeextractor;

import java.io.BufferedWriter;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import net.minecraft.SharedConstants;
import net.minecraft.WorldVersion;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.server.Bootstrap;
import net.minecraft.world.level.BlockGetter;
import net.minecraft.world.level.EmptyBlockGetter;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.SupportType;
import net.minecraft.world.level.block.entity.BlockEntity;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.block.state.properties.BlockStateProperties;
import net.minecraft.world.level.block.state.properties.Property;
import net.minecraft.world.level.material.FluidState;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.shapes.VoxelShape;

/**
 * Minecraft 26.4.1 以降の非難読化 server JAR から全ブロック状態の実行時 PhysicalShape
 * （getCollisionShape / getBlockSupportShape / isFaceSturdy）を抽出し JSONL/JSON 出力する。
 *
 * 座標量子化: 1 ブロック = 16 単位、0..24 の厳密整数（1.5 ブロック高のフェンス衝突箱 = 24）。
 * 面順: FACE_ORDER = ["down", "up", "north", "south", "west", "east"]。
 */
public final class ShapeExtractorMain {
    private static final Direction[] FACE_ORDER = new Direction[] {
        Direction.DOWN,
        Direction.UP,
        Direction.NORTH,
        Direction.SOUTH,
        Direction.WEST,
        Direction.EAST,
    };

    private static final String SCHEMA_VERSION = "worldforge.physical_shapes.v1";

    private ShapeExtractorMain() {}

    public static void main(String[] args) throws Exception {
        Path outputPath = null;
        String format = "jsonl";
        String filterPrefix = null;

        for (int i = 0; i < args.length; i++) {
            String arg = args[i];
            if ("--output".equals(arg) && i + 1 < args.length) {
                outputPath = Path.of(args[++i]);
            } else if ("--format".equals(arg) && i + 1 < args.length) {
                format = args[++i];
            } else if ("--filter-prefix".equals(arg) && i + 1 < args.length) {
                filterPrefix = args[++i];
            } else {
                throw new IllegalArgumentException("不明な引数です: " + arg);
            }
        }

        if (!"jsonl".equals(format) && !"json".equals(format)) {
            throw new IllegalArgumentException("未対応の --format です (jsonl または json): " + format);
        }

        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();

        WorldVersion version = SharedConstants.getCurrentVersion();
        String mcVersion = version.id();
        int dataVersion = version.dataVersion().version();

        List<Block> blocks = new ArrayList<>();
        for (Block block : BuiltInRegistries.BLOCK) {
            String blockId = BuiltInRegistries.BLOCK.getKey(block).toString();
            if (filterPrefix == null || blockId.startsWith(filterPrefix)) {
                blocks.add(block);
            }
        }
        blocks.sort(Comparator.comparing(b -> BuiltInRegistries.BLOCK.getKey(b).toString()));

        int totalStates = 0;
        for (Block block : blocks) {
            totalStates += block.getStateDefinition().getPossibleStates().size();
        }

        try (BufferedWriter writer = openWriter(outputPath)) {
            if ("json".equals(format)) {
                writer.write("{\"schemaVersion\":\"");
                writer.write(escapeJson(SCHEMA_VERSION));
                writer.write("\",\"minecraftVersion\":\"");
                writer.write(escapeJson(mcVersion));
                writer.write("\",\"dataVersion\":");
                writer.write(Integer.toString(dataVersion));
                writer.write(",\"blockCount\":");
                writer.write(Integer.toString(blocks.size()));
                writer.write(",\"stateCount\":");
                writer.write(Integer.toString(totalStates));
                writer.write(",\"states\":[\n");
            } else {
                writer.write("{\"kind\":\"metadata\",\"schemaVersion\":\"");
                writer.write(escapeJson(SCHEMA_VERSION));
                writer.write("\",\"minecraftVersion\":\"");
                writer.write(escapeJson(mcVersion));
                writer.write("\",\"dataVersion\":");
                writer.write(Integer.toString(dataVersion));
                writer.write(",\"blockCount\":");
                writer.write(Integer.toString(blocks.size()));
                writer.write(",\"stateCount\":");
                writer.write(Integer.toString(totalStates));
                writer.write("}\n");
            }

            boolean firstState = true;
            for (Block block : blocks) {
                String blockId = BuiltInRegistries.BLOCK.getKey(block).toString();
                BlockState defaultState = block.defaultBlockState();
                List<BlockState> states = new ArrayList<>(block.getStateDefinition().getPossibleStates());
                states.sort(Comparator.comparing(s -> formatStateKey(blockId, s)));

                for (BlockState state : states) {
                    String recordJson = extractStateJson(blockId, state, state == defaultState);
                    if ("json".equals(format)) {
                        if (!firstState) {
                            writer.write(",\n");
                        }
                        writer.write(recordJson);
                        firstState = false;
                    } else {
                        writer.write(recordJson);
                        writer.write('\n');
                    }
                }
            }

            if ("json".equals(format)) {
                writer.write("\n]}\n");
            }
        }
    }

    private static BufferedWriter openWriter(Path outputPath) throws IOException {
        if (outputPath == null) {
            return new BufferedWriter(new OutputStreamWriter(System.out, StandardCharsets.UTF_8));
        }
        Path parent = outputPath.toAbsolutePath().getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }
        return Files.newBufferedWriter(outputPath, StandardCharsets.UTF_8);
    }

    private static String extractStateJson(String blockId, BlockState state, boolean isDefault) {
        String stateKey = formatStateKey(blockId, state);
        BlockGetter getter = new SingleStateBlockGetter(state);

        List<int[]> collisionBoxes = quantizeBoxes24(safeCollisionShape(state, getter));
        List<int[]> supportBoxes = quantizeBoxes24(safeSupportShape(state, getter));
        List<int[]> outlineBoxes = quantizeBoxes24(safeOutlineShape(state, getter));

        boolean openable = state.hasProperty(BlockStateProperties.OPEN);
        List<int[]> openCollisionBoxes = null;
        if (openable) {
            BlockState openState = state.setValue(BlockStateProperties.OPEN, Boolean.TRUE);
            BlockGetter openGetter = new SingleStateBlockGetter(openState);
            openCollisionBoxes = quantizeBoxes24(safeCollisionShape(openState, openGetter));
        }

        boolean[] sturdyFull = new boolean[6];
        boolean[] sturdyCenter = new boolean[6];
        boolean[] sturdyRigid = new boolean[6];
        for (int i = 0; i < FACE_ORDER.length; i++) {
            Direction dir = FACE_ORDER[i];
            sturdyFull[i] = safeIsFaceSturdy(state, getter, dir, SupportType.FULL);
            sturdyCenter[i] = safeIsFaceSturdy(state, getter, dir, SupportType.CENTER);
            sturdyRigid[i] = safeIsFaceSturdy(state, getter, dir, SupportType.RIGID);
        }

        List<String> supportTags = deriveSupportTags(
            state, collisionBoxes, openable, sturdyFull, sturdyRigid
        );

        StringBuilder sb = new StringBuilder(256);
        sb.append("{\"kind\":\"state\",\"blockId\":\"");
        sb.append(escapeJson(blockId));
        sb.append("\",\"stateKey\":\"");
        sb.append(escapeJson(stateKey));
        sb.append("\",\"defaultState\":");
        sb.append(isDefault ? "true" : "false");
        sb.append(",\"faceOrder\":[\"down\",\"up\",\"north\",\"south\",\"west\",\"east\"]");
        sb.append(",\"sturdyFaces\":");
        appendBoolArray(sb, sturdyFull);
        sb.append(",\"sturdyFacesByType\":{\"full\":");
        appendBoolArray(sb, sturdyFull);
        sb.append(",\"center\":");
        appendBoolArray(sb, sturdyCenter);
        sb.append(",\"rigid\":");
        appendBoolArray(sb, sturdyRigid);
        sb.append("},\"collisionBoxes24\":");
        appendBoxes(sb, collisionBoxes);
        if (openCollisionBoxes != null) {
            sb.append(",\"openCollisionBoxes24\":");
            appendBoxes(sb, openCollisionBoxes);
        }
        sb.append(",\"supportBoxes24\":");
        appendBoxes(sb, supportBoxes);
        sb.append(",\"outlineBoxes24\":");
        appendBoxes(sb, outlineBoxes);
        sb.append(",\"supportTags\":");
        appendStringArray(sb, supportTags);
        sb.append('}');
        return sb.toString();
    }

    private static VoxelShape safeCollisionShape(BlockState state, BlockGetter getter) {
        try {
            return state.getCollisionShape(getter, BlockPos.ZERO);
        } catch (RuntimeException ex) {
            return state.getCollisionShape(EmptyBlockGetter.INSTANCE, BlockPos.ZERO);
        }
    }

    private static VoxelShape safeSupportShape(BlockState state, BlockGetter getter) {
        try {
            return state.getBlockSupportShape(getter, BlockPos.ZERO);
        } catch (RuntimeException ex) {
            return state.getBlockSupportShape(EmptyBlockGetter.INSTANCE, BlockPos.ZERO);
        }
    }

    private static VoxelShape safeOutlineShape(BlockState state, BlockGetter getter) {
        try {
            return state.getShape(getter, BlockPos.ZERO);
        } catch (RuntimeException ex) {
            return state.getShape(EmptyBlockGetter.INSTANCE, BlockPos.ZERO);
        }
    }

    private static boolean safeIsFaceSturdy(
        BlockState state,
        BlockGetter getter,
        Direction dir,
        SupportType supportType
    ) {
        try {
            return state.isFaceSturdy(getter, BlockPos.ZERO, dir, supportType);
        } catch (RuntimeException ex) {
            return state.isFaceSturdy(EmptyBlockGetter.INSTANCE, BlockPos.ZERO, dir, supportType);
        }
    }

    private static List<int[]> quantizeBoxes24(VoxelShape shape) {
        if (shape == null || shape.isEmpty()) {
            return List.of();
        }
        List<AABB> aabbs = shape.toAabbs();
        List<int[]> boxes = new ArrayList<>(aabbs.size());
        Set<String> seen = new LinkedHashSet<>();
        for (AABB box : aabbs) {
            int x0 = clamp24((int) Math.round(box.minX * 16.0));
            int y0 = clamp24((int) Math.round(box.minY * 16.0));
            int z0 = clamp24((int) Math.round(box.minZ * 16.0));
            int x1 = clamp24((int) Math.round(box.maxX * 16.0));
            int y1 = clamp24((int) Math.round(box.maxY * 16.0));
            int z1 = clamp24((int) Math.round(box.maxZ * 16.0));
            if (x1 <= x0 || y1 <= y0 || z1 <= z0) {
                continue;
            }
            int[] arr = new int[] {x0, y0, z0, x1, y1, z1};
            String sig = Arrays.toString(arr);
            if (seen.add(sig)) {
                boxes.add(arr);
            }
        }
        boxes.sort((a, b) -> {
            for (int i = 0; i < 6; i++) {
                int cmp = Integer.compare(a[i], b[i]);
                if (cmp != 0) {
                    return cmp;
                }
            }
            return 0;
        });
        return boxes;
    }

    private static int clamp24(int v) {
        if (v < 0) {
            return 0;
        }
        if (v > 24) {
            return 24;
        }
        return v;
    }

    private static List<String> deriveSupportTags(
        BlockState state,
        List<int[]> collisionBoxes,
        boolean openable,
        boolean[] sturdyFull,
        boolean[] sturdyRigid
    ) {
        List<String> tags = new ArrayList<>();
        if (collisionBoxes.isEmpty()) {
            tags.add("passable");
        }
        if (openable) {
            tags.add("openable");
        }
        boolean hasTall = false;
        boolean fullCube = collisionBoxes.size() == 1
            && Arrays.equals(collisionBoxes.get(0), new int[] {0, 0, 0, 16, 16, 16});
        for (int[] box : collisionBoxes) {
            if (box[4] > 16) {
                hasTall = true;
                break;
            }
        }
        if (fullCube) {
            tags.add("full_cube_collision");
        }
        if (hasTall) {
            tags.add("tall_collision");
        }
        if (!collisionBoxes.isEmpty() && !hasTall && (sturdyFull[1] || sturdyRigid[1] || hasWalkableTop(collisionBoxes))) {
            tags.add("walkable_top");
        }
        if (!state.getFluidState().isEmpty()) {
            tags.add("fluid");
        }
        return tags;
    }

    private static boolean hasWalkableTop(List<int[]> collisionBoxes) {
        for (int[] box : collisionBoxes) {
            int dx = box[3] - box[0];
            int dz = box[5] - box[2];
            if (dx >= 8 && dz >= 8 && box[4] <= 16) {
                return true;
            }
        }
        return false;
    }

    private static String formatStateKey(String blockId, BlockState state) {
        if (state.getProperties().isEmpty()) {
            return blockId;
        }
        List<Property<?>> props = new ArrayList<>(state.getProperties());
        props.sort(Comparator.comparing(Property::getName));
        StringBuilder sb = new StringBuilder(blockId.length() + 32);
        sb.append(blockId).append('[');
        for (int i = 0; i < props.size(); i++) {
            if (i > 0) {
                sb.append(',');
            }
            Property<?> prop = props.get(i);
            sb.append(prop.getName()).append('=').append(getPropertyValueName(state, prop));
        }
        sb.append(']');
        return sb.toString();
    }

    private static <T extends Comparable<T>> String getPropertyValueName(
        BlockState state, Property<T> prop
    ) {
        return prop.getName(state.getValue(prop));
    }

    private static void appendBoolArray(StringBuilder sb, boolean[] values) {
        sb.append('[');
        for (int i = 0; i < values.length; i++) {
            if (i > 0) {
                sb.append(',');
            }
            sb.append(values[i] ? "true" : "false");
        }
        sb.append(']');
    }

    private static void appendBoxes(StringBuilder sb, List<int[]> boxes) {
        sb.append('[');
        for (int i = 0; i < boxes.size(); i++) {
            if (i > 0) {
                sb.append(',');
            }
            int[] b = boxes.get(i);
            sb.append('[')
                .append(b[0]).append(',')
                .append(b[1]).append(',')
                .append(b[2]).append(',')
                .append(b[3]).append(',')
                .append(b[4]).append(',')
                .append(b[5])
                .append(']');
        }
        sb.append(']');
    }

    private static void appendStringArray(StringBuilder sb, List<String> values) {
        sb.append('[');
        for (int i = 0; i < values.size(); i++) {
            if (i > 0) {
                sb.append(',');
            }
            sb.append('"').append(escapeJson(values.get(i))).append('"');
        }
        sb.append(']');
    }

    private static String escapeJson(String text) {
        StringBuilder out = new StringBuilder(text.length());
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            switch (c) {
                case '"' -> out.append("\\\"");
                case '\\' -> out.append("\\\\");
                case '\n' -> out.append("\\n");
                case '\r' -> out.append("\\r");
                case '\t' -> out.append("\\t");
                default -> {
                    if (c < 0x20) {
                        out.append(String.format("\\u%04x", (int) c));
                    } else {
                        out.append(c);
                    }
                }
            }
        }
        return out.toString();
    }

    private static final class SingleStateBlockGetter implements BlockGetter {
        private final BlockState target;

        private SingleStateBlockGetter(BlockState target) {
            this.target = target;
        }

        @Override
        public BlockEntity getBlockEntity(BlockPos pos) {
            return null;
        }

        @Override
        public BlockState getBlockState(BlockPos pos) {
            if (BlockPos.ZERO.equals(pos)) {
                return target;
            }
            return Blocks.AIR.defaultBlockState();
        }

        @Override
        public FluidState getFluidState(BlockPos pos) {
            return getBlockState(pos).getFluidState();
        }

        @Override
        public int getMinY() {
            return 0;
        }

        @Override
        public int getHeight() {
            return 16;
        }
    }
}
