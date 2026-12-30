import { Canvas, Text, View } from "nsh";

export interface AudioMeterCanvasProps {
  level: () => number;
  speechDetected: () => boolean;
  running: () => boolean;
}

/**
 * 原生 `<Canvas>` 即時輸入音量分節表（支援外部錄音介面／混音器訊號監測）
 */
export function AudioMeterCanvas(props: AudioMeterCanvasProps) {
  return (
    <View style={{ flexDirection: "row", alignItems: "center", gap: 10 }}>
      <View
        style={{
          width: 10,
          height: 10,
          borderRadius: 5,
          backgroundColor: !props.running()
            ? "#64748b"
            : props.speechDetected()
              ? "#22c55e"
              : "#38bdf8",
        }}
      />
      <Canvas
        style={{ flex: 1, height: 14 }}
        draw={(ctx, size) => {
          const level = Math.max(0, Math.min(1, props.level()));
          const active = props.running();
          const bars = 28;
          const gap = 3;
          const barW = Math.max(2, (size.width - gap * (bars - 1)) / bars);

          ctx.clearRect(0, 0, size.width, size.height);
          for (let i = 0; i < bars; i++) {
            const threshold = (i + 1) / bars;
            const lit = active && level >= threshold * 0.92;
            if (!lit) {
              ctx.fillStyle = "#334155";
            } else if (i >= bars - 4) {
              ctx.fillStyle = "#ef4444";
            } else if (i >= bars - 9) {
              ctx.fillStyle = "#f59e0b";
            } else {
              ctx.fillStyle = "#22c55e";
            }
            ctx.fillRect(i * (barW + gap), 1, barW, size.height - 2);
          }
        }}
      />
      <Text class="text-muted-foreground" style={{ fontSize: 12, width: 64, textAlign: "right" }}>
        {!props.running()
          ? "未收音"
          : props.speechDetected()
            ? "偵測人聲"
            : "靜音待機"}
      </Text>
    </View>
  );
}
