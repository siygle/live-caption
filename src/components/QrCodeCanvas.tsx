import { Canvas, Text, View } from "nsh";
import type { QrMatrixPayload } from "../types";

export interface QrCodeCanvasProps {
  matrix: () => QrMatrixPayload | null;
  size?: number;
}

/**
 * 使用 Native Shell 原生 `<Canvas>`（Windows Direct2D / macOS CoreGraphics）
 * 直接將 Rust 產生的 QR Code 矩陣繪製成銳利向量格點，無須外部圖片解碼。
 */
export function QrCodeCanvas(props: QrCodeCanvasProps) {
  const pixelSize = props.size ?? 176;

  return (
    <View
      style={{
        width: pixelSize,
        height: pixelSize,
        borderRadius: 12,
        backgroundColor: "#ffffff",
        padding: 8,
        alignItems: "center",
        justifyContent: "center",
      }}
    >
      <If
        when={props.matrix()}
        else={<Text style={{ fontSize: 11, color: "#64748b" }}>產生 QR Code 中…</Text>}
      >
        <Canvas
          style={{ width: pixelSize - 16, height: pixelSize - 16 }}
          draw={(ctx, bounds) => {
            const qr = props.matrix();
            ctx.fillStyle = "#ffffff";
            ctx.fillRect(0, 0, bounds.width, bounds.height);

            if (!qr || qr.size <= 0 || qr.modules.length !== qr.size * qr.size) {
              return;
            }

            const quietZone = 2;
            const totalModules = qr.size + quietZone * 2;
            const cell = Math.min(bounds.width, bounds.height) / totalModules;
            const offsetX = (bounds.width - cell * totalModules) / 2;
            const offsetY = (bounds.height - cell * totalModules) / 2;

            ctx.fillStyle = "#0f172a";
            for (let y = 0; y < qr.size; y++) {
              for (let x = 0; x < qr.size; x++) {
                if (qr.modules[y * qr.size + x] === 1) {
                  // 略微加寬 0.35pt 避免高 DPI 縮放產生細微白縫
                  ctx.fillRect(
                    offsetX + (x + quietZone) * cell,
                    offsetY + (y + quietZone) * cell,
                    cell + 0.35,
                    cell + 0.35,
                  );
                }
              }
            }
          }}
        />
      </If>
    </View>
  );
}
