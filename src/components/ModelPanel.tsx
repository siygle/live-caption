import { Scroll, Text, View } from "nsh";
import { Progress } from "nsh/base";
import type { HardwareReport, ModelStatus } from "../types";
import { InteractiveButton } from "./InteractiveButton";

export interface ModelPanelProps {
  models: () => ModelStatus[];
  modelsDir: () => string;
  hardware: () => HardwareReport | null;
  onDownload: (packId: string) => void;
  onRefresh: () => void;
  onClose: () => void;
}

export function ModelPanel(props: ModelPanelProps) {
  return (
    <View
      class="bg-card border-border"
      style={{
        flex: 1,
        borderRadius: 12,
        borderWidth: 1,
        padding: 16,
        gap: 12,
      }}
    >
      <View style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
        <View style={{ gap: 2, flex: 1 }}>
          <Text class="text-foreground" style={{ fontSize: 17, fontWeight: "700" }}>
            開源模型與硬體環境管理（零外部依賴）
          </Text>
          <Text class="text-muted-foreground" style={{ fontSize: 12 }}>
            所有模型皆直接於本機進程內執行，無須安裝 Ollama 或 Python。目錄：{props.modelsDir()}
          </Text>
        </View>
        <View style={{ flexDirection: "row", gap: 8 }}>
          <InteractiveButton variant="secondary" onPress={props.onRefresh}>
            <Text style={{ color: "#f8fafc", fontSize: 12, fontWeight: "600" }}>
              重新掃描
            </Text>
          </InteractiveButton>
          <InteractiveButton variant="primary" onPress={props.onClose}>
            <Text style={{ color: "#ffffff", fontSize: 12, fontWeight: "700" }}>
              返回主控台
            </Text>
          </InteractiveButton>
        </View>
      </View>

      <If when={props.hardware()}>
        {(hw) => (
          <View
            class="bg-muted border-border"
            style={{ borderRadius: 10, borderWidth: 1, padding: 12, gap: 4 }}
          >
            <Text class="text-foreground" style={{ fontSize: 13, fontWeight: "700" }}>
              自動偵測硬體環境：{hw().os} / {hw().arch}（{hw().cpu_cores} 核心）
            </Text>
            <Text class="text-muted-foreground" style={{ fontSize: 12 }}>
              GPU 裝置：{hw().detected_gpus.join("、")}
            </Text>
            <Text class="text-muted-foreground" style={{ fontSize: 12 }}>
              ASR 後端：{hw().asr_provider} ｜ 內嵌翻譯後端：{hw().llm_backend}
            </Text>
          </View>
        )}
      </If>

      <Scroll style={{ flex: 1 }} contentStyle={{ gap: 10, paddingBottom: 12 }}>
        <Each of={props.models()} key={(m) => m.id}>
          {(m) => {
            const pct = () => Math.round(m().download_progress * 100);
            return (
              <View
                class="bg-background border-border"
                style={{
                  borderRadius: 10,
                  borderWidth: 1,
                  padding: 12,
                  gap: 8,
                }}
              >
                <View style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between", gap: 10 }}>
                  <View style={{ flex: 1, gap: 2 }}>
                    <Text class="text-foreground" style={{ fontSize: 14, fontWeight: "700" }}>
                      {m().name}
                    </Text>
                    <Text class="text-muted-foreground" style={{ fontSize: 12 }}>
                      {m().description}（約 {m().size_hint}）
                    </Text>
                  </View>

                  <If
                    when={m().installed}
                    else={
                      <InteractiveButton
                        variant="primary"
                        disabled={m().downloading}
                        onPress={() => props.onDownload(m().id)}
                      >
                        <Text style={{ color: "#ffffff", fontSize: 12, fontWeight: "700" }}>
                          {m().downloading ? `下載中 ${pct()}%` : "一鍵下載"}
                        </Text>
                      </InteractiveButton>
                    }
                  >
                    <View
                      style={{
                        backgroundColor: "#14532d",
                        borderColor: "#22c55e",
                        borderWidth: 1,
                        paddingHorizontal: 10,
                        paddingVertical: 5,
                        borderRadius: 999,
                      }}
                    >
                      <Text style={{ color: "#bbf7d0", fontSize: 12, fontWeight: "700" }}>
                        ✓ 已就緒
                      </Text>
                    </View>
                  </If>
                </View>

                <If when={m().downloading}>
                  <Progress
                    value={pct()}
                    trackClass="h-2 rounded-full bg-muted overflow-hidden"
                    indicatorClass="h-2 bg-primary rounded-full"
                  />
                </If>
              </View>
            );
          }}
        </Each>
      </Scroll>
    </View>
  );
}
