import type {
  Chat,
  GeneratorController,
  LLMPredictionFragmentReasoningType,
} from "@lmstudio/sdk";
import { configSchematics, globalConfigSchematics } from "./configSchematics";

interface OpenAIMessage {
  role: "system" | "user" | "assistant" | "tool";
  content: string;
}

interface HoloKVStats {
  mode?: string;
  context_tokens?: number;
  actual_kv_mb?: number;
  bf16_kv_mb?: number;
  saved_kv_mb?: number;
  vram_reduction_pct?: number;
  mean_read_bits?: number;
  generated_tokens?: number;
  tokens_per_sec?: number;
}

interface StreamChunk {
  choices?: Array<{
    delta?: { content?: string };
    finish_reason?: string | null;
  }>;
  holokv_stats?: HoloKVStats;
}

/**
 * Splits a streaming text delta into LM Studio native reasoning vs. answer fragments
 * whenever `<think>` / `</think>` tags appear in Long-CoT model outputs.
 */
class ThinkTagSplitter {
  private inThink = false;
  private carry = "";

  feed(
    chunk: string,
    emit: (text: string, reasoningType: LLMPredictionFragmentReasoningType) => void,
  ): void {
    this.carry += chunk;
    while (this.carry.length > 0) {
      const targetTag = this.inThink ? "</think>" : "<think>";
      const idx = this.carry.indexOf(targetTag);
      if (idx !== -1) {
        const before = this.carry.slice(0, idx);
        if (before.length > 0) {
          emit(before, this.inThink ? "reasoning" : "none");
        }
        emit(targetTag, this.inThink ? "reasoningEndTag" : "reasoningStartTag");
        this.inThink = !this.inThink;
        this.carry = this.carry.slice(idx + targetTag.length);
        continue;
      }

      // Hold back any trailing prefix that could be the start of <think> or </think>
      let keep = 0;
      const maxCheck = Math.min(this.carry.length, targetTag.length - 1);
      for (let len = maxCheck; len >= 1; len--) {
        if (targetTag.startsWith(this.carry.slice(this.carry.length - len))) {
          keep = len;
          break;
        }
      }
      const flushLen = this.carry.length - keep;
      if (flushLen > 0) {
        emit(this.carry.slice(0, flushLen), this.inThink ? "reasoning" : "none");
        this.carry = this.carry.slice(flushLen);
      }
      break;
    }
  }

  flush(
    emit: (text: string, reasoningType: LLMPredictionFragmentReasoningType) => void,
  ): void {
    if (this.carry.length > 0) {
      emit(this.carry, this.inThink ? "reasoning" : "none");
      this.carry = "";
    }
  }
}

export async function generate(
  ctl: GeneratorController,
  history: Chat,
): Promise<void> {
  const globalCfg = ctl.getGlobalPluginConfig(globalConfigSchematics);
  const chatCfg = ctl.getPluginConfig(configSchematics);

  const serverUrl = globalCfg.get("serverUrl").replace(/\/+$/, "");
  const holokvMode = chatCfg.get("holokvMode");
  const temperature = chatCfg.get("temperature");
  const topP = chatCfg.get("topP");
  const maxTokens = chatCfg.get("maxTokens");
  const showTelemetry = chatCfg.get("showTelemetry");

  const messages: OpenAIMessage[] = history.getMessagesArray().map((msg) => ({
    role: msg.getRole(),
    content: msg.getText(),
  }));

  let response: Response;
  try {
    response = await fetch(`${serverUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        messages,
        temperature,
        top_p: topP,
        max_tokens: maxTokens,
        stream: true,
        holokv_mode: holokvMode,
      }),
      signal: ctl.abortSignal,
    });
  } catch (err) {
    if (ctl.abortSignal.aborted) {
      return;
    }
    const detail = err instanceof Error ? err.message : String(err);
    ctl.fragmentGenerated(
      `[HoloKV Bridge] Cannot connect to local HoloKV server at \`${serverUrl}\` (${detail}).\n\n` +
        `Please start your local HoloKV backend first:\n` +
        "```bash\n" +
        "python -m holokv.server --model <your-9b-model-id> --load-in-4bit --port 8765\n" +
        "```\n",
    );
    return;
  }

  if (!response.ok || !response.body) {
    const errText = await response.text().catch(() => "");
    ctl.fragmentGenerated(
      `[HoloKV Bridge] Server returned HTTP ${response.status}: ${errText || response.statusText}`,
    );
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  const splitter = new ThinkTagSplitter();
  let sseBuffer = "";
  let finalStats: HoloKVStats | undefined;

  const emitFragment = (
    text: string,
    reasoningType: LLMPredictionFragmentReasoningType,
  ) => {
    ctl.fragmentGenerated(text, { reasoningType });
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }
      sseBuffer += decoder.decode(value, { stream: true });

      const lines = sseBuffer.split(/\r?\n/);
      sseBuffer = lines.pop() ?? "";

      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line.startsWith("data:")) {
          continue;
        }
        const payload = line.slice(5).trim();
        if (payload === "[DONE]") {
          continue;
        }
        let parsed: StreamChunk;
        try {
          parsed = JSON.parse(payload) as StreamChunk;
        } catch {
          continue;
        }
        const delta = parsed.choices?.[0]?.delta?.content;
        if (delta) {
          splitter.feed(delta, emitFragment);
        }
        if (parsed.holokv_stats) {
          finalStats = parsed.holokv_stats;
        }
      }
    }
  } finally {
    splitter.flush(emitFragment);
    reader.releaseLock();
  }

  if (showTelemetry && finalStats && !ctl.abortSignal.aborted) {
    const kvMb = finalStats.actual_kv_mb ?? 0;
    const bfMb = finalStats.bf16_kv_mb ?? 0;
    const redPct = finalStats.vram_reduction_pct ?? 0;
    const readB = finalStats.mean_read_bits ?? 0;
    const tps = finalStats.tokens_per_sec ?? 0;
    const ctx = finalStats.context_tokens ?? 0;
    const modeName = finalStats.mode ?? holokvMode;
    ctl.fragmentGenerated(
      `\n\n---\n*HoloKV (${modeName}) | Ctx: ${ctx} tok | KV VRAM: ${kvMb} MB vs ${bfMb} MB BF16 (-${redPct}%) | Read: ${readB} b/elem | ${tps} tok/s*`,
      { reasoningType: "none" },
    );
  }
}
