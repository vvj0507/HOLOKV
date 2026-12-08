import { createConfigSchematics } from "@lmstudio/sdk";

export const globalConfigSchematics = createConfigSchematics()
  .field(
    "serverUrl",
    "string",
    {
      displayName: "HoloKV Local Server URL",
      subtitle: "Address of your local `python -m holokv.server` instance",
      placeholder: "http://127.0.0.1:8765",
    },
    "http://127.0.0.1:8765",
  )
  .build();

export const configSchematics = createConfigSchematics()
  .field(
    "holokvMode",
    "select",
    {
      displayName: "HoloKV Compression Mode",
      subtitle: "4.5-bit real uint8 packed KV cache mode (-71.88% KV VRAM)",
      options: [
        { value: "holokv_adaptive", displayName: "HoloKV-Adaptive (Dual-Trigger, Recommended)" },
        { value: "holokv_4bit", displayName: "HoloKV Full-4b (Maximum Fidelity)" },
        { value: "holokv_2bit", displayName: "HoloKV Base-2b (Minimum Bandwidth)" },
        { value: "full", displayName: "Full BF16 (Uncompressed Reference)" },
      ],
    },
    "holokv_adaptive",
  )
  .field(
    "temperature",
    "numeric",
    {
      displayName: "Temperature",
      slider: { min: 0.0, max: 1.5, step: 0.05 },
      min: 0.0,
      max: 2.0,
      precision: 2,
    },
    0.6,
  )
  .field(
    "topP",
    "numeric",
    {
      displayName: "Top-P",
      slider: { min: 0.1, max: 1.0, step: 0.05 },
      min: 0.05,
      max: 1.0,
      precision: 2,
    },
    0.95,
  )
  .field(
    "maxTokens",
    "numeric",
    {
      displayName: "Max New Tokens",
      int: true,
      min: 64,
      max: 32768,
      step: 256,
    },
    4096,
  )
  .field(
    "showTelemetry",
    "boolean",
    {
      displayName: "Show HoloKV VRAM Telemetry",
      subtitle: "Append a compact one-line KV VRAM & read-bit summary after each reply",
    },
    true,
  )
  .build();
