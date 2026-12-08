import type { PluginContext } from "@lmstudio/sdk";
import { configSchematics, globalConfigSchematics } from "./configSchematics";
import { generate } from "./generator";

export async function main(context: PluginContext) {
  context.withGlobalConfigSchematics(globalConfigSchematics);
  context.withConfigSchematics(configSchematics);
  context.withGenerator(generate);
}
