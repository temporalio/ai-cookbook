import { NativeConnection, Worker } from '@temporalio/worker';
import { loadClientConnectConfig } from '@temporalio/envconfig';
import * as activities from './activities';
import { AiSdkPlugin } from '@temporalio/vercel-ai-sdk';
import { createAnthropic } from '@ai-sdk/anthropic';

async function run() {
  const config = loadClientConnectConfig();
  const connection = await NativeConnection.connect(config.connectionOptions);
  // Reads ANTHROPIC_API_KEY. Model calls run in the plugin's invokeModel Activity, on this Worker.
  const anthropic = createAnthropic();
  const worker = await Worker.create({
    plugins: [new AiSdkPlugin({ modelProvider: anthropic })],
    connection,
    namespace: config.namespace,
    taskQueue: 'exa-research',
    workflowsPath: require.resolve('./workflows'),
    activities,
  });
  await worker.run();
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
