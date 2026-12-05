import { Connection, Client } from '@temporalio/client';
import { loadClientConnectConfig } from '@temporalio/envconfig';
import { exaResearchAgent } from './workflows';
import { nanoid } from 'nanoid';

async function run() {
  const question = process.argv.slice(2).join(' ') || 'How do Temporal Activity heartbeats detect a crashed Worker?';

  const config = loadClientConnectConfig();
  const connection = await Connection.connect(config.connectionOptions);
  const client = new Client({ connection, namespace: config.namespace });

  const handle = await client.workflow.start(exaResearchAgent, {
    taskQueue: 'exa-research',
    args: [question],
    workflowId: 'exa-research-' + nanoid(),
  });

  console.log(`Started workflow ${handle.workflowId}`);
  const { answer, sources } = await handle.result();
  console.log(`\n${answer}\n`);
  sources.forEach((url, i) => console.log(`[${i + 1}] ${url}`));
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
