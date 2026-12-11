<!-- 
description: Call an LLM from a durable Temporal Workflow in Python using the OpenAI API library.
tags: [foundations, python, openai]
priority: 999
-->

# Hello world

This is a simple example showing how to call an LLM from Temporal using the [OpenAI Python API library](https://github.com/openai/openai-python).

Being an external API call, the LLM invocation happens in a Temporal Activity.

This recipe highlights three key design decisions:

- A generic Activity for invoking an LLM API. This Activity can be re-used with different arguments throughout your codebase.
- Configuring the Temporal client with a `dataconverter` to allow serialization of Pydantic types.
- Retries are handled by Temporal and not by the underlying libraries such as the OpenAI client. This is important because if you leave the client retries on they can interfere with correct and durable error handling and recovery.

## Create the Activity

We create a wrapper for the `create` method of the `AsyncOpenAI` client object.
This is a generic Activity that invokes the OpenAI LLM.

We set `max_retries=0` when creating the `AsyncOpenAI` client.
This moves the responsibility for retries from the OpenAI client to Temporal.

In this implementation, we include only the `instructions` and `input` argument, but it could be extended to others.

*File: activities/openai_responses.py*

<!--SNIPSTART:file activities/openai_responses.py-->
```python
from dataclasses import dataclass

from openai import AsyncOpenAI
from openai.types.responses import Response
from temporalio import activity


# Temporal best practice: Create a data structure to hold the request parameters.
@dataclass
class OpenAIResponsesRequest:
    model: str
    instructions: str
    input: str

@activity.defn
async def create(request: OpenAIResponsesRequest) -> Response:
    # Temporal best practice: Disable retry logic in OpenAI API client library.
    client = AsyncOpenAI(max_retries=0)

    try:
        resp = await client.responses.create(
            model=request.model,
            instructions=request.instructions,
            input=request.input,
            timeout=15,
        )
        return resp
    finally:
        await client.close()
```
<!--SNIPEND-->

## Create the Workflow

In this example, we take the user input and generate a response in haiku format, using the OpenAI Responses Activity. The
Workflow returns `result.output_text` from the OpenAI `Response`.

As per usual, the Activity retry configuration is set here in the Workflow. In this case, a retry policy is not specified
so the default retry policy is used (exponential backoff with 1s initial interval, 2.0 backoff coefficient, max interval
100× initial, unlimited attempts, no non-retryable errors).

The Activity module is imported inside `workflow.unsafe.imports_passed_through()`. Importing it pulls in the OpenAI
client and, through it, `httpx`, which touches modules that the Workflow sandbox restricts at import time. Activity code
runs outside the sandbox, so passing the module through is safe.

*File: workflows/hello_world_workflow.py*

<!--SNIPSTART:file workflows/hello_world_workflow.py-->
```python
from datetime import timedelta

from temporalio import workflow

with workflow.unsafe.imports_passed_through():
    from activities import openai_responses


@workflow.defn
class HelloWorld:
    @workflow.run
    async def run(self, input: str) -> str:
        system_instructions = "You only respond in haikus."
        result = await workflow.execute_activity(
            openai_responses.create,
            openai_responses.OpenAIResponsesRequest(
                model="gpt-4o-mini",
                instructions=system_instructions,
                input=input,
            ),
            start_to_close_timeout=timedelta(seconds=30),
        )
        return result.output_text
 
```
<!--SNIPEND-->

## Create the Worker

Create the process for executing Activities and Workflows.
We configure the Temporal client with `pydantic_data_converter` so Temporal can serialize/deserialize output of the OpenAI SDK.

*File: worker.py*

<!--SNIPSTART:file worker.py-->
```python
import asyncio

from temporalio.client import Client
from temporalio.contrib.pydantic import pydantic_data_converter
from temporalio.envconfig import ClientConfig
from temporalio.worker import Worker

from activities import openai_responses
from workflows.hello_world_workflow import HelloWorld


async def main():
    config = ClientConfig.load_client_connect_config()
    config.setdefault("target_host", "localhost:7233")
    client = await Client.connect(
        **config,
        data_converter=pydantic_data_converter,
    )

    worker = Worker(
        client,
        task_queue="hello-world-python-task-queue",
        workflows=[
            HelloWorld,
        ],
        activities=[
            openai_responses.create,
        ],
    )
    await worker.run()


if __name__ == "__main__":
    asyncio.run(main())
```
<!--SNIPEND-->

## Create the Workflow Starter

The starter script submits the Workflow to Temporal for execution, then waits for the result and prints it out.
It uses the `pydantic_data_converter` to match the Worker configuration.

*File: start_workflow.py*

<!--SNIPSTART:file start_workflow.py-->
```python
import asyncio

from temporalio.client import Client
from temporalio.contrib.pydantic import pydantic_data_converter
from temporalio.envconfig import ClientConfig

from workflows.hello_world_workflow import HelloWorld


async def main():
    config = ClientConfig.load_client_connect_config()
    config.setdefault("target_host", "localhost:7233")
    client = await Client.connect(
        **config,
        data_converter=pydantic_data_converter,
    )

    # Submit the Hello World workflow for execution
    result = await client.execute_workflow(
        HelloWorld.run,
        "Tell me about recursion in programming.",
        id="my-workflow-id-2",
        task_queue="hello-world-python-task-queue",
    )
    print(f"Result: {result}")


if __name__ == "__main__":
    asyncio.run(main())
```
<!--SNIPEND-->

## Run the recipe

Start the Temporal Dev Server:

```bash
temporal server start-dev
```

Run the worker:

```bash
uv run worker.py
```

Start execution:

```bash
uv run start_workflow.py
```

## Connect to Temporal Cloud

This recipe connects to Temporal using [environment configuration](https://docs.temporal.io/develop/environment-configuration). With nothing configured, it connects to a local Temporal Service at `localhost:7233`.

To run it against Temporal Cloud, save your connection details as a profile with the Temporal CLI:

```bash
temporal config set --profile cloud --prop address --value "<your Temporal Cloud endpoint>"
temporal config set --profile cloud --prop namespace --value "<your Namespace>"
temporal config set --profile cloud --prop api_key --value "<your API key>"
```

Select the profile in each terminal you use for the recipe, and check that it connects:

```bash
export TEMPORAL_PROFILE=cloud
temporal workflow count
```

To authenticate with mTLS certificates instead of an API key, see [environment configuration](https://docs.temporal.io/develop/environment-configuration).
