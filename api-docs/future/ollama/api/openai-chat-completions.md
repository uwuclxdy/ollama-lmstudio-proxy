---
agent:
  instructions: Use this search API to find relevant content across this site with keywords or natural-language queries, instead of crawling individual pages. Results are returned in Markdown.
  endpoint: https://docs.ollama.com/.well-known/search?q={query}
  method: GET
  documentation: https://developers.cloudflare.com/ai-search/how-to/search-for-agents/
---

> ## Documentation Index
> Fetch the complete documentation index at: https://docs.ollama.com/llms.txt
> Use this file to discover all available pages before exploring further.

# Create an OpenAI-compatible chat completion

> Generate a reply to chat messages

For direct cloud requests, send an Ollama bearer API key. The local server requires no API key.

See the [OpenAI compatibility guide](https://docs.ollama.com/api/openai-compatibility.md) for supported features.

See the [Errors guide](https://docs.ollama.com/api/errors.md) for other HTTP statuses.


## OpenAPI

````yaml /openapi.yaml post /v1/chat/completions
openapi: 3.1.0
info:
  title: Ollama API
  version: 0.1.0
  license:
    name: MIT
    url: https://opensource.org/licenses/MIT
  description: |
    OpenAPI specification for the Ollama HTTP API
servers:
  - url: http://localhost:11434
    description: Ollama
security: []
paths:
  /v1/chat/completions:
    post:
      summary: Create a chat completion
      description: Generate a reply to chat messages
      operationId: openaiCreateChatCompletion
      requestBody:
        required: true
        content:
          application/json:
            schema:
              $ref: '#/components/schemas/OpenAIChatCompletionRequest'
            examples:
              text:
                summary: Plain text
                value:
                  model: gemma4:31b
                  messages:
                    - role: user
                      content: Say hello in one sentence.
              tools:
                summary: Tool calling
                value:
                  model: gemma4:31b
                  messages:
                    - role: user
                      content: What is the weather in Paris?
                  tools:
                    - type: function
                      function:
                        name: get_weather
                        description: Get the current weather for a city.
                        parameters:
                          type: object
                          properties:
                            city:
                              type: string
                          required:
                            - city
              image:
                summary: Image input
                value:
                  model: gemma4:31b
                  messages:
                    - role: user
                      content:
                        - type: text
                          text: What color is this square?
                        - type: image_url
                          image_url:
                            url: >-
                              data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAKElEQVR4nO3NsQ0AAAzCMP5/un0CNkuZ41wybXsHAAAAAAAAAAAAxR4yw/wuPL6QkAAAAABJRU5ErkJggg==
              structured_output:
                summary: Structured output
                value:
                  model: gemma4:31b
                  messages:
                    - role: user
                      content: Return the capital of France in the answer field.
                  response_format:
                    type: json_schema
                    json_schema:
                      schema:
                        type: object
                        properties:
                          answer:
                            type: string
                        required:
                          - answer
      responses:
        '200':
          description: A chat completion or a stream of completion chunks
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/OpenAIChatCompletionResponse'
              example:
                id: chatcmpl-example
                object: chat.completion
                created: 1780000000
                model: gemma4:31b
                choices:
                  - index: 0
                    message:
                      role: assistant
                      content: Hello there!
                    finish_reason: stop
                usage:
                  prompt_tokens: 12
                  completion_tokens: 4
                  total_tokens: 16
            text/event-stream:
              schema:
                type: string
                description: >
                  With `stream: true`, `data:` lines contain JSON
                  chat.completion.chunk objects.

                  Read message updates from `choices[].delta`. A successful
                  stream ends with `data: [DONE]`.
              example: >
                data:
                {"id":"chatcmpl-example","object":"chat.completion.chunk","created":1780000000,"model":"gemma4:31b","choices":[{"index":0,"delta":{"role":"assistant","content":"Hello
                there!"},"finish_reason":null}]}


                data:
                {"id":"chatcmpl-example","object":"chat.completion.chunk","created":1780000000,"model":"gemma4:31b","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}


                data: [DONE]
        '400':
          description: Invalid request or unsupported model capability.
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/OpenAIGenerationHTTPError'
              example:
                error:
                  message: '[] is too short - ''messages'''
                  type: invalid_request_error
                  param: null
                  code: null
        '404':
          $ref: '#/components/responses/OpenAIGenerationNotFound'
      security:
        - {}
        - bearerAuth: []
      servers:
        - url: http://localhost:11434
          description: Ollama
        - url: https://ollama.com
          description: Ollama's cloud
      x-codeSamples:
        - lang: bash
          label: Local chat
          source: |
            curl http://localhost:11434/v1/chat/completions \
              -H 'Content-Type: application/json' \
              -d '{
              "model": "gemma4:31b",
              "messages": [
                {
                  "role": "user",
                  "content": "Say hello in one sentence."
                }
              ]
            }'
        - lang: bash
          label: Cloud chat
          source: |
            curl https://ollama.com/v1/chat/completions \
              -H "Authorization: Bearer $OLLAMA_API_KEY" \
              -H 'Content-Type: application/json' \
              -d '{
              "model": "gemma4:31b",
              "messages": [
                {
                  "role": "user",
                  "content": "Say hello in one sentence."
                }
              ]
            }'
        - lang: bash
          label: Tool calling
          source: |
            curl http://localhost:11434/v1/chat/completions \
              -H 'Content-Type: application/json' \
              -d '{
              "model": "gemma4:31b",
              "messages": [
                {
                  "role": "user",
                  "content": "What is the weather in Paris?"
                }
              ],
              "tools": [
                {
                  "type": "function",
                  "function": {
                    "name": "get_weather",
                    "description": "Get the current weather for a city.",
                    "parameters": {
                      "type": "object",
                      "properties": {
                        "city": {
                          "type": "string"
                        }
                      },
                      "required": [
                        "city"
                      ]
                    }
                  }
                }
              ]
            }'
        - lang: bash
          label: Image input
          source: |
            curl http://localhost:11434/v1/chat/completions \
              -H 'Content-Type: application/json' \
              -d '{
              "model": "gemma4:31b",
              "messages": [
                {
                  "role": "user",
                  "content": [
                    {
                      "type": "text",
                      "text": "What color is this square?"
                    },
                    {
                      "type": "image_url",
                      "image_url": {
                        "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAKElEQVR4nO3NsQ0AAAzCMP5/un0CNkuZ41wybXsHAAAAAAAAAAAAxR4yw/wuPL6QkAAAAABJRU5ErkJggg=="
                      }
                    }
                  ]
                }
              ]
            }'
        - lang: bash
          label: Structured output
          source: |
            curl http://localhost:11434/v1/chat/completions \
              -H 'Content-Type: application/json' \
              -d '{
              "model": "gemma4:31b",
              "messages": [
                {
                  "role": "user",
                  "content": "Return the capital of France in the answer field."
                }
              ],
              "response_format": {
                "type": "json_schema",
                "json_schema": {
                  "schema": {
                    "type": "object",
                    "properties": {
                      "answer": {
                        "type": "string"
                      }
                    },
                    "required": [
                      "answer"
                    ]
                  }
                }
              }
            }'
components:
  schemas:
    OpenAIChatCompletionRequest:
      allOf:
        - $ref: '#/components/schemas/OpenAIGenerationOptions'
        - type: object
          required:
            - model
            - messages
          properties:
            model:
              type: string
              description: Name of the model to use for the chat completion.
            messages:
              type: array
              description: >-
                Conversation history in order, ending with the message to
                answer.
              items:
                type: object
                required:
                  - role
                properties:
                  role:
                    type: string
                    description: >-
                      Role of the sender. Common roles are system, user,
                      assistant, and tool. Support for additional roles depends
                      on the model.
                    examples:
                      - system
                      - user
                      - assistant
                      - tool
                  content:
                    description: Text, multimodal parts, or null for a tool call
                    oneOf:
                      - type: 'null'
                      - type: string
                      - type: array
                        items:
                          $ref: '#/components/schemas/OpenAIChatContentPart'
                  name:
                    type: string
                    description: >-
                      Optional name for the sender. For a tool result, this can
                      identify the function that produced it.
                  reasoning:
                    type: string
                    description: >-
                      Reasoning text from an earlier assistant message, when
                      available.
                  tool_calls:
                    type: array
                    description: Tool calls emitted by an earlier assistant message.
                    items:
                      $ref: '#/components/schemas/OpenAIChatToolCall'
                  tool_call_id:
                    type: string
                    description: >-
                      ID of the assistant tool call answered by this tool
                      message.
            max_completion_tokens:
              type:
                - integer
                - 'null'
              description: >-
                Maximum number of generated tokens, including reasoning. A
                positive value takes precedence over `max_tokens`. Otherwise the
                server uses `max_tokens` when supplied.
            response_format:
              type: object
              description: >-
                Request plain text, a JSON object, or output that conforms to a
                JSON schema.
              required:
                - type
              properties:
                type:
                  type: string
                  description: >-
                    Output format. Use text for plain text, json_object for
                    JSON, or json_schema to supply a schema.
                  enum:
                    - text
                    - json_object
                    - json_schema
                json_schema:
                  type: object
                  description: >-
                    Schema configuration used when type is json_schema. The
                    local server uses the schema field.
                  properties:
                    schema:
                      type: object
                      description: JSON Schema the generated output should conform to.
            tools:
              type: array
              description: Functions the model can choose to call.
              items:
                type: object
                required:
                  - type
                  - function
                properties:
                  type:
                    const: function
                    description: >-
                      Type of tool definition. Use function for a client-defined
                      function.
                  function:
                    $ref: '#/components/schemas/OpenAIGenerationFunction'
                    description: Name, description, and argument schema for the function.
            reasoning_effort:
              type: string
              description: >-
                Reasoning effort for models that support it. Values are
                model-dependent. The reasoning object takes precedence whenever
                it is present.
            reasoning:
              type: object
              description: >-
                Reasoning settings for a model. This object takes precedence
                over reasoning_effort.
              properties:
                effort:
                  type: string
                  description: >-
                    Model-defined reasoning level or a supported compatibility
                    alias. Omit this field to use the model's default.
            logprobs:
              type: boolean
              description: Request token log probabilities where supported
            top_logprobs:
              type: integer
              description: >-
                Number of alternative token log probabilities to return where
                supported
    OpenAIChatCompletionResponse:
      type: object
      required:
        - id
        - object
        - created
        - model
        - choices
      properties:
        id:
          type: string
          description: Unique identifier for the chat completion.
        object:
          const: chat.completion
          description: Object type. The value is chat.completion.
        created:
          type: integer
          description: Unix time in seconds
        model:
          type: string
          description: Name of the model that generated the completion.
        system_fingerprint:
          type:
            - string
            - 'null'
          description: Backend fingerprint reported by the server, when available.
        choices:
          type: array
          description: Generated chat completions.
          items:
            type: object
            required:
              - index
              - message
              - finish_reason
            properties:
              index:
                type: integer
                description: Zero-based position of the choice.
              message:
                type: object
                description: >-
                  Assistant message with generated text, reasoning, or tool
                  calls.
                required:
                  - role
                  - content
                properties:
                  role:
                    const: assistant
                    description: Role of the generated message. The value is assistant.
                  content:
                    type:
                      - string
                      - 'null'
                    description: >-
                      Text generated by the model. Read tool_calls when the
                      model requests a function.
                  reasoning:
                    type: string
                    description: >-
                      Reasoning text returned by a model that exposes its
                      thinking.
                  tool_calls:
                    type: array
                    description: Function calls requested by the model.
                    items:
                      $ref: '#/components/schemas/OpenAIChatToolCall'
              finish_reason:
                type:
                  - string
                  - 'null'
                description: >-
                  Why the choice ended. Common values are stop for normal
                  completion, length for a token limit, and tool_calls for
                  requested functions. The value can be null when no reason was
                  reported.
              logprobs:
                type:
                  - object
                  - 'null'
                description: >-
                  Log probabilities for generated tokens, when requested and
                  available.
        usage:
          $ref: '#/components/schemas/OpenAIGenerationUsage'
    OpenAIGenerationHTTPError:
      oneOf:
        - $ref: '#/components/schemas/OpenAIGenerationError'
        - $ref: '#/components/schemas/ErrorResponse'
    OpenAIGenerationOptions:
      type: object
      properties:
        stream:
          type: boolean
          description: Return incremental results as server-sent events.
          default: false
        stream_options:
          type: object
          description: Control what the server sends when streaming.
          properties:
            include_usage:
              type: boolean
              default: false
              description: Include a final usage chunk when streaming
        max_tokens:
          type: integer
          description: Maximum number of tokens to generate.
        seed:
          type: integer
          description: >-
            Seed for sampling locally. Reuse it with the same request and model
            settings for reproducible output.
        stop:
          description: A string or list of strings that stop generation when matched.
          oneOf:
            - type: string
            - type: array
              items:
                type: string
        temperature:
          type: number
          description: Sampling temperature. Higher values make output more random.
        top_p:
          type: number
          description: >-
            Sample from tokens whose cumulative probability reaches this
            threshold.
        frequency_penalty:
          type: number
          description: >-
            Adjust how strongly the model avoids tokens it has already used,
            based on how often they occur.
        presence_penalty:
          type: number
          description: Adjust how strongly the model avoids tokens it has already used.
    OpenAIChatContentPart:
      type: object
      required:
        - type
      properties:
        type:
          type: string
          description: >-
            Use text or image_url for text and image inputs. Supported
            audio-input models can accept input_audio.
        text:
          type: string
          description: Text to send when the content part has type text.
        image_url:
          description: Base64 image data URL, optionally inside a url field
          oneOf:
            - type: string
            - type: object
              required:
                - url
              properties:
                url:
                  type: string
                  description: >-
                    Base64 image data URL. The local server accepts JPEG, PNG,
                    and WebP data URLs and rejects remote HTTP or HTTPS URLs.
        input_audio:
          type: object
          description: Base64 audio input for a model that supports audio.
          required:
            - data
          properties:
            data:
              type: string
              description: Audio bytes encoded as base64.
              contentEncoding: base64
    OpenAIChatToolCall:
      type: object
      properties:
        id:
          type: string
          description: >-
            Tool call identifier. Use it as tool_call_id in a later tool
            message.
        index:
          type: integer
          description: Zero-based position of the call in the list of tool calls.
        type:
          const: function
          description: Type of tool call. The value is function.
        function:
          type: object
          description: Function name and JSON-encoded arguments.
          properties:
            name:
              type: string
              description: Name of the function the model wants to call.
            arguments:
              type: string
              description: JSON-encoded arguments
    OpenAIGenerationFunction:
      type: object
      required:
        - name
      properties:
        name:
          type: string
          description: Name the model uses to call the function.
        description:
          type: string
          description: Tell the model what the function does and when to use it.
        parameters:
          type: object
          description: JSON Schema for the function's arguments
    OpenAIGenerationUsage:
      type: object
      required:
        - prompt_tokens
        - completion_tokens
        - total_tokens
      properties:
        prompt_tokens:
          type: integer
          description: Number of input tokens in the prompt.
        completion_tokens:
          type: integer
          description: Number of tokens generated by the model.
        total_tokens:
          type: integer
          description: Sum of prompt and completion tokens.
        prompt_tokens_details:
          type: object
          description: Additional information about prompt token usage, when available.
          properties:
            cached_tokens:
              type: integer
              description: Number of prompt tokens reused from cache.
    OpenAIGenerationError:
      type: object
      required:
        - error
      properties:
        error:
          type: object
          description: Details of the failed OpenAI-compatible request.
          required:
            - message
          properties:
            message:
              type: string
              description: Human-readable explanation of the error.
            type:
              type: string
              description: Error category, when supplied by the server.
            code:
              type:
                - string
                - 'null'
              description: >-
                Machine-readable error code, or null when the server does not
                assign one.
            param:
              description: >-
                Request parameter or value associated with the error, when
                supplied.
    ErrorResponse:
      type: object
      properties:
        error:
          type: string
          description: Error message describing what went wrong
  responses:
    OpenAIGenerationNotFound:
      description: The requested model was not found.
      content:
        application/json:
          schema:
            $ref: '#/components/schemas/OpenAIGenerationHTTPError'
          example:
            error:
              message: model 'example-model' not found
              type: not_found_error
              param: null
              code: null
  securitySchemes:
    bearerAuth:
      type: http
      scheme: bearer
      bearerFormat: API Key
      description: >-
        Use an Ollama API key for direct requests to `https://ollama.com`. The
        local server does not require an API key.

````