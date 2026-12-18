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

# Create an Anthropic message

> Generate a message with the Anthropic-compatible API

For direct requests to `ollama.com`, you can also send your Ollama API key in `x-api-key`.

See the [Anthropic compatibility guide](https://docs.ollama.com/api/anthropic-compatibility.md) for supported features.

The local server can also return a plain `error` string. See [Error messages](https://docs.ollama.com/api/errors.md#error-messages) for both formats.


## OpenAPI

````yaml /openapi.yaml post /v1/messages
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
  /v1/messages:
    post:
      summary: Create a message
      description: Generate a message with the Anthropic-compatible API
      operationId: anthropicCreateMessage
      parameters:
        - name: anthropic-version
          in: header
          description: >-
            Anthropic API version. Use `2023-06-01` when calling
            `https://ollama.com/v1/messages` directly.
          schema:
            type: string
          example: '2023-06-01'
      requestBody:
        required: true
        content:
          application/json:
            schema:
              $ref: '#/components/schemas/AnthropicMessagesRequest'
            example:
              model: gemma4:31b
              max_tokens: 128
              messages:
                - role: user
                  content: Say hello in one sentence.
      responses:
        '200':
          description: A message or a stream of message events
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/AnthropicMessagesResponse'
              example:
                id: msg_example
                type: message
                role: assistant
                model: gemma4:31b
                content:
                  - type: text
                    text: Hello there!
                stop_reason: end_turn
                usage:
                  input_tokens: 12
                  output_tokens: 4
            text/event-stream:
              schema:
                type: string
                description: >
                  Set `stream` to `true` for server-sent events. The stream
                  starts with

                  `message_start`, followed by content block events such as
                  `content_block_delta`.

                  Read the final stop reason and token counts from
                  `message_delta`, then expect

                  `message_stop` on successful completion. The local server can
                  send an `error` event

                  if the response has already started.
              example: >
                event: message_start

                data:
                {"type":"message_start","message":{"id":"msg_example","type":"message","role":"assistant","model":"gemma4:31b","content":[],"usage":{"input_tokens":12,"output_tokens":0}}}


                event: content_block_start

                data:
                {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}


                event: content_block_delta

                data:
                {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello
                there!"}}


                event: content_block_stop

                data: {"type":"content_block_stop","index":0}


                event: message_delta

                data:
                {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":12,"output_tokens":4}}


                event: message_stop

                data: {"type":"message_stop"}
        '400':
          description: Invalid request or unsupported model capability.
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/AnthropicMessagesError'
              example:
                type: error
                error:
                  type: invalid_request_error
                  message: max_tokens is required and must be positive
                request_id: req_8d3a4f1289bc56e701d9a342
        '404':
          description: The requested model was not found.
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/AnthropicMessagesError'
              example:
                type: error
                error:
                  type: not_found_error
                  message: model 'example-model' not found
                request_id: req_8d3a4f1289bc56e701d9a342
      security:
        - {}
        - bearerAuth: []
        - anthropicApiKey: []
      servers:
        - url: http://localhost:11434
          description: Ollama
        - url: https://ollama.com
          description: Ollama's cloud
      x-codeSamples:
        - lang: bash
          label: Local message
          source: |
            curl http://localhost:11434/v1/messages \
              -H 'anthropic-version: 2023-06-01' \
              -H 'Content-Type: application/json' \
              -d '{
              "model": "gemma4:31b",
              "max_tokens": 128,
              "messages": [
                {
                  "role": "user",
                  "content": "Say hello in one sentence."
                }
              ]
            }'
        - lang: bash
          label: Cloud message
          source: |
            curl https://ollama.com/v1/messages \
              -H "Authorization: Bearer $OLLAMA_API_KEY" \
              -H 'anthropic-version: 2023-06-01' \
              -H 'Content-Type: application/json' \
              -d '{
              "model": "gemma4:31b",
              "max_tokens": 128,
              "messages": [
                {
                  "role": "user",
                  "content": "Say hello in one sentence."
                }
              ]
            }'
components:
  schemas:
    AnthropicMessagesRequest:
      type: object
      required:
        - model
        - max_tokens
        - messages
      properties:
        model:
          type: string
          description: Model name
        max_tokens:
          type: integer
          minimum: 1
          description: Maximum number of tokens to generate. Must be at least 1.
        messages:
          type: array
          description: Conversation history in order.
          minItems: 1
          items:
            type: object
            required:
              - role
              - content
            properties:
              role:
                type: string
                description: >-
                  Role of the sender. Use user for a user turn or assistant for
                  an earlier model turn.
                enum:
                  - user
                  - assistant
              content:
                description: Text or an array of content blocks for the message.
                oneOf:
                  - type: string
                  - type: array
                    items:
                      $ref: '#/components/schemas/AnthropicMessageInputBlock'
        system:
          description: System prompt as text or as text blocks
          oneOf:
            - type: string
            - type: array
              items:
                type: object
                required:
                  - type
                  - text
                properties:
                  type:
                    const: text
                    description: Type of system content block. Use text.
                  text:
                    type: string
                    description: Instructions in the system content block.
        stream:
          type: boolean
          default: false
          description: Stream the message as server-sent events
        temperature:
          type: number
          description: Sampling temperature. Higher values make output more random.
        top_p:
          type: number
          description: >-
            Sample from tokens whose cumulative probability reaches this
            threshold.
        top_k:
          type: integer
          description: Restrict sampling to the specified number of most likely tokens.
        stop_sequences:
          type: array
          description: Strings that stop generation when matched.
          items:
            type: string
        tools:
          type: array
          description: Tools the model can use while generating the message.
          items:
            type: object
            required:
              - name
            properties:
              type:
                type: string
                description: Tool type. Omit it for a custom function.
              name:
                type: string
                description: Name the model uses to call the tool.
              description:
                type: string
                description: Tell the model what the tool does and when to use it.
              input_schema:
                type: object
                description: JSON Schema for the function's arguments
              defer_loading:
                type: boolean
                description: >-
                  Defer loading on clients and deployments that support
                  client-side tool search
        thinking:
          type: object
          description: >-
            Control extended thinking for supported models. With `enabled`, the
            local server honors `output_config.effort` if the model supports
            that effort and it keeps thinking on. With `disabled`, the local
            server applies the model's disabled thinking behavior regardless of
            `output_config.effort`.
          properties:
            type:
              type: string
              description: >-
                Use `adaptive` to follow `output_config.effort` or the model
                default. Use `enabled` or `disabled` to turn thinking on or off.
              enum:
                - enabled
                - disabled
                - adaptive
            budget_tokens:
              type: integer
              description: >-
                Accepted for compatibility. The local server does not enforce
                this budget.
        output_config:
          type: object
          description: Set the model's reasoning effort through `effort`.
          properties:
            effort:
              type: string
              description: >-
                Model-defined reasoning level. The local server can also
                recognize legacy effort names for models without level metadata.
    AnthropicMessagesResponse:
      type: object
      required:
        - id
        - type
        - role
        - model
        - content
        - usage
      properties:
        id:
          type: string
          description: Unique identifier for the message.
        type:
          const: message
          description: Object type. The value is message.
        role:
          const: assistant
          description: Role of the generated message. The value is assistant.
        model:
          type: string
          description: Name of the model that generated the message.
        content:
          type:
            - array
            - 'null'
          description: Content blocks generated by the model, in order.
          items:
            type: object
            required:
              - type
            properties:
              type:
                type: string
                description: Output block type such as text, tool_use, or thinking
              text:
                type: string
                description: Assistant text in a text block.
              id:
                type: string
                description: Tool call identifier for a tool_use block.
              name:
                type: string
                description: Name of the requested tool.
              input:
                type: object
                description: Arguments to pass to the tool.
              thinking:
                type: string
                description: Reasoning text from a model that exposes its thinking.
              signature:
                type: string
                description: Thinking block signature, when returned.
        stop_reason:
          type:
            - string
            - 'null'
          description: >-
            Reason generation stopped, for example end_turn, max_tokens, or
            tool_use
        stop_sequence:
          type:
            - string
            - 'null'
          description: The matched stop sequence, when reported.
        usage:
          type: object
          description: Token counts for the message.
          required:
            - input_tokens
            - output_tokens
          properties:
            input_tokens:
              type: integer
              description: Number of input tokens reported for the request.
            output_tokens:
              type: integer
              description: Number of generated tokens.
            cache_read_input_tokens:
              type: integer
              description: Number of input tokens reused from cache, when reported.
    AnthropicMessagesError:
      type: object
      required:
        - type
        - error
      properties:
        type:
          type: string
          const: error
          description: Object type. The value is error.
        error:
          type: object
          description: Details of the failed Anthropic-compatible request.
          required:
            - type
            - message
          properties:
            type:
              type: string
              description: >-
                Error category. Common values include invalid_request_error,
                authentication_error, permission_error, not_found_error,
                rate_limit_error, overloaded_error, and api_error.
              examples:
                - invalid_request_error
                - authentication_error
                - rate_limit_error
            message:
              type: string
              description: Human-readable explanation of the error.
        request_id:
          type: string
          description: Request identifier, when issued.
    AnthropicMessageInputBlock:
      type: object
      required:
        - type
      properties:
        type:
          type: string
          description: >-
            Input block type such as text, image, tool_use, tool_result, or
            thinking
        text:
          type: string
          description: Text of a text content block.
        source:
          type: object
          description: Base64 image source for vision-capable models
          required:
            - type
            - media_type
            - data
          properties:
            type:
              const: base64
              description: Encoding of the image data. Use base64.
            media_type:
              type: string
              description: MIME type of the image, such as image/png.
            data:
              type: string
              description: Image bytes encoded as base64.
              contentEncoding: base64
        id:
          type: string
          description: Identifier of a tool call in an assistant message
        name:
          type: string
          description: Function name for a tool_use block
        input:
          type: object
          description: Arguments for a tool_use block
        tool_use_id:
          type: string
          description: Identifier of the tool_use block that a tool_result answers
        content:
          description: Text or content blocks for a tool_result
          oneOf:
            - type: string
            - type: array
              items:
                type: object
        is_error:
          type: boolean
          description: Indicates that a tool result reports a failure.
        thinking:
          type: string
          description: Reasoning text from an earlier assistant message.
        signature:
          type: string
          description: >-
            Thinking signature supplied with an earlier assistant block, when
            available.
  securitySchemes:
    bearerAuth:
      type: http
      scheme: bearer
      bearerFormat: API Key
      description: >-
        Use an Ollama API key for direct requests to `https://ollama.com`. The
        local server does not require an API key.
    anthropicApiKey:
      type: apiKey
      in: header
      name: x-api-key

````