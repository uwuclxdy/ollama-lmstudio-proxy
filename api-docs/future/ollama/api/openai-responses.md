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

# Create an OpenAI-compatible response

> Generate a response from text or input items

Requests are stateless. Send relevant conversation history in `input`.

To return a function result, send the earlier `function_call` and a matching `function_call_output` in `input`. Reuse the `call_id` from the response.

For direct cloud requests, send an Ollama bearer API key. The local server requires no API key.

See the [Errors guide](https://docs.ollama.com/api/errors.md) for other HTTP statuses.


## OpenAPI

````yaml /openapi.yaml post /v1/responses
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
  /v1/responses:
    post:
      summary: Create a response
      description: Generate a response from text or input items
      operationId: openaiCreateResponse
      requestBody:
        required: true
        content:
          application/json:
            schema:
              $ref: '#/components/schemas/OpenAIResponsesRequest'
            examples:
              text:
                summary: Text prompt
                value:
                  model: gemma4:31b
                  input: Say hello in one sentence.
              request_function_call:
                summary: Request a function call
                value:
                  model: gemma4:31b
                  input: What's the weather in Paris?
                  tools:
                    - type: function
                      name: get_weather
                      description: Get the current weather in a city.
                      parameters:
                        type: object
                        properties:
                          city:
                            type: string
                        required:
                          - city
              return_function_output:
                summary: Return a function result
                value:
                  model: gemma4:31b
                  input:
                    - role: user
                      content: What's the weather in Paris?
                    - type: function_call
                      call_id: call_weather
                      name: get_weather
                      arguments: '{"city":"Paris"}'
                    - type: function_call_output
                      call_id: call_weather
                      output: '{"temperature_c":18,"conditions":"sunny"}'
              web_search:
                summary: Search the web in Ollama Cloud
                value:
                  model: gemma4:31b
                  input: >-
                    Use web search to find the latest Ollama release and its
                    source URL.
                  tools:
                    - type: web_search
                  stream: false
      responses:
        '200':
          description: A response or a stream of response events
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/OpenAIResponsesResponse'
              examples:
                text:
                  summary: Text response
                  value:
                    id: resp_example
                    object: response
                    created_at: 1780000000
                    completed_at: 1780000001
                    status: completed
                    model: gemma4:31b
                    output:
                      - id: msg_example
                        type: message
                        status: completed
                        role: assistant
                        content:
                          - type: output_text
                            text: Hello there!
                            annotations: []
                            logprobs: []
                    usage:
                      input_tokens: 12
                      output_tokens: 4
                      total_tokens: 16
                function_call:
                  summary: Function call response
                  value:
                    id: resp_weather
                    object: response
                    created_at: 1780000000
                    completed_at: 1780000001
                    status: completed
                    model: gemma4:31b
                    output:
                      - id: fc_resp_weather_0
                        type: function_call
                        status: completed
                        call_id: call_weather
                        name: get_weather
                        arguments: '{"city":"Paris"}'
            text/event-stream:
              schema:
                type: string
                description: >
                  With `stream: true`, named server-sent events carry JSON data
                  such as

                  `response.output_text.delta`. A `response.completed` event
                  contains the final

                  response. A stream can report a failure with
                  `response.failed`.
        '400':
          description: Invalid request or unsupported model capability.
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/OpenAIGenerationHTTPError'
              example:
                error:
                  message: 'input[0]: input item missing required ''type'' field'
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
          label: Local text prompt
          source: |
            curl http://localhost:11434/v1/responses \
              -H 'Content-Type: application/json' \
              -d '{
              "model": "gemma4:31b",
              "input": "Say hello in one sentence."
            }'
        - lang: bash
          label: Cloud web search
          source: |
            curl https://ollama.com/v1/responses \
              -H "Authorization: Bearer $OLLAMA_API_KEY" \
              -H 'Content-Type: application/json' \
              -d '{
              "model": "gemma4:31b",
              "input": "Use web search to find the latest Ollama release and its source URL.",
              "tools": [
                {
                  "type": "web_search"
                }
              ],
              "stream": false
            }'
        - lang: bash
          label: Request a function call
          source: |
            curl http://localhost:11434/v1/responses \
              -H 'Content-Type: application/json' \
              -d '{
              "model": "gemma4:31b",
              "input": "What'"'"'s the weather in Paris?",
              "tools": [
                {
                  "type": "function",
                  "name": "get_weather",
                  "description": "Get the current weather in a city.",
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
              ]
            }'
        - lang: bash
          label: Return a function result
          source: |
            curl http://localhost:11434/v1/responses \
              -H 'Content-Type: application/json' \
              -d '{
              "model": "gemma4:31b",
              "input": [
                {
                  "role": "user",
                  "content": "What'"'"'s the weather in Paris?"
                },
                {
                  "type": "function_call",
                  "call_id": "call_weather",
                  "name": "get_weather",
                  "arguments": "{\"city\":\"Paris\"}"
                },
                {
                  "type": "function_call_output",
                  "call_id": "call_weather",
                  "output": "{\"temperature_c\":18,\"conditions\":\"sunny\"}"
                }
              ]
            }'
components:
  schemas:
    OpenAIResponsesRequest:
      type: object
      required:
        - model
      properties:
        model:
          type: string
          description: Name of the model to use for the response.
        input:
          description: >-
            Text prompt or ordered input items, including messages, function
            calls, and function results.
          oneOf:
            - type: string
            - type: array
              items:
                oneOf:
                  - $ref: '#/components/schemas/OpenAIResponsesInputMessage'
                  - $ref: '#/components/schemas/OpenAIResponsesFunctionCall'
                  - $ref: '#/components/schemas/OpenAIResponsesFunctionCallOutput'
                  - title: Other input item
                    type: object
                    required:
                      - type
                    properties:
                      type:
                        type: string
                        description: >-
                          Another input item type supported by the selected
                          server and model.
                        not:
                          enum:
                            - message
                            - function_call
                            - function_call_output
        instructions:
          type: string
          description: Instructions inserted before the input as a system message.
        tools:
          type: array
          description: >-
            Tool definitions available to the model. Built-in web search is
            available on Ollama Cloud for accounts with access.
          items:
            type: object
            required:
              - type
            properties:
              type:
                type: string
                description: >-
                  Use `function` for a custom function or `web_search` for
                  built-in search.
              name:
                type: string
                description: Name the model uses to call the function.
              description:
                type: string
                description: Tell the model what the tool does and when to use it.
              parameters:
                type: object
                description: JSON Schema for function arguments.
        stream:
          type: boolean
          description: Return incremental results as server-sent events.
          default: false
        truncation:
          type: string
          enum:
            - auto
            - disabled
          default: disabled
          description: >-
            Set to auto to let the local server truncate inputs that exceed the
            context window.
        max_output_tokens:
          type: integer
          description: Maximum number of tokens to generate.
        temperature:
          type: number
          description: Sampling temperature. Higher values make output more random.
        top_p:
          type: number
          description: >-
            Sample from tokens whose cumulative probability reaches this
            threshold.
        reasoning:
          type: object
          description: >-
            Reasoning settings for a model. An explicit Ollama think value takes
            precedence over reasoning.effort on the local server.
          properties:
            effort:
              type: string
              description: >-
                Model-defined reasoning level or a supported compatibility
                alias.
            summary:
              type: string
              description: >-
                Summary preference accepted and echoed for compatibility. On the
                local server, the model determines the reasoning content
                returned.
        think:
          type:
            - boolean
            - string
            - 'null'
          description: Ollama thinking control for the local server
        text:
          type: object
          description: Settings for the generated text.
          properties:
            format:
              type: object
              description: Format for the generated text, such as text or json_schema.
              properties:
                type:
                  type: string
                  description: Output format. Use json_schema to supply a JSON schema.
                name:
                  type: string
                  description: >-
                    Name of the JSON schema, echoed in the format metadata when
                    present.
                schema:
                  type: object
                  description: JSON Schema the generated output should conform to.
                strict:
                  type: boolean
                  description: >-
                    Compatibility metadata echoed by the local server. The
                    supplied schema controls constrained generation.
    OpenAIResponsesResponse:
      type: object
      required:
        - id
        - object
        - created_at
        - status
        - model
        - output
      properties:
        id:
          type: string
          description: Unique identifier for this response.
        object:
          const: response
          description: Object type. The value is response.
        created_at:
          type: integer
          description: Unix time in seconds
        completed_at:
          type:
            - integer
            - 'null'
          description: >-
            Unix time in seconds when the response completed, or null while
            unavailable.
        status:
          type: string
          description: >-
            State of the response. A final response can be completed,
            incomplete, or failed.
        model:
          type: string
          description: Name of the model that generated the response.
        output:
          type: array
          description: >-
            Ordered items produced by the model. Read content for a message,
            name, call_id, and arguments for a function_call, and summary for a
            reasoning item.
          items:
            type: object
            required:
              - id
              - type
            properties:
              id:
                type: string
                description: Unique identifier of the output item within the response.
              type:
                type: string
                description: >-
                  Item kind. A message contains assistant text, a function_call
                  requests a tool, and a reasoning item supplies a summary when
                  available. Supported tool types can emit additional items.
                examples:
                  - message
                  - function_call
                  - reasoning
              status:
                type: string
                description: State of the item, when provided.
              role:
                type: string
                description: Sender role for a message item, usually assistant.
              content:
                type: array
                description: Content parts of an assistant message.
                items:
                  type: object
                  properties:
                    type:
                      type: string
                      description: Kind of message content, such as output_text.
                    text:
                      type: string
                      description: Text generated for the content part.
              call_id:
                type: string
                description: >-
                  Identifier to include in the function_call_output item that
                  returns the result of this call.
              name:
                type: string
                description: Name of the requested function.
              arguments:
                description: >-
                  JSON-encoded arguments for a function call or an object for a
                  tool search
                type:
                  - string
                  - object
              summary:
                type: array
                description: Summary parts returned for a reasoning item.
                items:
                  type: object
                  properties:
                    type:
                      type: string
                      description: Type of summary part, such as summary_text.
                    text:
                      type: string
                      description: Reasoning summary text for this part.
        error:
          type:
            - object
            - 'null'
          description: >-
            Information about a failed response, or null when no error was
            reported.
          properties:
            code:
              type: string
              description: Machine-readable error code.
            message:
              type: string
              description: Explanation of the failure.
        incomplete_details:
          type:
            - object
            - 'null'
          description: >-
            Explanation for an incomplete response, or null when no reason is
            supplied.
          properties:
            reason:
              type: string
              description: Reason code supplied by the server for an incomplete response.
        usage:
          type:
            - object
            - 'null'
          description: Token counts for the response, or null when usage is unavailable.
          properties:
            input_tokens:
              type: integer
              description: Number of input tokens.
            output_tokens:
              type: integer
              description: Number of generated tokens.
            total_tokens:
              type: integer
              description: Sum of input and output tokens.
            input_tokens_details:
              type: object
              description: Breakdown of input token usage.
              properties:
                cached_tokens:
                  type: integer
                  description: Number of input tokens reused from cache.
            output_tokens_details:
              type: object
              description: Breakdown of generated token usage.
              properties:
                reasoning_tokens:
                  type: integer
                  description: Number of generated reasoning tokens reported by the server.
    OpenAIGenerationHTTPError:
      oneOf:
        - $ref: '#/components/schemas/OpenAIGenerationError'
        - $ref: '#/components/schemas/ErrorResponse'
    OpenAIResponsesInputMessage:
      title: Message
      type: object
      required:
        - role
      properties:
        type:
          const: message
          description: Omit `type` to send a message using `role` and `content`.
        role:
          type: string
          description: Sender role for the message.
        content:
          description: >-
            Message text or content parts such as `input_text` and
            `input_image`.
          oneOf:
            - type: string
            - type: array
              items:
                type: object
    OpenAIResponsesFunctionCall:
      title: Function call
      type: object
      required:
        - type
        - call_id
        - name
        - arguments
      properties:
        type:
          const: function_call
        id:
          type: string
          description: Item ID from the earlier response, when present.
        call_id:
          type: string
          description: >-
            Call ID from the earlier response. Use the same ID in the
            corresponding function output.
        name:
          type: string
          description: Name of the function the model called.
        namespace:
          type: string
          description: Namespace from the earlier response, when present.
        arguments:
          type: string
          description: Function arguments as a JSON-encoded string.
          examples:
            - '{"city":"Paris"}'
    OpenAIResponsesFunctionCallOutput:
      title: Function output
      type: object
      required:
        - type
        - output
      if:
        not:
          required:
            - call_id
          properties:
            call_id:
              type: string
      then:
        required:
          - name
      properties:
        type:
          const: function_call_output
        id:
          type: string
          description: Optional ID for this output item.
        call_id:
          type:
            - string
            - 'null'
          description: >-
            Call ID of the function whose result this item returns. Use `name`
            for a standalone output.
        name:
          type: string
          description: >-
            Function name for a standalone output. Required when `call_id` is
            omitted or null.
        namespace:
          type: string
          description: Optional function namespace for a standalone output.
        output:
          description: Result from your function as a string or an array of content parts.
          oneOf:
            - type: string
            - type: array
              items:
                type: object
                required:
                  - type
                properties:
                  type:
                    type: string
                    description: Content part type, such as `input_text`.
                  text:
                    type: string
                    description: Text for a text content part.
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