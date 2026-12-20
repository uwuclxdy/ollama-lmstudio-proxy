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

# Create an OpenAI-compatible text completion

> Complete a text prompt

For direct cloud requests, send an Ollama bearer API key. The local server requires no API key.

See the [Errors guide](https://docs.ollama.com/api/errors.md) for other HTTP statuses.


## OpenAPI

````yaml /openapi.yaml post /v1/completions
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
  /v1/completions:
    post:
      summary: Create a text completion
      description: Complete a text prompt
      operationId: openaiCreateCompletion
      requestBody:
        required: true
        content:
          application/json:
            schema:
              $ref: '#/components/schemas/OpenAITextCompletionRequest'
            example:
              model: gemma4:31b
              prompt: 'Finish this sentence: The sky is'
              max_tokens: 16
      responses:
        '200':
          description: A text completion or a stream of completion chunks
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/OpenAITextCompletionResponse'
              example:
                id: cmpl-example
                object: text_completion
                created: 1780000000
                model: gemma4:31b
                choices:
                  - index: 0
                    text: ' blue.'
                    finish_reason: stop
            text/event-stream:
              schema:
                type: string
                description: >
                  With `stream: true`, `data:` lines contain JSON
                  text_completion objects.

                  Read updates from `choices[].text`. A successful stream ends
                  with `data: [DONE]`.
        '400':
          description: Invalid request or unsupported model capability.
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/OpenAIGenerationHTTPError'
              example:
                error:
                  message: 'invalid type for ''stop'' field: float64'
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
          label: Local completion
          source: |
            curl http://localhost:11434/v1/completions \
              -H 'Content-Type: application/json' \
              -d '{
              "model": "gemma4:31b",
              "prompt": "Finish this sentence: The sky is",
              "max_tokens": 16
            }'
        - lang: bash
          label: Cloud completion
          source: |
            curl https://ollama.com/v1/completions \
              -H "Authorization: Bearer $OLLAMA_API_KEY" \
              -H 'Content-Type: application/json' \
              -d '{
              "model": "gemma4:31b",
              "prompt": "Finish this sentence: The sky is",
              "max_tokens": 16
            }'
components:
  schemas:
    OpenAITextCompletionRequest:
      allOf:
        - $ref: '#/components/schemas/OpenAIGenerationOptions'
        - type: object
          required:
            - model
            - prompt
          properties:
            model:
              type: string
              description: Name of the model to use for the text completion.
            prompt:
              type: string
              description: >-
                A single text prompt to complete. The local server requires a
                string and rejects arrays.
            suffix:
              type: string
              description: >-
                Text after the insertion point for supported fill-in-the-middle
                models
            logprobs:
              type: integer
              description: Number of token log probabilities to return where supported
    OpenAITextCompletionResponse:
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
          description: Unique identifier for the text completion.
        object:
          const: text_completion
          description: Object type. The value is text_completion.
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
          description: Generated text completions.
          items:
            type: object
            required:
              - index
              - text
              - finish_reason
            properties:
              index:
                type: integer
                description: Zero-based position of the choice.
              text:
                type: string
                description: Text generated after the prompt.
              finish_reason:
                type:
                  - string
                  - 'null'
                description: >-
                  Why the choice ended. Common values are stop for normal
                  completion and length for a token limit. The value can be null
                  when no reason was reported.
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