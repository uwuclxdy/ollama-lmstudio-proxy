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

# Retrieve an OpenAI-compatible model

> Get metadata for one model

Use an identifier from [List OpenAI-compatible models](https://docs.ollama.com/api/openai-models.md) for the same server. To look up a cloud model through the local server, sign in to Ollama and use its `:cloud` name.

If the local server returns `401` with a `signin_url`, open it to sign in. If Ollama Cloud returns `410`, choose a model from the current list.

See the [Errors guide](https://docs.ollama.com/api/errors.md) for other HTTP statuses.


## OpenAPI

````yaml /openapi.yaml get /v1/models/{model}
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
  /v1/models/{model}:
    get:
      summary: Retrieve an OpenAI-compatible model
      description: Get metadata for one model
      operationId: openaiRetrieveModel
      parameters:
        - name: model
          in: path
          required: true
          description: Model identifier, including its tag if present.
          schema:
            type: string
          example: gemma4:31b
      responses:
        '200':
          description: Model metadata.
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/OpenAIModel'
              example:
                id: gemma4:31b
                object: model
                created: 1775001600
                owned_by: library
        '400':
          description: The local server rejected an invalid model identifier.
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/OpenAIModelEndpointError'
              example:
                error:
                  message: invalid model name
                  type: invalid_request_error
                  param: null
                  code: null
        '404':
          description: Model not found. The example shows the local server response.
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/OpenAIModelEndpointError'
              example:
                error:
                  message: model 'example-model:latest' not found
                  type: not_found_error
                  param: null
                  code: null
        default:
          description: >-
            Could not retrieve the model. The local proxy can return the native
            Ollama error format.
          content:
            application/json:
              schema:
                oneOf:
                  - $ref: '#/components/schemas/OpenAIModelEndpointError'
                  - $ref: '#/components/schemas/ErrorResponse'
              example:
                error: 'ollama cloud is disabled: remote model details are unavailable'
      servers:
        - url: http://localhost:11434
          description: Ollama
        - url: https://ollama.com
          description: Ollama's cloud
      x-codeSamples:
        - lang: bash
          label: Local server
          source: curl 'http://localhost:11434/v1/models/gemma4:31b'
        - lang: bash
          label: Cloud catalog
          source: curl 'https://ollama.com/v1/models/gemma4:31b'
components:
  schemas:
    OpenAIModel:
      type: object
      required:
        - id
        - object
        - created
        - owned_by
      properties:
        id:
          type: string
          description: Model identifier.
        object:
          type: string
          description: Object type. The value is model.
          const: model
        created:
          type: integer
          format: int64
          description: Time the model was last modified, in Unix seconds.
        owned_by:
          type: string
          description: For local models, the model namespace, which defaults to `library`.
    OpenAIModelEndpointError:
      type: object
      required:
        - error
      properties:
        error:
          type: object
          description: Details of the failed OpenAI-compatible request.
          required:
            - message
            - type
          properties:
            message:
              type: string
              description: Human-readable explanation of the error.
            type:
              type: string
              description: Error category reported by the server.
            param:
              type:
                - string
                - 'null'
              description: >-
                Name of the associated request parameter, or null when none is
                identified.
            code:
              type:
                - string
                - 'null'
              description: >-
                Machine-readable error code, or null when the server does not
                assign one.
    ErrorResponse:
      type: object
      properties:
        error:
          type: string
          description: Error message describing what went wrong

````