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

# Generate OpenAI-compatible embeddings

> Generate embeddings from text with a local Ollama server

Send one string or a list of strings.

See the [Errors guide](https://docs.ollama.com/api/errors.md) for other HTTP statuses.


## OpenAPI

````yaml /openapi.yaml post /v1/embeddings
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
  /v1/embeddings:
    post:
      summary: Generate OpenAI-compatible embeddings
      description: Generate embeddings from text with a local Ollama server
      operationId: openaiCreateEmbedding
      requestBody:
        required: true
        content:
          application/json:
            schema:
              $ref: '#/components/schemas/OpenAIEmbeddingRequest'
            example:
              model: embeddinggemma
              input: The sky is blue.
      responses:
        '200':
          description: >-
            Embeddings in input order. The example vector is shortened for
            readability.
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/OpenAIEmbeddingList'
              example:
                object: list
                data:
                  - object: embedding
                    index: 0
                    embedding:
                      - 0.010071029
                      - -0.0017594862
                      - 0.05007221
                model: embeddinggemma
                usage:
                  prompt_tokens: 5
                  total_tokens: 5
        '400':
          description: >-
            Invalid request, unsupported input or dimensions, or an unsupported
            model.
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/OpenAIModelEndpointError'
              example:
                error:
                  message: >-
                    Invalid value for 'encoding_format' = hex. Supported values:
                    ['float', 'base64'].
                  type: invalid_request_error
                  param: null
                  code: null
        '404':
          description: >-
            Model not found. Download the model to the local server before
            requesting embeddings.
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/OpenAIModelEndpointError'
              example:
                error:
                  message: model 'example-model' not found
                  type: not_found_error
                  param: null
                  code: null
      x-codeSamples:
        - lang: bash
          label: Generate an embedding
          source: |
            curl http://localhost:11434/v1/embeddings \
              -H 'Content-Type: application/json' \
              -d '{"model":"embeddinggemma","input":"The sky is blue."}'
components:
  schemas:
    OpenAIEmbeddingRequest:
      type: object
      required:
        - model
        - input
      properties:
        model:
          type: string
          description: Name of a local embedding model.
        input:
          description: >-
            Text or a non-empty batch of texts to embed. Pre-tokenized inputs
            are unsupported.
          oneOf:
            - type: string
            - type: array
              minItems: 1
              items:
                type: string
        encoding_format:
          type: string
          enum:
            - float
            - base64
          default: float
          description: >-
            Return each vector as an array of numbers or a base64-encoded
            sequence of little-endian float32 values.
        dimensions:
          type: integer
          description: >-
            Set `dimensions` to a positive, model-supported vector length. Omit
            `dimensions` or set it to `0` to return the full vector.
    OpenAIEmbeddingList:
      type: object
      required:
        - object
        - data
        - model
        - usage
      properties:
        object:
          type: string
          description: Object type. The value is list.
          const: list
        data:
          type: array
          description: Embedding result for each input, in input order.
          items:
            type: object
            required:
              - object
              - index
              - embedding
            properties:
              object:
                type: string
                description: Object type. The value is embedding.
                const: embedding
              index:
                type: integer
                minimum: 0
                description: Zero-based position of the input in the batch.
              embedding:
                description: >-
                  Vector as a JSON array of numbers or a base64 string of
                  little-endian float32 values, according to encoding_format.
                oneOf:
                  - type: array
                    items:
                      type: number
                      format: float
                  - type: string
                    contentEncoding: base64
        model:
          type: string
          description: Name of the model that generated the embeddings.
        usage:
          type: object
          description: Input token counts for the embedding request.
          required:
            - prompt_tokens
            - total_tokens
          properties:
            prompt_tokens:
              type: integer
              minimum: 0
              description: Number of input tokens processed.
            total_tokens:
              type: integer
              minimum: 0
              description: Same as `prompt_tokens` for embeddings.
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

````