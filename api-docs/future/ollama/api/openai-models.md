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

# List OpenAI-compatible models

> List installed local or cloud models

The local server lists installed models. Ollama Cloud lists models in its catalog.

See the [Errors guide](https://docs.ollama.com/api/errors.md) for other HTTP statuses.


## OpenAPI

````yaml /openapi.yaml get /v1/models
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
  /v1/models:
    get:
      summary: List OpenAI-compatible models
      description: List installed local or cloud models
      operationId: openaiListModels
      responses:
        '200':
          description: >-
            List of available models. The `data` array is empty if no models are
            available.
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/OpenAIModelList'
              example:
                object: list
                data:
                  - id: gemma4:31b
                    object: model
                    created: 1775001600
                    owned_by: library
      servers:
        - url: http://localhost:11434
          description: Ollama
        - url: https://ollama.com
          description: Ollama's cloud
      x-codeSamples:
        - lang: bash
          label: Local server
          source: curl http://localhost:11434/v1/models
        - lang: bash
          label: Cloud catalog
          source: curl https://ollama.com/v1/models
components:
  schemas:
    OpenAIModelList:
      type: object
      required:
        - object
        - data
      properties:
        object:
          type: string
          description: Object type. The value is list.
          const: list
        data:
          type: array
          description: Models available on the selected server.
          items:
            $ref: '#/components/schemas/OpenAIModel'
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

````