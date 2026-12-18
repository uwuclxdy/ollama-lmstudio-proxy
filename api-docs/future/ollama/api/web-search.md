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

# Search the web

> Search the web for relevant pages and snippets

See the [Errors guide](https://docs.ollama.com/api/errors.md) for other HTTP statuses. Some errors can return a plain-text body.


## OpenAPI

````yaml /openapi.yaml post /api/web_search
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
  /api/web_search:
    post:
      summary: Search the web
      description: Search the web for relevant pages and snippets
      operationId: webSearch
      requestBody:
        required: true
        content:
          application/json:
            schema:
              $ref: '#/components/schemas/WebSearchRequest'
            example:
              query: What is Ollama?
              max_results: 3
      responses:
        '200':
          description: Matching search results.
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/WebSearchResponse'
              example:
                results:
                  - title: Ollama
                    url: https://ollama.com/
                    content: Ollama lets you run and build with open models.
        '400':
          description: Invalid JSON, a blank query, or a negative maximum result count.
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/ErrorResponse'
              example:
                error: query is required
      security:
        - bearerAuth: []
      servers:
        - url: https://ollama.com
          description: Ollama's cloud
      x-codeSamples:
        - lang: bash
          label: Search the web
          source: |
            curl https://ollama.com/api/web_search \
              -H "Authorization: Bearer $OLLAMA_API_KEY" \
              -H 'Content-Type: application/json' \
              -d '{
              "query": "What is Ollama?",
              "max_results": 3
            }'
components:
  schemas:
    WebSearchRequest:
      type: object
      required:
        - query
      properties:
        query:
          type: string
          minLength: 1
          description: Non-blank search query.
        max_results:
          type: integer
          minimum: 0
          default: 3
          description: >-
            Maximum number of results to return. Zero uses the default. Values
            above 10 are capped at 10.
    WebSearchResponse:
      type: object
      required:
        - results
      properties:
        results:
          type:
            - array
            - 'null'
          items:
            $ref: '#/components/schemas/WebSearchResult'
          description: Matching search results, or null when there are no matches.
    ErrorResponse:
      type: object
      properties:
        error:
          type: string
          description: Error message describing what went wrong
    WebSearchResult:
      type: object
      required:
        - title
        - url
        - content
      properties:
        title:
          type: string
          description: Page title of the result
        url:
          type: string
          format: uri
          description: Resolved URL for the result
        content:
          type: string
          description: Extracted text content snippet
  securitySchemes:
    bearerAuth:
      type: http
      scheme: bearer
      bearerFormat: API Key
      description: >-
        Use an Ollama API key for direct requests to `https://ollama.com`. The
        local server does not require an API key.

````