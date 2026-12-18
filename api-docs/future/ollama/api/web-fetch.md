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

# Fetch a web page

> Retrieve the content and links from a web page

If the fetch returns no results for the URL, it returns `404`.

See the [Errors guide](https://docs.ollama.com/api/errors.md) for other HTTP statuses. Some errors can return a plain-text body.


## OpenAPI

````yaml /openapi.yaml post /api/web_fetch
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
  /api/web_fetch:
    post:
      summary: Fetch a web page
      description: Retrieve the content and links from a web page
      operationId: webFetch
      requestBody:
        required: true
        content:
          application/json:
            schema:
              $ref: '#/components/schemas/WebFetchRequest'
            example:
              url: https://ollama.com/
      responses:
        '200':
          description: The title, extracted content, and links from the page.
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/WebFetchResponse'
              example:
                title: Ollama
                content: Ollama lets you run and build with open models.
                links:
                  - https://ollama.com/download
        '400':
          description: Invalid JSON or a blank URL.
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/ErrorResponse'
              example:
                error: url is required
      security:
        - bearerAuth: []
      servers:
        - url: https://ollama.com
          description: Ollama's cloud
      x-codeSamples:
        - lang: bash
          label: Fetch a web page
          source: |
            curl https://ollama.com/api/web_fetch \
              -H "Authorization: Bearer $OLLAMA_API_KEY" \
              -H 'Content-Type: application/json' \
              -d '{
              "url": "https://ollama.com/"
            }'
components:
  schemas:
    WebFetchRequest:
      type: object
      required:
        - url
      properties:
        url:
          type: string
          minLength: 1
          description: The web URL or domain to fetch.
    WebFetchResponse:
      type: object
      required:
        - title
        - content
        - links
      properties:
        title:
          type: string
          description: Title of the fetched page
        content:
          type: string
          description: Extracted page content
        links:
          type:
            - array
            - 'null'
          items:
            type: string
          description: Links found on the page, or null when no links are available.
    ErrorResponse:
      type: object
      properties:
        error:
          type: string
          description: Error message describing what went wrong
  securitySchemes:
    bearerAuth:
      type: http
      scheme: bearer
      bearerFormat: API Key
      description: >-
        Use an Ollama API key for direct requests to `https://ollama.com`. The
        local server does not require an API key.

````