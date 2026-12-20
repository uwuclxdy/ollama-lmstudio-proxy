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

# Generate speech

> Turn text into speech with a [local speech model](/capabilities/speech)

Audio streams as the model generates it. If generation fails midstream, the saved file may be incomplete.

See the [Errors guide](https://docs.ollama.com/api/errors.md) for other HTTP statuses.


## OpenAPI

````yaml /openapi.yaml post /v1/audio/speech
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
  /v1/audio/speech:
    post:
      summary: Generate speech
      description: Turn text into speech with a [local speech model](/capabilities/speech)
      operationId: openaiCreateSpeech
      requestBody:
        required: true
        content:
          application/json:
            schema:
              $ref: '#/components/schemas/OpenAISpeechRequest'
            example:
              model: phonon
              input: Hello from Ollama.
      responses:
        '200':
          description: >-
            Streamed 16-bit mono audio at 24 kHz. WAV is the default and its
            header indicates an unknown length. PCM returns raw little-endian
            samples.
          content:
            audio/wav: {}
            audio/pcm: {}
        '400':
          description: Invalid request or a model without the required audio capability.
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/OpenAIAudioErrorResponse'
              example:
                error:
                  message: input is required
                  type: invalid_request_error
                  param: null
                  code: null
        '404':
          $ref: '#/components/responses/OpenAIAudioModelNotFound'
      x-codeSamples:
        - lang: bash
          label: Save speech to a WAV file
          source: |
            curl http://localhost:11434/v1/audio/speech \
              -H 'Content-Type: application/json' \
              -d '{"model":"phonon","input":"Hello from Ollama."}' \
              --output speech.wav
components:
  schemas:
    OpenAISpeechRequest:
      type: object
      required:
        - model
        - input
      properties:
        model:
          type: string
          description: Name of an installed model that supports speech generation.
        input:
          type: string
          minLength: 1
          maxLength: 4096
          description: Text to speak. Must contain at least one non-whitespace character.
        voice:
          type: string
          description: >-
            Voice name from `ollama show`. Omit it to use the model's default
            voice.
        response_format:
          type: string
          enum:
            - wav
            - pcm
          default: wav
          description: Use `pcm` for raw audio without a WAV header.
        speed:
          type: number
          description: >-
            Optional. Omit this field or set it to `1`. Other speeds return
            `400`.
          const: 1
          default: 1
        stream_format:
          type: string
          description: >-
            Optional. Omit this field or set it to `audio`. The `sse` format
            returns `400`.
          const: audio
          default: audio
    OpenAIAudioErrorResponse:
      type: object
      required:
        - error
      properties:
        error:
          type: object
          description: Details of the failed audio request.
          required:
            - message
            - type
            - param
            - code
          properties:
            message:
              type: string
              description: Human-readable explanation of the error.
            type:
              type: string
              description: Error category reported by the server.
            param:
              type: 'null'
              description: >-
                Parameter associated with the error. Local audio errors return
                null.
            code:
              type:
                - string
                - 'null'
              description: >-
                Machine-readable error code, or null when the server does not
                assign one.
  responses:
    OpenAIAudioModelNotFound:
      description: Model not found.
      content:
        application/json:
          schema:
            $ref: '#/components/schemas/OpenAIAudioErrorResponse'
          example:
            error:
              message: model "example-model" not found, try pulling it first
              type: not_found_error
              param: null
              code: null

````