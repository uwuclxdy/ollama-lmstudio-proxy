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

# Translate audio

> Translate a WAV recording

Translations default to English. Set `to_language` to translate into another language.

Translations use the same response formats and streaming events as [audio transcriptions](https://docs.ollama.com/api/audio-transcriptions.md).

See the [Errors guide](https://docs.ollama.com/api/errors.md) for other HTTP statuses.


## OpenAPI

````yaml /openapi.yaml post /v1/audio/translations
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
  /v1/audio/translations:
    post:
      summary: Translate audio
      description: Translate a WAV recording
      operationId: openaiCreateTranslation
      requestBody:
        required: true
        content:
          multipart/form-data:
            schema:
              $ref: '#/components/schemas/OpenAIAudioTranslationRequest'
      responses:
        '200':
          $ref: '#/components/responses/OpenAIAudioTextSuccess'
        '400':
          $ref: '#/components/responses/OpenAIAudioBadRequest'
        '404':
          $ref: '#/components/responses/OpenAIAudioModelNotFound'
        '413':
          $ref: '#/components/responses/OpenAIAudioUploadTooLarge'
      x-codeSamples:
        - lang: bash
          label: Translate a WAV file into Spanish
          source: |
            curl http://localhost:11434/v1/audio/translations \
              -F 'model=gemma4:e2b' \
              -F 'file=@audio.wav' \
              -F 'to_language=es'
components:
  schemas:
    OpenAIAudioTranslationRequest:
      allOf:
        - $ref: '#/components/schemas/OpenAIAudioTextRequest'
        - type: object
          properties:
            to_language:
              type: string
              default: en
              description: >-
                Target language as a supported language tag or English language
                name. This is an Ollama extension.
              example: es
    OpenAIAudioTextRequest:
      type: object
      required:
        - model
        - file
      properties:
        model:
          type: string
          description: Model that supports audio input.
          example: gemma4:e2b
        file:
          type: string
          format: binary
          contentMediaType: audio/wav
          description: >-
            WAV recording at up to 384 kHz and two hours. The entire multipart
            upload is limited to 512 MiB.
        language:
          type: string
          description: >-
            Spoken language as a supported language tag or English language
            name. Omit it to let the model detect the language.
          example: fr
        prompt:
          type: string
          description: Optional guidance for models without speech-specific instructions.
        response_format:
          type: string
          description: >-
            Use json for a text field in a JSON object, text for plain text, or
            verbose_json for text and segment metadata. Streaming uses
            server-sent events regardless of this setting.
          enum:
            - json
            - text
            - verbose_json
          default: json
        temperature:
          type: number
          description: >-
            Sampling temperature for the transcription or translation. The
            default is 0.
          default: 0
        stream:
          type: boolean
          default: false
          description: Return server-sent events instead of the selected response format.
    OpenAIAudioTextResponse:
      title: JSON
      type: object
      required:
        - text
      properties:
        text:
          type: string
          description: Transcribed or translated text.
    OpenAIAudioVerboseTextResponse:
      title: Verbose JSON
      type: object
      required:
        - task
        - duration
        - text
        - segments
      properties:
        task:
          type: string
          description: Operation performed, transcribe or translate.
          enum:
            - transcribe
            - translate
        language:
          type: string
          description: >-
            Lowercase English language name. For translations this is the target
            language. For transcriptions it appears when the request supplies a
            language.
        duration:
          type: number
          description: Audio duration in seconds.
        text:
          type: string
          description: Transcribed or translated text.
        segments:
          type:
            - array
            - 'null'
          description: >-
            One segment per processed piece of audio that produced text. This is
            null when no text was produced.
          items:
            type: object
            required:
              - id
              - start
              - end
              - text
            properties:
              id:
                type: integer
                description: Zero-based segment index.
              start:
                type: number
                description: Start time in seconds.
              end:
                type: number
                description: End time in seconds.
              text:
                type: string
                description: Text generated for this segment of audio.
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
    OpenAIAudioTextSuccess:
      description: The transcription or translation in the requested format.
      content:
        application/json:
          schema:
            anyOf:
              - $ref: '#/components/schemas/OpenAIAudioTextResponse'
              - $ref: '#/components/schemas/OpenAIAudioVerboseTextResponse'
          example:
            text: Hola.
        text/plain:
          schema:
            type: string
          example: Hola.
        text/event-stream:
          schema:
            type: string
          example: |+
            data: {"type":"transcript.text.delta","delta":"Hola."}

            data: {"type":"transcript.text.done","text":"Hola."}

    OpenAIAudioBadRequest:
      description: Invalid request or a model without the required audio capability.
      content:
        application/json:
          schema:
            $ref: '#/components/schemas/OpenAIAudioErrorResponse'
          example:
            error:
              message: audio file is empty
              type: invalid_request_error
              param: null
              code: null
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
    OpenAIAudioUploadTooLarge:
      description: The multipart upload exceeds 512 MiB.
      content:
        application/json:
          schema:
            $ref: '#/components/schemas/OpenAIAudioErrorResponse'
          example:
            error:
              message: audio uploads are limited to 512 MB
              type: api_error
              param: null
              code: null

````