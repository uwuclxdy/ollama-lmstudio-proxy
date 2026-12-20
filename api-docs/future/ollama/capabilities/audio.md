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

# Audio

> Transcribe audio files into text with models that accept audio input.

Audio models can turn speech in a WAV file into a transcript.

## Quick start

Start [Ollama](https://docs.ollama.com/quickstart.md), then download Gemma 4 E2B, which supports audio input:

```shell theme={"system"}
ollama pull gemma4:e2b
```

Transcribe a recording from the terminal. Replace `./audio.wav` with the path to your WAV file:

```shell theme={"system"}
ollama run gemma4:e2b --think=false ./audio.wav "Transcribe the audio exactly as spoken. Output only the spoken words."
```

## Transcribe audio with the API

Upload a WAV file to the OpenAI-compatible `/v1/audio/transcriptions` endpoint. The examples below read `audio.wav` from the current directory and print the transcript.

> [tab] cURL
>
> ```shell theme={"system"}
> curl http://localhost:11434/v1/audio/transcriptions \
>   -F "model=gemma4:e2b" \
>   -F "file=@audio.wav" \
>   -F "response_format=text"
> ```

> [tab] Python
>
> ```python theme={"system"}
> from openai import OpenAI
>
> client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
>
> with open("audio.wav", "rb") as audio:
>     transcript = client.audio.transcriptions.create(
>         model="gemma4:e2b",
>         file=audio,
>     )
>
> print(transcript.text)
> ```

> [tab] JavaScript
>
> ```javascript theme={"system"}
> import fs from 'node:fs'
> import OpenAI from 'openai'
>
> const openai = new OpenAI({ baseURL: 'http://localhost:11434/v1', apiKey: 'ollama' })
>
> const transcript = await openai.audio.transcriptions.create({
>   model: 'gemma4:e2b',
>   file: fs.createReadStream('audio.wav'),
> })
>
> console.log(transcript.text)
> ```

See [OpenAI compatibility](https://docs.ollama.com/api/openai-compatibility.md#v1audiotranscriptions) for supported formats, language options, and streaming.
