# DreamServer NLI

A very simple LLM Generated NLI Server for DreamEngine, it merely loads a Hugging Face NLI checkpoint and exposes it via a REST API. The server is designed to be used with DreamEngine when using a 3rd party API instead of a DreamServer. Created Quickly, this is not production level code, it is meant to be used locally only.

## Usage

In a fresh Python virtual environment, install the dependencies and start the server with one Hugging Face NLI checkpoint or a local checkpoint directory.

```sh
python -m pip install -r requirements.txt
python server.py --device=cpu cross-encoder/nli-deberta-v3-small
```

For an NVIDIA GPU, install a CUDA-enabled [PyTorch build](https://pytorch.org/get-started/locally/) and pass `--device=cuda`. The first start with a Hub model ID downloads the checkpoint if it isn't cached. `--host` and `--port` default to `127.0.0.1` and `8766`. The server uses plain HTTP and requires no API key.

## GET /de/models

Returns an OpenAI-style `data` array containing the one loaded model. DreamServer metadata lives directly on the model entry, as expected by `_fetchModels`. The entry includes `supportedLanguages`, `max_model_len`, `type: "nli"`, and `defaultEntailment: true`. Language metadata defaults to English. Use `--language` repeatedly to advertise the languages of another checkpoint.

## POST /de/entailment

Send JSON with the advertised model ID, one `premise`, and an array of `hypotheses`. The optional `calculateReverses` selects which pairs the model evaluates.

| Mode | Scored pairs | Returned fields |
| --- | --- | --- |
| `"no"` (default) | premise → hypothesis | forward scores |
| `"only"` | hypothesis → premise | reverse scores |
| `"always"` | both directions | both sets of scores |

```json
{
  "model": "cross-encoder/nli-deberta-v3-small",
  "premise": "Mara hid the key under the stairs at dawn.",
  "calculateReverses": "always",
  "hypotheses": [
    "Mara hid the key under the stairs.",
    "Mara hid the key in the attic at dawn."
  ]
}
```

The response contains one row per item in `hypotheses`, in the same order. The following scores are examples.

```json
{
  "model": "cross-encoder/nli-deberta-v3-small",
  "results": [
    {"index": 0, "contradiction": 0.01, "entailment": 0.98, "reverseEntailment": 0.12, "neutral": 0.01, "reverseContradiction": 0.02, "reverseNeutral": 0.86},
    {"index": 1, "contradiction": 0.97, "entailment": 0.01, "reverseEntailment": 0.01, "neutral": 0.02, "reverseContradiction": 0.95, "reverseNeutral": 0.04}
  ]
}
```

The index is zero-based. `contradiction`, `entailment`, and `neutral` are softmax scores for `premise → hypothesis`. When requested, `reverseContradiction`, `reverseEntailment`, and `reverseNeutral` are the corresponding scores for `hypothesis → premise`. The server processes up to 16 comparisons per model batch by default, configurable with `--batch-size`. A pair that exceeds the model's token limit returns HTTP 400. An invalid `calculateReverses` mode also returns HTTP 400. An unknown model ID returns HTTP 404.
