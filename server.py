import argparse
import json
import logging
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from time import perf_counter
from urllib.parse import urlsplit


LOGGER = logging.getLogger("dreamserver-nli")
NLI_LABELS = {"contradiction", "entailment", "neutral"}
MAX_REQUEST_BYTES = 1024 * 1024


class RequestError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class Classifier:
    def __init__(self, model_id, device, batch_size, languages):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Install a CUDA-enabled PyTorch build or use --device=cpu.")

        self.torch = torch
        self.model_id = model_id
        self.device = device
        self.batch_size = batch_size
        self.languages = languages
        LOGGER.info("Loading %s on %s", model_id, device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id)
        self.label_ids = {
            label.strip().lower(): index for index, label in self.model.config.id2label.items()
        }
        if self.model.config.num_labels != 3 or self.label_ids.keys() != NLI_LABELS:
            raise ValueError("The checkpoint must define contradiction, entailment, and neutral labels.")
        self.model.to(device).eval()
        self.max_model_len = min(self.model.config.max_position_embeddings, self.tokenizer.model_max_length)

    def model_entry(self):
        return {
            "id": self.model_id,
            "object": "model",
            "type": "nli",
            "default": False,
            "defaultAnalysis": False,
            "defaultEmbedding": False,
            "defaultEntailment": True,
            "supportedLanguages": self.languages,
            "max_model_len": self.max_model_len,
            "ranges": {
                "one": 1,
                "strong": 0.7,
                "medium": 0.5,
                "weak": 0.3,
                "zero": 0,
            }
        }

    def score(self, premise, hypotheses, calculate_reverses="no"):
        results = []
        forward = calculate_reverses != "only"
        reverse = calculate_reverses != "no"
        for start in range(0, len(hypotheses), self.batch_size):
            batch = hypotheses[start:start + self.batch_size]
            premises_batch, hypotheses_batch = [], []
            for hypothesis in batch:
                if forward:
                    premises_batch.append(premise)
                    hypotheses_batch.append(hypothesis)
                if reverse:
                    premises_batch.append(hypothesis)
                    hypotheses_batch.append(premise)

            inputs = self.tokenizer(premises_batch, hypotheses_batch, padding=True, return_tensors="pt")
            if inputs["input_ids"].shape[-1] > self.max_model_len:
                raise RequestError(400, f"A text pair exceeds the model limit of {self.max_model_len} tokens.")

            with self.torch.inference_mode():
                logits = self.model(**inputs.to(self.device)).logits
                scores = logits.float().softmax(dim=-1).tolist()

            rows = iter(scores)
            for index in range(start, start + len(batch)):
                result = {"index": index}
                if forward:
                    row = next(rows)
                    result.update({label: row[i] for label, i in self.label_ids.items()})
                if reverse:
                    row = next(rows)
                    result.update({"reverse" + label.capitalize(): row[i] for label, i in self.label_ids.items()})
                results.append(result)
        return results


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, classifier, **kwargs):
        self.classifier = classifier
        super().__init__(*args, **kwargs)

    @property
    def route(self):
        return urlsplit(self.path).path.rstrip("/")

    def end_headers(self):
        if self.headers.get("Origin") == "null":
            # Electron loads its renderer from a local file.
            self.send_header("Access-Control-Allow-Origin", "null")
        self.send_header("Vary", "Origin")
        super().end_headers()

    def log_message(self, template, *args):
        LOGGER.info("%s - %s", self.address_string(), template % args)

    def send_json(self, status, body):
        data = json.dumps(body, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        if self.route not in {"/de/models", "/de/entailment"}:
            self.send_json(404, {"error": {"message": "Endpoint not found."}})
            return
        self.send_response(204)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        if self.route == "/de/models":
            self.send_json(200, {"object": "list", "data": [self.classifier.model_entry()]})
        else:
            self.send_json(404, {"error": {"message": "Endpoint not found."}})

    def do_POST(self):
        if self.route != "/de/entailment":
            self.send_json(404, {"error": {"message": "Endpoint not found."}})
            return

        try:
            premise, hypotheses, calculate_reverses = self.read_entailment_request()
            started = perf_counter()
            results = self.classifier.score(premise, hypotheses, calculate_reverses)
            LOGGER.info("Scored %d comparison(s) in %.3fs", len(results), perf_counter() - started)
            body = {"model": self.classifier.model_id, "results": results}
        except RequestError as error:
            self.send_json(error.status, {"error": {"message": str(error)}})
            return
        except Exception:
            LOGGER.exception("Entailment request failed")
            self.send_json(500, {"error": {"message": "Classifier failed. See the server log."}})
            return
        self.send_json(200, body)

    def read_entailment_request(self):
        if self.headers.get_content_type() != "application/json":
            raise RequestError(415, "Content-Type must be application/json.")
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError as error:
            raise RequestError(400, "A valid Content-Length is required.") from error
        if length < 1:
            raise RequestError(400, "A JSON request body is required.")
        if length > MAX_REQUEST_BYTES:
            raise RequestError(413, "Request exceeds 1 MiB.")

        try:
            body = json.loads(self.rfile.read(length))
        except (ValueError, RecursionError) as error:
            raise RequestError(400, "Request body must be valid JSON.") from error
        if not isinstance(body, dict):
            raise RequestError(400, "Request body must be a JSON object.")

        model = body.get("model")
        if not isinstance(model, str) or not model.strip():
            raise RequestError(400, "model must be a non-empty string.")
        if model != self.classifier.model_id:
            raise RequestError(404, f"Model not available. Loaded model: {self.classifier.model_id}")

        premise, hypotheses = body.get("premise"), body.get("hypotheses")
        if not isinstance(premise, str) or not premise.strip():
            raise RequestError(400, "premise must be a non-empty string.")
        if not isinstance(hypotheses, list) or any(not isinstance(text, str) or not text.strip() for text in hypotheses):
            raise RequestError(400, "hypotheses must be an array of non-empty strings.")
        calculate_reverses = body.get("calculateReverses", "no")
        if calculate_reverses not in ("no", "only", "always"):
            raise RequestError(400, "calculateReverses must be 'no', 'only', or 'always'.")
        return premise, hypotheses, calculate_reverses


def main():
    parser = argparse.ArgumentParser(description="Serve one NLI classifier over HTTP.")
    parser.add_argument("model", help="Hugging Face model ID or local checkpoint path")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--batch-size", type=int, default=16, help="Comparisons per model batch (default: 16)")
    parser.add_argument("--language", action="append", help="Advertised language code (repeatable, default: en)")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        classifier = Classifier(args.model, args.device, args.batch_size, args.language or ["en"])
        with HTTPServer((args.host, args.port), partial(Handler, classifier=classifier)) as server:
            LOGGER.info("Serving %s at http://%s:%s", args.model, *server.server_address)
            server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Server stopped")
    except Exception:
        LOGGER.exception("Could not start the server")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
