
import json
import os
import re
import unicodedata

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, BertTokenizer

DEFAULT_MODEL = "csebuetnlp/mT5_multilingual_XLSum"

CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "best_summarizer.json"
)

URL = re.compile(
    r"(?:https?://|www\.)[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]+"
)

INVISIBLE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]"
)

DIACRITICS = re.compile(
    r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]"
)


def clean_text(text):
    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize("NFKC", text)
    text = URL.sub(" ", text)
    text = INVISIBLE.sub("", text)
    text = DIACRITICS.sub("", text)

    return " ".join(text.split())


def lead_summary(text, sentences=1, max_words=40):
    parts = re.split(
        r"(?<=[.!?\u061f])\s+",
        clean_text(text)
    )

    return " ".join(
        " ".join(parts[:sentences]).split()[:max_words]
    )


class NewsSummarizer:

    def __init__(self, model_name=DEFAULT_MODEL, device=None, max_input=512):

        self.model_name = model_name
        self.max_input = max_input

        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.prepare = clean_text

        # Default generation settings
        self.generation = dict(
            max_new_tokens=120,
            min_new_tokens=40,
            num_beams=5,
            no_repeat_ngram_size=3,
            length_penalty=1.5
        )

        tokenizer_class = AutoTokenizer

        # Special preprocessing for mBERT2mBERT
        if "mbert2mbert" in model_name:

            from arabert.preprocess import ArabertPreprocessor

            arabert = ArabertPreprocessor(model_name="")

            self.prepare = lambda t: arabert.preprocess(clean_text(t))

            self.generation = dict(
                max_new_tokens=84,
                num_beams=3,
                repetition_penalty=3.0,
                no_repeat_ngram_size=3
            )

            tokenizer_class = BertTokenizer

        # Load tokenizer
        self.tokenizer = tokenizer_class.from_pretrained(model_name)

        # Load model
        self.model = (
            AutoModelForSeq2SeqLM
            .from_pretrained(model_name)
            .float()
            .to(self.device)
            .eval()
        )

        # Remove conflicting legacy generation limit
        self.model.generation_config.max_length = None

    def summarize_batch(self, texts, batch_size=8, **overrides):

        texts = [
            self.prepare(clean_text(t))
            for t in texts
        ]

        results = [""] * len(texts)

        valid = [
            i for i, t in enumerate(texts) if t
        ]

        for start in range(0, len(valid), batch_size):

            ids = valid[start:start + batch_size]

            inputs = self.tokenizer(
                [texts[i] for i in ids],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_input,
                return_token_type_ids=False
            ).to(self.device)

            # Merge generation settings
            generation_args = {
                **self.generation,
                **overrides
            }

            # Ensure only max_new_tokens controls output length
            generation_args.pop("max_length", None)

            with torch.inference_mode():

                output = self.model.generate(
                    **inputs,
                    **generation_args
                )

            decoded = self.tokenizer.batch_decode(
                output,
                skip_special_tokens=True
            )

            for i, summary in zip(ids, decoded):
                results[i] = summary.strip()

        return results

    def summarize(self, text, **overrides):

        return self.summarize_batch(
            [text],
            **overrides
        )[0]


_instance = None


def get_summarizer():

    global _instance

    if _instance is None:

        name = os.environ.get("SUMMARIZER_MODEL")

        if not name and os.path.exists(CONFIG_PATH):

            with open(CONFIG_PATH, encoding="utf-8") as f:
                name = json.load(f)["model"]

            local = os.path.join(
                os.path.dirname(CONFIG_PATH),
                name
            )

            name = local if os.path.isdir(local) else name

        _instance = NewsSummarizer(name or DEFAULT_MODEL)

    return _instance


def summarize(self, text, **overrides):
    text = clean_text(text)

    print("TEST: NEW SUMMARIZE FUNCTION")
    print("WORD COUNT:", len(text.split()))

    if len(text.split()) < 30:
        return "SHORT TEXT: " + lead_summary(
            text, sentences=2, max_words=40
        )

    return self.summarize_batch([text], **overrides)[0]