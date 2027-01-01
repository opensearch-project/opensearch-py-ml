# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""SageMaker inference handler for opensearch-project/opensearch-semantic-highlighter-ja-v1"""

import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import spacy
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer, ModernBertModel, ModernBertPreTrainedModel
from transformers.utils import ModelOutput

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from api_types import HighlightSpan, InferenceResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MAX_LENGTH = 512
STRIDE = 128
THRESHOLD = 0.5
# Longer questions are cut. Each window must keep more than STRIDE tokens for the document.
MAX_QUESTION_TOKENS = 256
# Number of windows (question + part of a document) sent to the model at once.
MAX_WINDOWS_PER_BATCH = 32
IGNORE_INDEX = -100
# Sudachi, which GiNZA uses, rejects input longer than this, so longer documents are cut.
MAX_SUDACHI_BYTES = 49149
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

logger.info(f"Device: {DEVICE}")


@dataclass
class SentenceHighlightOutput(ModelOutput):
    """Output of ModernBertTaggerForSentenceExtraction.

    logits: [batch, sentences, num_labels]. Positions where sentence_mask is False are padding.
    sentence_mask: [batch, sentences]. Whether a sentence exists at the position.
    global_sentence_ids: [batch, sentences]. Sentence index in the document, -100 for padding.
    """

    logits: Optional[torch.Tensor] = None
    sentence_mask: Optional[torch.Tensor] = None
    global_sentence_ids: Optional[torch.Tensor] = None


def mean_pool_by_sentence(
    token_embeddings: torch.Tensor,
    sentence_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Average the token embeddings of each sentence.

    sentence_ids holds the sentence index in the document for each token, and -100 for
    tokens that do not belong to a document sentence. Returns the sentence vectors, the
    sentence mask and the sentence indices.
    """
    batch_size, _, hidden_size = token_embeddings.shape
    valid_tokens = sentence_ids >= 0
    if attention_mask is not None:
        valid_tokens &= attention_mask.to(dtype=torch.bool)
    if not torch.any(valid_tokens):
        return (
            token_embeddings.new_zeros((batch_size, 0, hidden_size)),
            torch.zeros((batch_size, 0), dtype=torch.bool, device=sentence_ids.device),
            sentence_ids.new_full((batch_size, 0), IGNORE_INDEX),
        )

    first_ids = sentence_ids.masked_fill(
        ~valid_tokens, torch.iinfo(torch.int64).max
    ).amin(dim=1)
    first_ids = torch.where(
        valid_tokens.any(dim=1), first_ids, torch.zeros_like(first_ids)
    )
    local_ids = sentence_ids - first_ids.unsqueeze(1)
    local_ids = torch.where(valid_tokens, local_ids, torch.zeros_like(local_ids))
    num_sentences = int(local_ids.masked_fill(~valid_tokens, -1).amax().item() + 1)

    weights = valid_tokens.unsqueeze(-1).to(token_embeddings.dtype)
    sums = token_embeddings.new_zeros((batch_size, num_sentences, hidden_size))
    sums.scatter_add_(
        1,
        local_ids.unsqueeze(-1).expand(-1, -1, hidden_size),
        token_embeddings * weights,
    )
    counts = token_embeddings.new_zeros((batch_size, num_sentences, 1))
    counts.scatter_add_(1, local_ids.unsqueeze(-1), weights)

    vectors = sums / counts.clamp_min(1)
    mask = counts.squeeze(-1) > 0
    global_ids = first_ids.unsqueeze(1) + torch.arange(
        num_sentences, device=sentence_ids.device
    )
    global_ids = global_ids.masked_fill(~mask, IGNORE_INDEX)
    return vectors, mask, global_ids


class ModernBertTaggerForSentenceExtraction(ModernBertPreTrainedModel):
    """Predict for each document sentence whether to highlight it (label 1) or not (label 0).

    Same definition as modeling_highlighter.py in the Hugging Face model repository.
    """

    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.model = ModernBertModel(config)
        self.drop = nn.Dropout(config.classifier_dropout or 0.0)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        sentence_ids: torch.Tensor,
        **kwargs,
    ) -> SentenceHighlightOutput:
        hidden = self.model(
            input_ids=input_ids, attention_mask=attention_mask, **kwargs
        ).last_hidden_state
        vectors, mask, global_ids = mean_pool_by_sentence(
            hidden, sentence_ids, attention_mask
        )
        return SentenceHighlightOutput(
            logits=self.classifier(self.drop(vectors)),
            sentence_mask=mask,
            global_sentence_ids=global_ids,
        )


_model = None
_tokenizer = None
_nlp = None


def model_fn(model_dir):
    """Load the model, the tokenizer and GiNZA"""
    global _model, _tokenizer, _nlp

    model_path = (
        os.path.join(model_dir, "model_files")
        if os.path.exists(os.path.join(model_dir, "model_files"))
        else model_dir
    )
    logger.info(f"Loading model from: {model_path}")

    _tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    _model = ModernBertTaggerForSentenceExtraction.from_pretrained(
        model_path, local_files_only=True
    )
    _model.to(DEVICE)
    _model.eval()

    _nlp = spacy.load("ja_ginza")

    logger.info("Model loading completed")
    return _model


def truncate_contexts(contexts: List[str]) -> List[str]:
    """Cut each document to at most MAX_SUDACHI_BYTES bytes in UTF-8.

    Sentences after the cut are not highlighted. The offsets of the remaining sentences
    are the same as in the original document, because only the end is removed.
    """
    return [
        c.encode("utf-8")[:MAX_SUDACHI_BYTES].decode("utf-8", errors="ignore")
        if len(c.encode("utf-8")) > MAX_SUDACHI_BYTES
        else c
        for c in contexts
    ]


def split_sentences(contexts: List[str]) -> List[List[Tuple[int, int]]]:
    """Split each document into sentences with GiNZA. Returns character offsets."""
    return [
        [(sent.start_char, sent.end_char) for sent in doc.sents]
        for doc in _nlp.pipe(contexts)
    ]


def token_sentence_ids(
    offsets: List[Tuple[int, int]],
    sequence_ids: List[Optional[int]],
    sentence_spans: List[Tuple[int, int]],
) -> List[int]:
    """Give each document token the index of the sentence it overlaps, and -100 to others"""
    ids = [IGNORE_INDEX] * len(offsets)
    sentence_index = 0
    for token_index, ((start, end), sequence_id) in enumerate(zip(offsets, sequence_ids)):
        if sequence_id != 1 or start == end:
            continue
        while sentence_index < len(sentence_spans) and start >= sentence_spans[sentence_index][1]:
            sentence_index += 1
        if sentence_index == len(sentence_spans):
            break
        sentence_start, sentence_end = sentence_spans[sentence_index]
        if start < sentence_end and end > sentence_start:
            ids[token_index] = sentence_index
    return ids


def to_utf16_offsets(text: str, spans: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Convert code point offsets to UTF-16 offsets, which OpenSearch (Java) expects"""
    if text.isascii() or all(ord(c) <= 0xFFFF for c in text):
        return spans
    units = [0]
    for c in text:
        units.append(units[-1] + (2 if ord(c) > 0xFFFF else 1))
    return [(units[s], units[e]) for s, e in spans]


def truncate_questions(questions: List[str]) -> List[str]:
    """Cut each question to at most MAX_QUESTION_TOKENS tokens"""
    offsets = _tokenizer(
        questions, add_special_tokens=False, return_offsets_mapping=True
    )["offset_mapping"]
    return [
        q if len(o) <= MAX_QUESTION_TOKENS else q[: o[MAX_QUESTION_TOKENS - 1][1]]
        for q, o in zip(questions, offsets)
    ]


def highlight_documents(
    questions: List[str], contexts: List[str], threshold: float = THRESHOLD
) -> List[List[HighlightSpan]]:
    """Return the highlighted sentences of each document as UTF-16 offsets"""
    questions = truncate_questions(questions)
    contexts = truncate_contexts(contexts)
    all_spans = split_sentences(contexts)

    encoded = _tokenizer(
        questions,
        contexts,
        truncation="only_second",
        max_length=MAX_LENGTH,
        stride=STRIDE,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
    )
    sample_mapping = encoded["overflow_to_sample_mapping"]
    windows = []
    for w, doc_index in enumerate(sample_mapping):
        windows.append(
            (
                doc_index,
                encoded["input_ids"][w],
                encoded["attention_mask"][w],
                token_sentence_ids(
                    encoded["offset_mapping"][w],
                    encoded.sequence_ids(w),
                    all_spans[doc_index],
                ),
            )
        )

    # Highest probability of each sentence over the windows that contain it.
    best: List[Dict[int, float]] = [{} for _ in contexts]
    pad_id = _tokenizer.pad_token_id
    for batch_start in range(0, len(windows), MAX_WINDOWS_PER_BATCH):
        batch = windows[batch_start : batch_start + MAX_WINDOWS_PER_BATCH]

        def pad(rows, value):
            return pad_sequence(
                [torch.tensor(r) for r in rows], batch_first=True, padding_value=value
            ).to(DEVICE)

        with torch.no_grad():
            out = _model(
                input_ids=pad([b[1] for b in batch], pad_id),
                attention_mask=pad([b[2] for b in batch], 0),
                sentence_ids=pad([b[3] for b in batch], IGNORE_INDEX),
            )
        probs = torch.softmax(out.logits.float(), dim=-1)[..., 1].cpu().tolist()
        masks = out.sentence_mask.cpu().tolist()
        global_ids = out.global_sentence_ids.cpu().tolist()
        for (doc_index, *_), p_row, m_row, g_row in zip(batch, probs, masks, global_ids):
            doc_best = best[doc_index]
            for p, m, g in zip(p_row, m_row, g_row):
                if m and g >= 0:
                    doc_best[g] = max(doc_best.get(g, 0.0), p)

    results = []
    for context, spans, doc_best in zip(contexts, all_spans, best):
        selected = [spans[g] for g, p in sorted(doc_best.items()) if p >= threshold]
        results.append(
            [{"start": s, "end": e} for s, e in to_utf16_offsets(context, selected)]
        )
    return results


def input_fn(request_body: str, request_content_type: str) -> dict:
    """Parse input data"""
    if request_content_type != "application/json":
        raise ValueError(f"Unsupported content type: {request_content_type}")
    return json.loads(request_body)


def predict_fn(input_data: Dict[str, Any], model) -> InferenceResponse:
    """Run prediction for a single document or a batch of documents"""
    start_time = time.time()

    if "inputs" in input_data and input_data["inputs"]:
        inputs = input_data["inputs"]
        questions = [item.get("question", "") for item in inputs]
        contexts = [item.get("context", "") for item in inputs]
        highlights = highlight_documents(questions, contexts)
    elif input_data.get("question") and input_data.get("context"):
        highlights = highlight_documents(
            [input_data["question"]], [input_data["context"]]
        )[0]
    else:
        raise ValueError(
            "Invalid input format. Expected one of:\n"
            "1. {'inputs': [{'question': '...', 'context': '...'}, ...]}\n"
            "2. {'question': '...', 'context': '...'}"
        )

    return {
        "highlights": highlights,
        "processing_time_ms": round((time.time() - start_time) * 1000, 2),
        "device": str(DEVICE),
    }


def output_fn(prediction: InferenceResponse, response_content_type: str) -> str:
    """Format output"""
    if response_content_type != "application/json":
        raise ValueError(f"Unsupported content type: {response_content_type}")
    return json.dumps(prediction)
