"""Distinguish observed media from identical tokens emitted as assistant text."""

import torch


def modality_token_ids(tokenizer):
    result = {}
    for kind, token in enumerate(("<|image_pad|>", "<|video_pad|>", "<|audio_pad|>"), 1):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is not None and tokenizer.convert_ids_to_tokens(token_id) == token:
            result[kind] = token_id
    return result


def input_modality_types(input_ids, assistant_mask, tokenizer):
    if input_ids.shape != assistant_mask.shape:
        raise ValueError("Assistant mask must cover the complete input sequence")
    types = torch.zeros_like(input_ids)
    for kind, token_id in modality_token_ids(tokenizer).items():
        types[(input_ids == token_id) & ~assistant_mask.bool()] = kind
    return types


def text_surrogate_ids(input_ids, types, token_ids):
    """Only for routing/positions; never use this copy for embeddings or labels."""
    if input_ids.shape != types.shape:
        raise ValueError("Modality types must cover the complete input sequence")
    surrogate = 0
    while surrogate in token_ids:
        surrogate += 1
    text_media = torch.zeros_like(input_ids, dtype=torch.bool)
    for token_id in token_ids:
        text_media |= (input_ids == token_id) & (types == 0)
    return input_ids.masked_fill(text_media, surrogate)


def rope_input_ids(input_ids, types, tokenizer):
    return text_surrogate_ids(input_ids, types, modality_token_ids(tokenizer).values())


def pad_input_modality_types(types, attention_mask):
    """Align unpadded per-sample maps with legacy left/right-padded inputs."""
    aligned = torch.zeros_like(attention_mask, dtype=types.dtype)
    for i in range(len(types)):
        keep = attention_mask[i].bool()
        length = int(keep.sum())
        if types.shape[1] < length:
            raise ValueError("Modality map is shorter than the valid input sequence")
        aligned[i, keep] = types[i, :length]
    return aligned
