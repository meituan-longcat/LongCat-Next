# Copyright (c) 2026 Meituan
# This code is licensed under the MIT License, see the LICENSE file.

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from sft.data.chat_template import (
    EOD_TOKEN,
    ROLE_ASSISTANT,
    ROLE_USER,
    TRAINABLE_END,
    TRAINABLE_START,
    encode_with_trainable_markers,
    process_sample_messages,
)


def make_tokenizer(assistant_prefix=ROLE_ASSISTANT):
    backend = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.chat_template = (
        "{% for message in messages %}"
        "{% if message['role'] == 'assistant' %}"
        + assistant_prefix
        + "{% elif message['role'] == 'user' %}<longcat_user>"
        "{% else %}<longcat_system>{% endif %}"
        "{{ message['content'] }}</longcat_s>"
        "{% endfor %}"
    )
    return tokenizer


def marked_response(assistant_prefix=ROLE_ASSISTANT):
    return (
        ROLE_USER
        + "hello"
        + EOD_TOKEN
        + assistant_prefix
        + TRAINABLE_START
        + "world"
        + TRAINABLE_END
    )


@pytest.mark.parametrize("assistant_prefix", ["<alt_assistant>", "assistant:", "<assistant.+|>"])
def test_custom_assistant_prefix_marks_the_response(assistant_prefix):
    tokenizer = make_tokenizer(assistant_prefix)
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "world"},
    ]

    assert encode_with_trainable_markers(
        tokenizer, messages, assistant_prefix=assistant_prefix
    ) == marked_response(assistant_prefix)


def test_custom_assistant_prefix_preserves_message_masks():
    prefix = "<alt_assistant>"
    tokenizer = make_tokenizer(prefix)
    messages = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "ignore", "assistant_masks": 0},
        {"role": "user", "content": "second"},
        {"role": "assistant", "content": "learn", "assistant_masks": 1},
    ]

    assert encode_with_trainable_markers(tokenizer, messages, assistant_prefix=prefix) == (
        ROLE_USER
        + "first"
        + EOD_TOKEN
        + prefix
        + "ignore"
        + EOD_TOKEN
        + ROLE_USER
        + "second"
        + EOD_TOKEN
        + prefix
        + TRAINABLE_START
        + "learn"
        + TRAINABLE_END
    )


def test_default_assistant_prefix_keeps_existing_markers():
    tokenizer = make_tokenizer()
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "world"},
    ]

    assert encode_with_trainable_markers(tokenizer, messages) == marked_response()


def test_empty_messages_return_empty_text():
    assert encode_with_trainable_markers(make_tokenizer(), []) == ""


def test_masked_final_assistant_is_not_marked():
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "world", "assistant_masks": 0},
    ]

    assert encode_with_trainable_markers(make_tokenizer(), messages) == (
        ROLE_USER + "hello" + EOD_TOKEN + ROLE_ASSISTANT + "world" + EOD_TOKEN
    )


def test_consecutive_assistant_messages_remain_invalid():
    messages = [
        {"role": "assistant", "content": "one"},
        {"role": "assistant", "content": "two"},
    ]

    with pytest.raises(ValueError, match="Consecutive assistant messages"):
        encode_with_trainable_markers(make_tokenizer(), messages)


def test_public_sample_adapter_keeps_legacy_message_support():
    data = {
        "messages": [
            {"from": "human", "value": "hello"},
            {"from": "gpt", "value": "world", "assistant_masks": 1},
        ]
    }

    assert process_sample_messages(make_tokenizer(), data) == marked_response()
