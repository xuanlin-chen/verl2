#!/usr/bin/env python3
"""Filter text-only SFT parquet rows by their assembled chat-template length."""

import argparse
import os

import pandas as pd

from verl.utils import hf_tokenizer
from verl.utils.chat_template import apply_chat_template, extract_system_prompt_and_generation
from verl.utils.py_functional import convert_nested_value_to_list_recursive


def sequence_length(tokenizer, messages, system_prompt):
    total = 0
    for index, message in enumerate(messages):
        token_ids = apply_chat_template(
            tokenizer,
            messages=[message],
            add_generation_prompt=False,
            tokenize=True,
        )
        if token_ids and isinstance(token_ids[0], list):
            token_ids = token_ids[0]
        if index != 0 and message["role"] != "system":
            token_ids = token_ids[len(system_prompt) :]
        total += len(token_ids)
    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-length", required=True, type=int)
    parser.add_argument("--messages-key", default="messages")
    args = parser.parse_args()

    tokenizer = hf_tokenizer(args.model)
    system_prompt, _ = extract_system_prompt_and_generation(tokenizer)
    dataframe = pd.read_parquet(args.input)
    lengths = dataframe[args.messages_key].map(
        lambda value: sequence_length(tokenizer, convert_nested_value_to_list_recursive(value), system_prompt)
    )
    filtered = dataframe.loc[lengths <= args.max_length]

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    filtered.to_parquet(args.output, index=False)
    print(
        f"SFT length filter: input={len(dataframe)}, kept={len(filtered)}, "
        f"removed={len(dataframe) - len(filtered)}, max_length={args.max_length}, output={args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
