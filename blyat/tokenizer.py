"""byte-level BPE for BLYAT-1."""

from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent / "data/cs2/data/train-00000-of-00001.parquet"
OUTPUT = HERE / "tokenizer.json"


SPECIAL_TOKENS = ["<match>", "<eot>", "<pad>"] + [f"<P{i}>" for i in range(1, 11)]


def load_data(path=TRAIN):
    # each row is a match, each turn is one message
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=["turns"]):
        yield from batch.column("turns").flatten().field("text").to_pylist()


def train_tokenizer(vocab_size=8192):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    # keep all 256 bytes so unseen characters can still be encoded
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=SPECIAL_TOKENS,
    )
    tokenizer.train_from_iterator(load_data(), trainer=trainer)
    tokenizer.save(str(OUTPUT))
    return tokenizer


def test_tokenizer():
    tokenizer = Tokenizer.from_file(str(OUTPUT))
    for text in ["rush B", "  gg  ez! ", "привет 😂", "नमस्ते"]:
        encoded = tokenizer.encode(text)
        print(text, encoded.tokens, encoded.ids)
        assert tokenizer.decode(encoded.ids) == text

    for token in SPECIAL_TOKENS:
        assert tokenizer.encode(token).ids == [tokenizer.token_to_id(token)]


if __name__ == "__main__":
    train_tokenizer()
    test_tokenizer()
