"""convert each CS2 match to one ordered list of token IDs."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"


def preprocess(split, tokenizer):
    source = DATA / "cs2/data" / f"{split}-00000-of-00001.parquet"
    output = DATA / "processed" / f"{split}.parquet"
    output.parent.mkdir(exist_ok=True)
    schema = pa.schema([("ids", pa.list_(pa.uint16()))])
    vocab = tokenizer.get_vocab()
    if max(vocab.values()) >= 65536:
        raise ValueError("token IDs exceed uint16 capacity")

    # treat literal markers typed by players as ordinary text
    tokenizer.encode_special_tokens = True
    matches = messages = 0
    temp = output.with_suffix(".tmp")
    with pq.ParquetWriter(temp, schema) as writer:
        for batch in pq.ParquetFile(source).iter_batches(batch_size=512, columns=["turns"]):
            turns = batch.column("turns")
            flat = turns.flatten()
            speakers = flat.field("speaker").to_pylist()
            texts = flat.field("text").to_pylist()
            encoded = tokenizer.encode_batch_fast(texts, add_special_tokens=False)

            # rebuild each match from its original number of turns
            rows = []
            i = 0
            for length in turns.value_lengths().to_pylist():
                ids = [vocab["<match>"]]
                for _ in range(length):
                    ids.append(vocab[f"<{speakers[i]}>"])
                    ids.extend(encoded[i].ids)
                    ids.append(vocab["<eot>"])
                    i += 1
                rows.append(ids)
            writer.write_table(pa.Table.from_pydict({"ids": rows}, schema=schema))
            matches += len(rows)
            messages += i
    temp.replace(output)
    print(f"{split} — {matches:,} matches, {messages:,} messages", flush=True)


if __name__ == "__main__":
    tokenizer = Tokenizer.from_file(str(HERE / "tokenizer.json"))
    for split in ("validation", "train", "test"):
        preprocess(split, tokenizer)
