import os, json
from pathlib import Path
import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors

OUT = Path("data")
OUT.mkdir(exist_ok=True)
MAX_DOCS = int(os.getenv("MAX_DOCS", "30000"))
MAX_TEXT_MB = int(os.getenv("MAX_TEXT_MB", "1500"))
VOCAB = int(os.getenv("VOCAB_SIZE", "16000"))

def main():
    print("Streaming Arabic Wikipedia...")
    ds = load_dataset("wikimedia/wikipedia", "20231101.ar", split="train", streaming=True)
    text_path = OUT / "corpus.txt"
    total = 0
    docs = 0
    with text_path.open("w", encoding="utf-8") as f:
        for item in ds:
            text = (item.get("text") or "").strip()
            if len(text) < 80:
                continue
            f.write(text.replace("\x00", " ") + "\n")
            total += len(text.encode("utf-8"))
            docs += 1
            if docs % 1000 == 0:
                print(f"documents={docs}, text_MB={total/1024/1024:.1f}")
            if docs >= MAX_DOCS or total >= MAX_TEXT_MB * 1024 * 1024:
                break
    if docs == 0:
        raise RuntimeError("لم يتم تنزيل أي نص. تحقق من اتصال الإنترنت واسم مجموعة البيانات.")
    print(f"Collected {docs} documents ({total/1024/1024:.1f} MB).")

    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB,
        min_frequency=2,
        special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    tok.train([str(text_path)], trainer)
    tok.post_processor = processors.TemplateProcessing(
        single="[BOS] $A [EOS]",
        pair="[BOS] $A [EOS] $B:1 [EOS]",
        special_tokens=[("[BOS]", tok.token_to_id("[BOS]")), ("[EOS]", tok.token_to_id("[EOS]"))]
    )
    tok.save("tokenizer.json")
    with open("tokenizer_meta.json", "w", encoding="utf-8") as f:
        json.dump({"vocab_size": tok.get_vocab_size(), "pad_token": "[PAD]",
                   "unk_token": "[UNK]", "bos_token": "[BOS]", "eos_token": "[EOS]"}, f, ensure_ascii=False, indent=2)

    print("Encoding corpus...")
    ids = []
    with text_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                ids.extend(tok.encode(line).ids)
    if len(ids) < 10000:
        raise RuntimeError("البيانات قليلة جدًا للتدريب.")
    arr = np.asarray(ids, dtype=np.uint16 if max(ids) < 65536 else np.uint32)
    split = int(len(arr) * 0.98)
    arr[:split].tofile(OUT / "train.bin")
    arr[split:].tofile(OUT / "val.bin")
    print(f"Tokens: {len(arr):,}; train={split:,}; val={len(arr)-split:,}")

if __name__ == "__main__":
    main()
