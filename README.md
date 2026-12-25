# Maipa Studio

Train a small language model from scratch on an Apple silicon Mac. Enter a parameter budget and Studio searches Hugging Face, prepares examples, trains on the GPU with MLX, and keeps the checkpoint with the lowest validation loss. Try the result in the built-in Playground.

![Maipa Studio showing the training controls and automatic setup](studio.png)

## Run locally

Use an Apple silicon Mac, Python 3.12, and an internet connection for dataset discovery. No API key is required.

```sh
git clone https://github.com/MaipaEngine/maipa-studio.git
cd maipa-studio
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python studio.py --open
```

Open [localhost:8080](http://localhost:8080) if the browser doesn't launch. Keep Terminal open. After setup, double-click **Open Maipa Studio.command** to launch again.

1. Start with **100,000** parameters for a quick test. The actual architecture approximates your budget, with a minimum of 546 parameters.
2. Click **Start training**. The chart tracks training and validation loss. Stop early to keep the best completed checkpoint.
3. Open **Playground** and select a saved model. Each message is a separate prompt.

Memory and storage estimates are advisory. **Train anyway** can exhaust memory, freeze the Mac or fill the disk. Start small. This is an experimental trainer. Small models often repeat themselves or give incorrect answers.

## Data and privacy

Studio searches public English text datasets on Hugging Face and scores samples for length, diversity, usability and popularity. The parameter budget influences the queries and sample sizes. Ranking estimates suitability and cannot guarantee accurate content. Search requires network access even when samples are cached. If the Hub rate-limits requests, Studio can use previews or cached examples. If no usable samples are available, retry later.

Studio also reads JSON, JSONL and alternating-line text files in the project root, `data/` and `datasets/`. Keep private files elsewhere. To add local examples, create `data/examples.jsonl` with one pair per line.

```json
{"request":"What does a loop do?","answer":"It repeats a set of instructions."}
```

The server binds to loopback. Training runs locally. Studio sends search terms and dataset requests to Hugging Face. It does not upload your prompts or local files. Models can memorize training data. Review the data before sharing a checkpoint.

## Under the hood

- Decoder-only Transformer with rotary attention, tied embeddings and a byte-level BPE tokenizer.
- Length-bucketed batches, compiled MLX updates, response-only loss and AdamW with warmup and cosine decay.
- Each run starts fresh. Find weights, tokenizer, configuration, metrics and source records under `studio_runs/`. Downloaded samples live in `.hf-ranked/`.
- Run the offline tests with `python -m unittest -v` in the activated environment.

## License

[MIT](LICENSE) covers the Studio code. Datasets have separate terms. Review the dataset cards linked by repository ID in each run's `datasets.json` before using or redistributing data or models.
