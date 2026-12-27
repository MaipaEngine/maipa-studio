# Maipa Studio

Train a small language model from scratch on an Apple silicon Mac or a Linux PC with an NVIDIA GPU. Enter a parameter budget and Studio searches Hugging Face, prepares examples, trains on the GPU with MLX (Metal or CUDA), and keeps the checkpoint with the lowest validation loss. Try the result in the built-in Playground.

![Maipa Studio showing the training controls and automatic setup](studio.png)

## Run locally

Use Python 3.12 and an internet connection for dataset discovery. No API key is required. You also need one of these:

- An Apple silicon Mac.
- Linux with glibc 2.39 or later (such as Ubuntu 24.04), an NVIDIA GPU of the Turing generation or newer, and driver 550.54.14 or later. The CUDA libraries install with the Python packages.

```sh
git clone https://github.com/MaipaEngine/maipa-studio.git
cd maipa-studio
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python studio.py --open
```

Open [localhost:8080](http://localhost:8080) if the browser doesn't launch. Keep Terminal open. On a Mac, after setup you can double-click **Open Maipa Studio.command** to launch again.

On Linux, check that MLX can see the GPU. This should print `True`. If it prints `False`, training falls back to the much slower CPU. The first run spends about half a minute compiling GPU kernels, which MLX then caches.

```sh
python -c "import mlx.core as mx; print(mx.cuda.is_available())"
```

If the import fails with `undefined symbol: cublasSetEnvironmentMode`, `LD_LIBRARY_PATH` points at an older system CUDA. Run `unset LD_LIBRARY_PATH` before starting Studio so MLX uses the CUDA libraries installed with it.

If the GPU is on a remote machine, omit `--open`, forward the port with `ssh -L 8080:localhost:8080 your-host`, and open the same address locally.

To reach it through an HTTPS proxy instead, set `STUDIO_PUBLIC_HOST` to the proxy's hostname and `STUDIO_TOKEN` to a random value (`openssl rand -hex 32`). Studio then listens on all interfaces and requires the token. Open `https://<host>/?key=<token>`. Anyone with that link can train and chat, so keep it private.

1. Start with **100,000** parameters for a quick test. The actual architecture approximates your budget, with a minimum of 546 parameters.
2. Click **Start training**. The chart tracks training and validation loss. Stop early to keep the best completed checkpoint.
3. Open **Playground** and select a saved model. Each message is a separate prompt.

Memory and storage estimates are advisory. **Train anyway** can exhaust memory, freeze the computer or fill the disk. Start small. This is an experimental trainer. Small models often repeat themselves or give incorrect answers.

## Data and privacy

Studio searches public English text datasets on Hugging Face and scores samples for length, diversity, usability and popularity. The parameter budget influences the queries and sample sizes. Ranking estimates suitability and cannot guarantee accurate content. Search requires network access even when samples are cached. If the Hub rate-limits requests, Studio can use previews or cached examples. If no usable samples are available, retry later.

Studio also reads JSON, JSONL and alternating-line text files in the project root, `data/` and `datasets/`. Keep private files elsewhere. To add local examples, create `data/examples.jsonl` with one pair per line.

```json
{"request":"What does a loop do?","answer":"It repeats a set of instructions."}
```

The server binds to loopback unless you set up remote access. Training runs locally. Studio sends search terms and dataset requests to Hugging Face. It does not upload your prompts or local files. Models can memorize training data. Review the data before sharing a checkpoint.

## Under the hood

- Decoder-only Transformer with rotary attention, tied embeddings and a byte-level BPE tokenizer.
- Length-bucketed batches, compiled MLX updates, response-only loss and AdamW with warmup and cosine decay.
- Metal and CUDA share the same training code and checkpoint format. Training uses one GPU.
- Each run starts fresh. Find weights, tokenizer, configuration, metrics and source records under `studio_runs/`. Downloaded samples live in `.hf-ranked/`.
- Run the offline tests with `python -m unittest -v` in the activated environment.

## License

[MIT](LICENSE) covers the Studio code. Datasets have separate terms. Review the dataset cards linked by repository ID in each run's `datasets.json` before using or redistributing data or models.
