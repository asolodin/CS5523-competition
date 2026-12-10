# Vespa setup

Run the commands from the project root with the project environment and Docker running.

```bash
.venv/bin/python vespa/setup.py start
.venv/bin/python vespa/setup.py status
.venv/bin/python vespa/setup.py stop
```

The default index directory is `tmp/vespa/index`. To use another directory under this project's `tmp/`, pass `--index-dir tmp/vespa/my-index` to `start`, `archive`, or `restore`. A different running instance needs its own `--name`, `--query-port`, and `--deploy-port`. Restart an existing container with the same options used to create it.

The default device is `auto`. It builds and uses a CUDA-enabled Vespa image when Docker has an NVIDIA runtime and an NVIDIA GPU is available. Use `--device cpu` or `--device cuda` to choose explicitly. Docker and an NVIDIA container runtime are host prerequisites for CUDA. The setup verifies search readiness. GPU visibility does not establish that a model is using CUDA.

The default Docker memory limit is the host's Docker limit. Set `--memory 16g` on the first `start` to choose a limit. Logs are under `tmp/vespa/logs/`. The container exposes the query and deployment APIs only on localhost, at ports 8080 and 19071 by default.

To package an index for upload, stop every container using it first:

```bash
.venv/bin/python vespa/setup.py stop
.venv/bin/python vespa/setup.py archive
```

The stop command allows five minutes for a graceful shutdown. The archive command prints the archive and SHA-256 file paths. Upload both files to the [Drive folder](https://drive.google.com/drive/folders/1Ijskc3T5RDY0pT8HOTO2Fe6OKf56gXXP). Download the published archive and checksum, verify them, and restore the index:

```bash
.venv/bin/python vespa/download.py
.venv/bin/python vespa/setup.py restore tmp/vespa/downloads/index-20261127T222753Z-f37aa74d.tar.gz --index-dir tmp/vespa/restored
.venv/bin/python vespa/setup.py start --name competition2-vespa-restored --index-dir tmp/vespa/restored --query-port 8081 --deploy-port 19072
```

The download script defaults to the current public files. For a different archive, pass `--archive-id` and `--checksum-id` with the corresponding Google Drive file IDs. Uploading requires a signed-in Google account.

Archives contain the Vespa state and compatibility metadata. When reviews have been fed, they also contain the matching SQLite database and embeddings. Restore checks the checksum, Vespa image version, application package, and CPU architecture. The index destination must be a new directory. The default database and embedding destinations are `tmp/sqlite/yelp.sqlite3` and `tmp/data/vespa/embeddings`; use `--database-output` and `--embeddings-output` to choose different paths. Existing matching files are reused.

The `ltr_review` schema holds training reviews, business features, training-history statistics, and 384-dimensional vectors. Its candidate profile scores business name and category text. EXP6's trained model uses the ranking features to rerank the top 50 candidates.

The `business` schema holds one document per business for EXP5. Its feed uses the shared category embeddings and records its progress in `business_feed.json`.

Build or resume the business feed with `.venv/bin/python experiments/exp5/setup.py`. Run this after restoring an archive that predates the business index.

Build the complete EXP6 pipeline from the training split with:

```bash
.venv/bin/python experiments/exp6/setup.py
```

This creates the training split and database if absent, starts Vespa, computes embeddings, feeds reviews, collects ranking groups, and trains and deploys the model. The embedding, feed, and feature-collection stages resume after interruption. Use `--help` for GPU, memory, batch, and worker options. A pretrained MiniLM model is downloaded on first use and cached under `tmp/artifacts/huggingface`.

Evaluate with `.venv/bin/python experiments/exp6/run.py`. The index archive contains the feed checkpoint and deployed ranking model.
