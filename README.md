---
license: apache-2.0
pipeline_tag: text-generation
tags:
  - hyperflare
  - flare
  - ernie-5.5-flash-preview
  - sm121
  - gb10
  - long-context
  - text-generation
base_model:
  - baidu/ERNIE-5.5-Flash-Preview
---

# ERNIE-5.5-Flash-Preview HYPERFLARE — TP2, GB10

README is under construction, but weights were exported in the `gb10-preview` revision. The mainline Hyperflare does not support the model yet, and you will have to pull [PR#500](https://github.com/NVIDIA/hyperflare-inference/pull/500) to serve it.

A prepared [Hyperflare](https://github.com/NVIDIA/hyperflare-inference) (at [`PR#500`](https://github.com/NVIDIA/hyperflare-inference/pull/500)) runtime
package for **ERNIE-5.5-Flash-Preview** running across two **DGX Sparks** (GB10 / SM121). The base checkpoint for the model is
[`baidu/ERNIE-5.5-Flash-Preview`](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview)
at `fix_me`. This package can be served with vision support, a full **1,048,576-token** context, and around **3.6 million KV tokens**.

[![Static Badge](https://img.shields.io/badge/github-repo-black?style=for-the-badge&logo=github)](https://github.com/hiroshi-ya/ERNIE-5.5-Flash-Preview-HYPERFLARE-GB10-TP2) &nbsp; [![Static Badge](https://img.shields.io/badge/hugging%20face-model%20card-%23FFD21E?style=for-the-badge&logo=huggingface)](https://huggingface.co/hiroshiya/ERNIE-5.5-Flash-Preview-HYPERFLARE-GB10-TP2)

## Before you get your hands on

ERNIE-5.5-Flash-Preview support has not landed in the Hyperflare mainline yet. Serving the model requires pulling an unmerged pull request with an additional manual step. Reproducing the runtime core requires further works. If you don't feel comfortable doing so, wait for [`PR#500`](https://github.com/NVIDIA/hyperflare-inference/pull/500) to be merged.

## How to serve

Prerequisites:

1. A relatively new pair of `rustc` and `cargo`.
2. Two DGX Sparks (FE or variants) connected via ConnectX7. For this package, tensor parallel cannot be set to 4; if you need TP=4, you must export your own package (see [Reproduction](#reproduction)).
3. At least ~170 GiB of available storage space: `hyperflare` needs about 10 GiB to compile, and this package is about `168` GiB.
4. A way to download large files from huggingface.
5. Working Nvidia driver (R580 or later) on both nodes.

### Package properties

```
fix_me
| Model                | ERNIE-5.5-Flash-Preview                   |
| -------------------- | -------------------------------- |
| license              | apache-2.0      |
| architecture         | sm_121                           |
| context              | 1,048,576 tokens                 |
| prefill chunk        | 4,096 tokens                     |
| concurrency          | 4 requests · 2 ranks             |
| default output limit | remaining context                |
| vocabulary           | 154,880                          |
| cache histories      | continuation state, paged latent |
| speculation          | mtp · widths 1, 2, 3, 4, 5, 6    |
```

> [!IMPORTANT]
> You cannot freely modify the properties of this packaged runtime. For example, the `fix_me` was set to `fix_me` during the export, meaning that `flare` cannot use more than 5 speculative tokens when serving this package. The same applies to the concurrency and prefill chunk properties. If you want to adjust the model properties, you have to export your own package. See [Reproduction](#reproduction).

### Obtain `flare`

Install the following build dependencies on both nodes:

```console
# apt install build-essential cmake ninja-build pkg-config protobuf-compiler libssl-dev python3-dev liburing-dev libibverbs-dev
```

If on Fedora:

```console
# dnf install @development-tools cmake ninja-build pkgconf-pkg-config protobuf-compiler openssl-devel python3-devel liburing-devel rdma-core-devel libnl3
```

Then, pull Hyperflare from source:

```console
$ git clone https://github.com/NVIDIA/hyperflare-inference
$ cd hyperflare-inference
$ git checkout b9cac839 # in case a breaking change happens
$ git pull origin pull/500/head --no-rebase #
######
```

You will notice that there is a merge conflict at `fix_me`. We don't need to care about it for now, because it is not a part of `flare`. Simply: 

```console
$ git rm ...
$ git commit -m 'merge 500'
```

We can then proceed to compile `flare`:

```
$ cargo build --release --manifest-path flare-cli/Cargo.toml
```

After a successful compilation, the `flare` executable binary will be generated in `hyperflare-inference/flare-cli/target/release/`.

Since the operation is rather complicated, instead of performing the above steps again on the second node, I recommend that you simply copy the compiled `flare` over.

### Obtain this model package
If you have the `hf` CLI tool:
```console
$ hf download hiroshiya/ERNIE-5.5-Flash-Preview-HYPERFLARE-GB10-TP2 \
    --revision gb10-preview \
    --local-dir /your/desired/path/
```
> [!IMPORTANT]
> You have to specify `--revision` because the `main` branch of this repo does not include the model.

If you do not have `hf`, `flare` itself comes with a `download` function:
```console
$ flare download hiroshiya/ERNIE-5.5-Flash-Preview-HYPERFLARE-GB10-TP2@gb10-preview
```

The `gb10-preview` branch (in the huggingface repository) contains the Hyperflare core that was exported via a patched `ignition`:
```console
fix_me
$ ignition export thinkingmachines/Inkling-2-Mini \
    --gpus 0 \
    --max-concurrency 8 \
    --mtp-draft-tokens 5 \
    --prefill-chunk-size 4096 \
    --speculative-token-capacity 96 \
    --speculative-graph-budget 64
```

If you are not using a shared storage between two nodes, I recommend that you only download the full weights on one node and let `flare` handle the model copy for you since the worker node only needs the `rank-1` weights in its local storage. However, `flare` will not copy the `publisher.json` over, so you will have to manually download that file.

### Connect your DGX Sparks
If you have not done so, connect your DGX Sparks with a QSFP-56 cable to utilize the 200 GbE ConnectX-7. After you plug in the cable, properly configure your RoCE setup. Refer to Nvidia's [guide](https://build.nvidia.com/spark/connect-multiple-sparks/overview) if you don't know how to.

> [!NOTE]
> CUDA runtime and NCCL are not required for serving. `flare`'s cross-node parallelism runs directly on RoCE.

### Serve
Verify the existence of the model:
```console
$ export $MODEL_PATH= # if using /a/customized/path
$ flare inspect $MODEL_PATH
$ # flare inspect baidu/ERNIE-5.5-Flash-Preview # if you downloaded the model using `flare download`
```

Then start the head node:
```console
$ export HEAD_IP=       # IP address of your head node
$ export HEAD_PORT=     # which port to use for head-worker communication
$ export SERVER_IP=     # IP address of your serving address
$ export SERVER_PORT=   # Port of your serving address
$ export MODEL_PATH=    # /path/to/GLM-5.3-Flash-HYPERFLARE-GB10-TP2
$ flare run $MODEL_PATH \
    --publisher-keys $MODEL_PATH/publisher.json \
    --rendezvous $HEAD_IP:$HEAD_PORT \
    --host $SERVER_IP \
    --port $SERVER_PORT \
    --rank 0 \
    --gpus 0
```

After that, start the worker node:
```console
$ export HEAD_IP=       # IP address of your head node
$ export HEAD_PORT=     # which port to use for head-worker communication
$ export MODEL_PATH=    # /path/to/GLM-5.3-Flash-HYPERFLARE-GB10-TP2
$ flare run \
    --publisher-keys $MODEL_PATH/publisher.json \
    --rendezvous $HEAD_IP:$HEAD_PORT \
    --rank 1 \
    --gpus 0
```

Without specifying model's path, `flare` will copy the `rank-1` weights to your worker node for you. You still need to download the `publisher.json` file on your worker node if you have never run a model published by me on your worker node before.

When serving for the first time, `flare` will ask you if you trust the publisher (on both nodes). After you trust the publisher, `flare` will generate/update the `trust.toml` in `~/.config/flare/` by default, and the `--publisher-keys` argument will no longer be needed in the future.

```console
$ curl http://$SERVER_IP:$SERVER_PORT/v1/models # check if alive
$ curl http://$SERVER_IP:$SERVER_PORT/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "baidu/ERNIE-5.5-Flash-Preview",
    "messages": [
      {"role": "user", "content": "hi how are you"}
    ],
    "temperature": 1.0,
    "top_p": 0.95
  }'
```
## Reproduction
