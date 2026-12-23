"""Compare the public Rust encoder with a local checkpoint in eager PyTorch.

Use "generate" once per snapshot and "check" once per binary and mode.
The Python side never calls DocBERT to obtain tokens, masks or embeddings.
See docs/cuda-audit.md for the environment and acceptance criteria.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from transformers import AutoModel


def read(path):
    return json.loads(path.read_text())


def fingerprint(snapshot):
    files = sorted(snapshot.glob("**/*.safetensors")) + sorted(
        snapshot.glob("**/*.json")
    )
    values = {}
    for path in files:
        with path.open("rb") as stream:
            values[str(path.relative_to(snapshot))] = hashlib.file_digest(
                stream, "sha256"
            ).hexdigest()
    return values


def cases(tokenizer, config):
    # Make the *maximum* length cross both edges of the historical bug.
    # A longer companion in the same batch would make it disappear.
    def document(n):
        prefix = config["document_prefix"] + config.get("prompts", {}).get(
            "document", ""
        )
        words = [
            "key",
            "to",
            "the",
            "index",
            "and",
            "the",
            "database",
            "row",
            "for",
            "each",
            "table",
        ]
        for count in range(n, 0, -1):
            text = " ".join((words * n)[:count])
            if len(tokenizer.encode(prefix + text).ids) == n:
                return text
        raise ValueError(f"could not construct a {n}-token document")

    queries = [
        "find a database row",
        "como usar o índice?",
        "volume control",
        "x",
        "投稿",
    ]
    docs = [
        "Turn the volume up using the buttons on the speaker.",
        "Uma consulta SQL pode usar um índice para localizar a linha.",
        "The database stores an index of row keys.",
        "投稿を検索する。",
        "",
        "1.23.4?! — [version] | id=0",
        " token " * config["document_length"],
    ]
    yield {"name": "queries", "query": True, "texts": queries}
    yield {"name": "documents", "query": False, "texts": docs}
    for n in [65, 66, 96, 128, 129, 130]:
        yield {"name": f"len{n}", "query": False, "texts": [document(n)]}
    yield {
        "name": "ragged",
        "query": False,
        "texts": [document(n) for n in [71, 129, 65, 96]],
    }


@torch.inference_mode()
def generate(snapshot, out, dataset=None, *, make_cases=cases):
    """Reuse the same F32 oracle for custom text batches and the stock probes."""
    out.mkdir(parents=True, exist_ok=True)
    config = read(snapshot / "config_sentence_transformers.json")
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    if dataset is None:
        batches = list(make_cases(tokenizer, config))
        workload = None
    else:
        import scifact

        batches, workload = scifact.cases(dataset, tokenizer, config)
    trunk, info = AutoModel.from_pretrained(
        snapshot,
        local_files_only=True,
        attn_implementation="eager",
        output_loading_info=True,
    )
    if any(info.values()):
        raise ValueError(f"incomplete load {info}")
    trunk.eval().float()
    projections = []
    for module in read(snapshot / "modules.json")[1:]:
        folder = snapshot / module["path"]
        cfg = read(folder / "config.json")
        if (
            cfg["bias"]
            or cfg["activation_function"] != "torch.nn.modules.linear.Identity"
        ):
            raise ValueError(f"unsupported projection {cfg}")
        weights = load_file(folder / "model.safetensors")
        keys = ["linear.weight"] + (
            ["residual.weight"] if cfg.get("use_residual") else []
        )
        if set(weights) != set(keys):
            raise ValueError(f"unexpected weights in {folder}")
        projections.append([weights[key].float() for key in keys])

    reference = {}
    for index, batch in enumerate(batches):
        if workload and index % 16 == 0:
            print(
                f"PyTorch batch {index + 1}/{len(batches)}", file=sys.stderr, flush=True
            )
        name, query = batch["name"], batch["query"]
        kind = "query" if query else "document"
        limit = config[f"{kind}_length"]
        prefix = config[f"{kind}_prefix"] + config.get("prompts", {}).get(kind, "")
        tokenizer.enable_truncation(max_length=limit)
        if query:
            tokenizer.enable_padding(
                length=limit, pad_id=tokenizer.token_to_id("[MASK]"), pad_token="[MASK]"
            )
        else:
            tokenizer.enable_padding()
        encodings = tokenizer.encode_batch([prefix + s for s in batch["texts"]])
        ids = torch.tensor([e.ids for e in encodings])
        mask = torch.tensor([e.attention_mask for e in encodings])
        expand = query and config.get("do_query_expansion", True)
        if expand and config["attend_to_expansion_tokens"]:
            mask.fill_(1)
        x = trunk(input_ids=ids, attention_mask=mask).last_hidden_state
        for weights in projections:
            x = sum(F.linear(x, w) for w in weights)
        valid = torch.ones_like(mask) if expand else mask
        width = valid.sum(dim=1).max().item()
        reference[name] = (F.normalize(x, dim=-1) * valid.unsqueeze(-1))[
            :, :width
        ].contiguous()
        reference[name + ".lengths"] = valid.sum(dim=1)
        if name.startswith("len") and width != int(name[3:]):
            raise ValueError(f"{name} produced {width} tokens")
    save_file(reference, out / "oracle.safetensors")
    (out / "inputs.json").write_text(json.dumps(batches))
    (out / "workload.json").write_text(json.dumps(workload))
    (out / "snapshot.json").write_text(json.dumps(fingerprint(snapshot), indent=2))


def maxsim(outputs, lengths):
    q, d = outputs["queries"], outputs["documents"]
    scores = torch.einsum("iqh,jdh->ijqd", q, d)
    # Padded zero vectors must not win over negative similarities.
    pad = torch.arange(d.shape[1])[None, :] >= lengths[:, None]
    return scores.masked_fill(pad[None, :, None, :], -torch.inf).amax(-1).sum(-1)


def export(binary, args, batches):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "output.safetensors"
        subprocess.run(
            [binary, args.snapshot, args.mode, path], input=batches, check=True
        )
        return load_file(path)


def check(args):
    out = args.directory
    if read(out / "snapshot.json") != fingerprint(args.snapshot):
        raise ValueError("snapshot changed since oracle generation")
    batches = (out / "inputs.json").read_bytes()
    ref = load_file(out / "oracle.safetensors")
    if args.reference_binary:
        original = export(args.reference_binary, args, batches)
        for batch in json.loads(batches):
            name = batch["name"]
            if (
                original[name].shape != ref[name].shape
                or original[name].dtype != torch.float32
            ):
                raise ValueError(f"{name} incompatible reference output")
            key = name + ".lengths"
            if batch["query"]:
                # Neither Rust API exposes query lengths. The independent
                # tokenizer determines which rows must be exactly zero.
                original[key] = ref[key]
            elif not torch.equal(original[key], ref[key]):
                raise ValueError(f"{name} wrong reference lengths or order")
        ref = original
    actual = export(args.binary, args, batches)
    results = {}
    for batch in json.loads(batches):
        name = batch["name"]
        r, a = ref[name], actual[name]
        if r.shape != a.shape or a.dtype != torch.float32:
            raise ValueError(f"{name} expected {r.shape}, got {a.shape} {a.dtype}")
        lengths = ref[name + ".lengths"]
        if not batch["query"] and not torch.equal(actual[name + ".lengths"], lengths):
            raise ValueError(f"{name} wrong lengths or order")
        keep = torch.arange(a.shape[1])[None, :] < lengths[:, None]
        for x in (a, r):
            if not x.isfinite().all() or x[~keep].count_nonzero():
                raise ValueError(f"{name} nonfinite output or nonzero padding")
            norms = x[keep].norm(dim=-1)
            torch.testing.assert_close(norms, torch.ones_like(norms), rtol=0, atol=2e-5)
        cos = F.cosine_similarity(a[keep].double(), r[keep].double())
        results[name] = {
            "tokens": len(cos),
            "min_cos": cos.min().item(),
            "mean_cos": cos.mean().item(),
            "max_abs": (a - r).abs().max().item(),
        }
    workload = read(out / "workload.json") if (out / "workload.json").exists() else None
    extra = {}
    if workload is not None:
        import scifact

        expected, got, results, extra = scifact.compare(
            workload, json.loads(batches), ref, actual, results
        )
    else:
        lengths = ref["documents.lengths"]
        expected, got = maxsim(ref, lengths), maxsim(actual, lengths)
    if args.reference_binary:
        extra["comparison"] = "encoder binaries at fixed precision"
    max_delta = (expected - got).abs().max().item()
    changes = (expected.argmax(1) != got.argmax(1)).sum().item()
    print(
        json.dumps(
            {
                "snapshot": args.snapshot.name,
                "mode": args.mode,
                "batches": results,
                "max_score_delta": max_delta,
                "top1_changes": changes,
                **extra,
            },
            allow_nan=False,
        )
    )
    if not all(row["min_cos"] >= args.min_cos for row in results.values()):
        raise SystemExit(f"token cosine below {args.min_cos}")
    if changes:
        raise SystemExit(f"{changes} queries changed their top document")
    if not max_delta <= args.max_score_delta:
        raise SystemExit(f"MaxSim delta {max_delta} exceeds {args.max_score_delta}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("directory", type=Path)
    actions = parser.add_subparsers(dest="action", required=True)
    generator = actions.add_parser("generate")
    generator.add_argument("--scifact", type=Path, help="path to BEIR scifact.zip")
    compare = actions.add_parser("check")
    compare.add_argument("binary", type=Path)
    compare.add_argument("mode", choices=["cpu", "cuda-f32", "cuda-bf16", "cuda-f16"])
    compare.add_argument(
        "--reference-binary",
        type=Path,
        help="compare directly to a second exporter, retaining the independent shape and length checks",
    )
    compare.add_argument("--min-cos", type=float, required=True)
    compare.add_argument("--max-score-delta", type=float, default=1e-4)
    options = parser.parse_args()
    if options.action == "generate":
        generate(options.snapshot, options.directory, options.scifact)
    else:
        check(options)
