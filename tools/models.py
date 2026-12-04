"""Manage the models bnk can serve. Every model is a file in configs/ (its settings and where to download it from):
configs/*.json are the defaults, one a model; configs/examples/*.json are variants of them (other slot layouts,
contexts, cards), run by name like the defaults; run.sh's picker lists them under their model.

Your own settings go in configs/local/ (git ignores it, so pulling an update never conflicts with them):
  * configs/local/NAME.json with the name of a shipped config is merged over it, key by key: write only what you
    change, e.g. {"sampling": {"temperature": 0.7}, "server_args": ["--model-id", "x", "--ctx", "131072"]}.
    Objects merge, anything else (lists too) replaces; null removes a key. The shipped config's other settings keep
    following updates.
  * configs/local/NAME.json with a new name is a model of your own (`./models.sh add` writes there).

    ./models.sh list                                 the configured models, and which are downloaded
    ./models.sh download iq3_s [--dir DIR]           download a model and check every file's SHA-256
    ./models.sh add REPO [--include PATTERN] [--name NAME] [--alias ALIAS]
                                                     write configs/local/NAME.json for a GGUF repo on Hugging Face

Where models go: the Hugging Face cache (~/.cache/huggingface/hub, or $HF_HOME / $HF_HUB_CACHE) unless a models
folder is set. `download --dir DIR` sets one: the model goes to DIR/<name>/ and DIR is saved to bnk.env as
BNK_MODELS, so run.sh and later downloads use it too. A model is looked for in BNK_MODELS first, then in the cache.

A config's "source" says what to download:

    "aliases": ["iq3_s"],
    "source": {"repo": "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF", "revision": "ed59f9...",
               "files": ["IQ3_S/...-00001-of-00002.gguf", "IQ3_S/...-00002-of-00002.gguf"]}

`files` lists every shard, the first one first; `revision` pins the commit (omit it to follow the repo's main).
A model downloaded some other way can be given by path instead: "source": {"path": "/models/x-00001-of-00002.gguf"}.
`mmproj` names the repo's vision encoder file (images in chat requests; downloaded with the model);
"mmproj_path" gives one on disk, "mmproj_from" another config's (a converted copy of the same model).
"mmproj_revision" pins the encoder's commit when it differs from the model's (added to the repo later), and
"mmproj_extra" lists files the encoder needs beside it (same commit, same folder): {"file": ..., "sha256": ...}.

Gated repos need a Hugging Face account that accepted the model's terms and a token: `.venv/bin/hf auth login`.
run.sh also uses `resolve CHOICE` (prints the config name and the first shard's path) and `menu` (one line per model
for its picker).
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
CONFIGS = HERE / "configs"
EXAMPLES = CONFIGS / "examples"   # shipped variants (other slot layouts, contexts, cards)
LOCAL = CONFIGS / "local"   # the user's own configs and overrides (ignored by git)
ENV_FILE = HERE / "bnk.env"
CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "bnk"
VERIFIED = CACHE / "verified.json"   # files already hashed: path -> size, mtime, sha256
SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")

# a new config's defaults: Qwen's recommendation for thinking, the speculation settings tuned on IQ3_S
DEFAULTS = {
    "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
    "speculation": {"draft": 4, "draft_min_p": 0.8},
    "thinking_loop_guard": True,
}


def env_models() -> str:
    """The models folder: BNK_MODELS from the environment, else from bnk.env (empty: the Hugging Face cache)."""
    if os.environ.get("BNK_MODELS"):
        return os.environ["BNK_MODELS"]
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            if line.startswith("BNK_MODELS="):
                return line.split("=", 1)[1].strip().strip('"')
    return ""


def save_env(key: str, value: str) -> None:
    lines = [l for l in (ENV_FILE.read_text().splitlines() if ENV_FILE.exists() else []) if not l.startswith(key + "=")]
    ENV_FILE.write_text("\n".join(lines + [f'{key}="{value}"']) + "\n")


def merge(base: dict, over: dict) -> dict:
    """over on top of base: objects merge key by key, other values replace, null removes the key."""
    out = dict(base)
    for k, v in over.items():
        if v is None:
            out.pop(k, None)
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = v
    return out


def load_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text())
    except ValueError as e:
        raise SystemExit(f"{p.relative_to(HERE)}: not valid JSON ({e})")


def shipped() -> dict[str, Path]:
    """The shipped config files by name: the defaults in configs/, the variants in configs/examples/."""
    out = {p.stem: p for p in sorted(CONFIGS.glob("*.json"))}
    for p in sorted(EXAMPLES.glob("*.json")) if EXAMPLES.is_dir() else []:
        if p.stem in out:
            raise SystemExit(f"configs/examples/{p.name} has the name of configs/{p.name}: rename one")
        out[p.stem] = p
    return out


def kind(name: str) -> str:
    """'default' (configs/), 'example' (configs/examples/), or 'local' (the user's own, configs/local/)."""
    if (CONFIGS / f"{name}.json").exists():
        return "default"
    if (EXAMPLES / f"{name}.json").exists():
        return "example"
    return "local"


def configs() -> dict[str, dict]:
    """The shipped configs, each with its configs/local/ override merged in, and the user's own models."""
    out = {n: load_json(p) for n, p in shipped().items()}
    for p in sorted(LOCAL.glob("*.json")) if LOCAL.is_dir() else []:
        out[p.stem] = merge(out[p.stem], load_json(p)) if p.stem in out else load_json(p)
    return dict(sorted(out.items()))


def find(choice: str) -> tuple[str, dict]:
    """A config by its name or one of its aliases (case-insensitive)."""
    for name, cfg in configs().items():
        if choice.lower() in [name.lower()] + [a.lower() for a in cfg.get("aliases", [])]:
            return name, cfg
    raise SystemExit(f"no model '{choice}' in configs/ or configs/local/ (./models.sh list shows them; "
                     f"./models.sh add REPO adds one)")


def locate(name: str, cfg: dict) -> Path | None:
    """The first shard of a downloaded model (every shard present), or None."""
    src = cfg.get("source", {})
    if "path" in src:
        p = Path(src["path"]).expanduser()
        return p if p.exists() else None
    files = src.get("files", [])
    if not files:
        return None
    if env_models():
        d = Path(env_models()).expanduser() / name
        if all((d / f).exists() for f in files):
            return d / files[0]
    from huggingface_hub import try_to_load_from_cache
    paths = [try_to_load_from_cache(src["repo"], f, revision=src.get("revision")) for f in files]
    if all(isinstance(p, str) for p in paths):
        return Path(paths[0])
    return None


def locate_mmproj(name: str, cfg: dict) -> Path | None:
    """The model's vision encoder file when its config names one and it is downloaded."""
    src = cfg.get("source", {})
    if src.get("mmproj_from"):   # the same model in another config (a converted file shares the original's encoder)
        return locate_mmproj(*find(src["mmproj_from"]))
    if src.get("mmproj_path"):
        p = Path(src["mmproj_path"]).expanduser()
        return p if p.exists() else None
    f = src.get("mmproj")
    if not f or "repo" not in src:
        return None
    need = [f] + [x["file"] for x in src.get("mmproj_extra", [])]
    if env_models() and all((Path(env_models()).expanduser() / name / x).exists() for x in need):
        return Path(env_models()).expanduser() / name / f
    from huggingface_hub import try_to_load_from_cache
    rev = src.get("mmproj_revision", src.get("revision"))
    ps = [try_to_load_from_cache(src["repo"], x, revision=rev) for x in need]
    return Path(ps[0]) if all(isinstance(p, str) for p in ps) else None


def resolve_file(name: str, cfg: dict, value: str) -> str:
    """A file a config names ("mtp"): a path as given (~ expanded), a file of the model's own download (listed in
    its source), else a file in bnk's cache directory (~/.cache/bnk)."""
    p = Path(value).expanduser()
    if p.is_absolute():
        return str(p)
    src = cfg.get("source", {})
    if value in src.get("files", []):
        if env_models() and (Path(env_models()).expanduser() / name / value).exists():
            return str(Path(env_models()).expanduser() / name / value)
        if "repo" in src:
            from huggingface_hub import try_to_load_from_cache
            got = try_to_load_from_cache(src["repo"], value, revision=src.get("revision"))
            if isinstance(got, str):
                return got
        return str((Path(env_models()).expanduser() / name / value) if env_models() else CACHE / value)
    return str(CACHE / value)


def effective(name: str, cfg: dict) -> dict:
    """The config run.sh and the server use: overrides merged, file names resolved to paths on this machine."""
    cfg = dict(cfg)
    mtp = cfg.get("mtp")
    if isinstance(mtp, str) and mtp not in ("", "builtin"):
        cfg["mtp"] = resolve_file(name, cfg, mtp)
    return cfg


def remote_files(repo: str, revision: str | None) -> tuple[str, dict[str, dict]]:
    """The commit a revision resolves to, and each file's size and SHA-256 there."""
    from huggingface_hub import HfApi
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    return info.sha, {s.rfilename: {"size": s.lfs.size if s.lfs else s.size, "sha256": s.lfs.sha256 if s.lfs else None}
                      for s in info.siblings}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    done, size = 0, path.stat().st_size
    with open(path, "rb") as f:
        while chunk := f.read(64 << 20):
            h.update(chunk)
            done += len(chunk)
            print(f"\r    checking {path.name}: {100 * done / size:5.1f}%", end="", flush=True)
    print()
    return h.hexdigest()


def verified(path: Path, want: str) -> bool:
    """Whether the file has this SHA-256: hashed once, then remembered while its size and mtime stay the same."""
    try:
        seen = json.loads(VERIFIED.read_text())
    except (OSError, ValueError):
        seen = {}
    real, st = str(path.resolve()), path.stat()
    if seen.get(real) == {"size": st.st_size, "mtime": st.st_mtime, "sha256": want}:
        return True
    if sha256(path) != want:
        return False
    seen[real] = {"size": st.st_size, "mtime": st.st_mtime, "sha256": want}
    CACHE.mkdir(parents=True, exist_ok=True)
    VERIFIED.write_text(json.dumps(seen, indent=1))
    return True


def dump(cfg: dict) -> str:
    """A config in configs/' style: one key per line, short objects and lists inline, the file list one per line."""
    def inline(v):
        if isinstance(v, dict):
            return "{ " + ", ".join(f"{json.dumps(k)}: {json.dumps(x)}" for k, x in v.items()) + " }"
        return json.dumps(v)
    out = []
    for k, v in cfg.items():
        if k == "source":
            body = [f'    {json.dumps(sk)}: ' + ("[\n" + ",\n".join(f"      {json.dumps(f)}" for f in sv) + "\n    ]"
                                                if sk == "files" else json.dumps(sv)) for sk, sv in v.items()]
            out.append(f'  "source": {{\n' + ",\n".join(body) + "\n  }")
        else:
            out.append(f"  {json.dumps(k)}: {inline(v)}")
    return "{\n" + ",\n".join(out) + "\n}\n"


def gb(n: int) -> str:
    return f"{n / 1e9:.1f} GB"


# ---------------------------------------------------------------------------------------------------------- commands
def cmd_list(_a) -> int:
    where = env_models() or "the Hugging Face cache"
    print(f"models folder: {where}\n")
    for name, cfg in configs().items():
        p = locate(name, cfg)
        aliases = ", ".join(cfg.get("aliases", []))
        src = cfg.get("source", {})
        mine = (LOCAL / f"{name}.json").exists()
        k = kind(name)
        tag = ("  [example]" if k == "example" else "") + (
            ("  [your override: configs/local/]" if k != "local" else "  [yours: configs/local/]") if mine else "")
        print(f"  {name}" + (f"  ({aliases})" if aliases else "") + tag)
        print(f"      {'downloaded: ' + str(p) if p else 'not downloaded'}")
        if "repo" in src:
            print(f"      https://huggingface.co/{src['repo']}")
    print("\n./models.sh download NAME   ./models.sh add REPO   ./run.sh NAME")
    return 0


def groups() -> dict[str, list[str]]:
    """The configs by model: those that download the same weights (source repo and first file, or path) are one
    model. Each model is labelled by its configs' common name (Qwen4-35B-A3B-UD-Q8_K_XL for its slot layouts)."""
    by: dict[str, list[str]] = {}
    for name, cfg in configs().items():
        src = cfg.get("source", {})
        key = src.get("path") or f"{src.get('repo', '')}/{(src.get('files') or [''])[0]}" or name
        by.setdefault(key, []).append(name)
    out = {}
    for names in by.values():
        label = os.path.commonprefix(names).rstrip("-_. ") if len(names) > 1 else names[0]
        names.sort(key=lambda n: ({"default": 0, "example": 1}.get(kind(n), 2), n))   # the default first
        out[label or names[0]] = names
    return dict(sorted(out.items(), key=lambda kv: kv[0].lower()))


def describe(name: str, cfg: dict, label: str = "") -> str:
    """A config's line in the picker's second list: its "variant" text if it has one, else its slots and context
    from server_args ("6 slots x 131,072"), else what its name adds to the model's; and whether it is the
    default or yours."""
    sa = cfg.get("server_args", [])
    def arg(k):
        return sa[sa.index(k) + 1] if k in sa and sa.index(k) + 1 < len(sa) else None
    slots, ctx = arg("--slots"), arg("--ctx")
    parts = []
    if cfg.get("variant"):
        parts.append(str(cfg["variant"]))
    elif ctx:
        parts.append((f"{slots} slots x " if slots and slots != "1" else "1 slot, ") + f"{int(ctx):,}")
    elif label and name != label and name.startswith(label):
        parts.append(name[len(label):].strip("-_. "))
    tag = {"default": "default", "example": "", "local": "yours"}[kind(name)]
    return ", ".join(p for p in parts + [tag] if p) or "config"


def cmd_menu(a) -> int:
    """run.sh's picker. Without --model: one line a model, LABEL<tab>status (and how many configs). With --model
    LABEL: that model's configs, NAME<tab>slots x context."""
    g = groups()
    cf = configs()
    if a.model is not None:
        for name in g.get(a.model, []):
            print(f"{name}\t{describe(name, cf[name], a.model)}")
        return 0
    for label, names in g.items():
        st = "ready" if locate(names[0], cf[names[0]]) else "not downloaded"
        print(f"{label}\t{st}" + (f", {len(names)} configs" if len(names) > 1 else ""))
    return 0


def cmd_resolve(a) -> int:
    name, cfg = find(a.choice)
    p = locate(name, cfg)
    print(f"{name}\t{p or ''}")
    return 0 if p else 2


def cmd_effective(a) -> int:
    """Write the model's effective config to the cache directory and print its path (run.sh passes it on)."""
    name, cfg = find(a.choice)
    out = CACHE / "configs" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(effective(name, cfg), indent=2, ensure_ascii=False) + "\n")
    print(out)
    return 0


def cmd_mmproj(a) -> int:
    name, cfg = find(a.choice)
    p = locate_mmproj(name, cfg)
    print(p or "")
    return 0


def cmd_download(a) -> int:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    name, cfg = find(a.model)
    src = cfg.get("source", {})
    if "repo" not in src:
        print(f"{name}: its config has no \"source\" repo to download from")
        return 1
    if a.dir:
        d = str(Path(a.dir).expanduser().resolve())
        if d != env_models():
            save_env("BNK_MODELS", d)
            print(f"models folder set to {d} (saved to bnk.env)")
    root = Path(env_models()).expanduser() / name if env_models() else None
    print(f"{name}: https://huggingface.co/{src['repo']} -> {root or 'the Hugging Face cache'}")
    try:
        commit, info = remote_files(src["repo"], src.get("revision"))
    except GatedRepoError:
        print(f"  this model is gated. Open https://huggingface.co/{src['repo']}, accept its terms (logged in),\n"
              f"  then run .venv/bin/hf auth login and try again.")
        return 1
    except RepositoryNotFoundError:
        print(f"  {src['repo']} is not reachable (renamed, private, or a token is needed: .venv/bin/hf auth login)")
        return 1
    files = list(src["files"])
    rev_of = {f: commit for f in files}
    if src.get("mmproj"):
        vision = [src["mmproj"]] + [x["file"] for x in src.get("mmproj_extra", [])]
        vcommit, vinfo = (commit, info) if "mmproj_revision" not in src else remote_files(src["repo"], src["mmproj_revision"])
        for x in src.get("mmproj_extra", []):   # small files outside LFS: the config carries their checksum
            if x["file"] in vinfo and x.get("sha256"):
                vinfo[x["file"]]["sha256"] = x["sha256"]
        info = {**info, **{f: vinfo[f] for f in vision if f in vinfo}}
        files += vision
        rev_of.update({f: vcommit for f in vision})
    missing = [f for f in files if f not in info]
    if missing:
        print(f"  not in the repo at {commit[:12]}: {', '.join(missing)}")
        return 1
    need = sum(info[f]["size"] or 0 for f in files)
    disk = root or Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub")
    disk.mkdir(parents=True, exist_ok=True)
    have = locate(name, cfg)
    free = shutil.disk_usage(disk).free
    if not have and need > free:
        print(f"  not enough disk space: up to {gb(need)} to download, {gb(free)} free on {disk}")
        return 1
    for f in files:
        want = info[f]
        print(f"  {f} ({gb(want['size'] or 0)})")
        try:
            out = Path(hf_hub_download(src["repo"], f, revision=rev_of[f], local_dir=str(root) if root else None))
        except GatedRepoError:
            print(f"  gated: accept the terms at https://huggingface.co/{src['repo']}, then .venv/bin/hf auth login")
            return 1
        if out.stat().st_size != want["size"]:
            print(f"  wrong size ({out.stat().st_size} bytes, expected {want['size']}): delete {out} and retry")
            return 1
        if not a.no_verify and want["sha256"] and not verified(out, want["sha256"]):
            print(f"  SHA-256 MISMATCH: the file is damaged. Delete {out.resolve()} and run this again")
            return 1
    print(f"done: ./run.sh {cfg.get('aliases', [name])[0]}")
    return 0


def cmd_add(a) -> int:
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    try:
        commit, info = remote_files(a.repo, a.revision)
    except (GatedRepoError, RepositoryNotFoundError) as e:
        print(f"cannot read {a.repo}: {type(e).__name__} (gated or private: .venv/bin/hf auth login)")
        return 1
    ggufs = sorted(f for f in info if f.endswith(".gguf") and (not a.include or fnmatch.fnmatch(f, a.include)))
    # group the files into models: a split model's shards share everything before -0000N-of-0000M
    groups: dict[str, list[str]] = {}
    for f in ggufs:
        groups.setdefault(SHARD.sub("", f).removesuffix(".gguf"), []).append(f)
    groups = {k: v for k, v in groups.items() if "mmproj" not in k.lower() and "mtp" not in Path(k).name.lower()}
    # the vision encoder, when the repo has one (the 16-bit file: the engine converts it to fp16 anyway)
    mm = sorted((f for f in info if f.endswith(".gguf") and "mmproj" in Path(f).name.lower()),
                key=lambda f: (not any(t in f.upper() for t in ("BF16", "F16")), f))
    if len(groups) != 1:
        print(f"{a.repo} has {len(groups)} GGUF models{' matching ' + a.include if a.include else ''}"
              + (": pick one with --include, for example" if groups else "."))
        for k, v in groups.items():
            print(f"  --include '{k}*'   {gb(sum(info[f]['size'] or 0 for f in v))}, {len(v)} file(s)")
        return 1
    stem, files = next(iter(groups.items()))
    name = a.name or Path(stem).name
    path = LOCAL / f"{name}.json"   # the user's: git ignores configs/local/
    if name in shipped():
        print(f"{shipped()[name].relative_to(HERE)} is a shipped config: pick another --name (or put overrides in "
              f"{path.relative_to(HERE)})")
        return 1
    if path.exists() and not a.force:
        print(f"{path.relative_to(HERE)} already exists (--force replaces it)")
        return 1
    LOCAL.mkdir(parents=True, exist_ok=True)
    cfg = {"notes": f"{a.repo} ({Path(stem).name}). Sampling and speculation are bnk's defaults; not tuned yet.",
           "aliases": a.alias,
           "source": {"repo": a.repo, "revision": commit, "files": files, **({"mmproj": mm[0]} if mm else {})},
           **DEFAULTS,
           "server_args": ["--model-id", name, "--max-tokens", "32768", "--slots", "2"]}
    if not a.alias:
        del cfg["aliases"]
    path.write_text(dump(cfg))
    print(f"wrote {path.relative_to(HERE)}: {len(files)} file(s), {gb(sum(info[f]['size'] or 0 for f in files))}")
    print(f"next: ./models.sh download {name}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="the configured models and where they are").set_defaults(fn=cmd_list)
    p = sub.add_parser("download", help="download a model (resumes; checks SHA-256)")
    p.add_argument("model", help="config name or alias")
    p.add_argument("--dir", help="models folder (saved to bnk.env); default: BNK_MODELS, else the Hugging Face cache")
    p.add_argument("--no-verify", action="store_true", help="skip the SHA-256 check (sizes are still checked)")
    p.set_defaults(fn=cmd_download)
    p = sub.add_parser("add", help="write configs/local/NAME.json for a GGUF repo on Hugging Face")
    p.add_argument("repo", help="for example ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF")
    p.add_argument("--include", help="glob picking one model in the repo, for example 'IQ3_S/*'")
    p.add_argument("--name", help="config name (default: the GGUF's name)")
    p.add_argument("--alias", action="append", default=[], help="short name for run.sh (repeatable)")
    p.add_argument("--revision", help="pin this branch or commit (default: main, pinned to its current commit)")
    p.add_argument("--force", action="store_true", help="replace an existing config")
    p.set_defaults(fn=cmd_add)
    p = sub.add_parser("effective", help=argparse.SUPPRESS)
    p.add_argument("choice")
    p.set_defaults(fn=cmd_effective)
    p = sub.add_parser("mmproj", help=argparse.SUPPRESS)
    p.add_argument("choice")
    p.set_defaults(fn=cmd_mmproj)
    p = sub.add_parser("resolve", help=argparse.SUPPRESS)
    p.add_argument("choice")
    p.set_defaults(fn=cmd_resolve)
    p = sub.add_parser("menu", help=argparse.SUPPRESS)
    p.add_argument("--model", help="a model's label (from menu): list its configs")
    p.set_defaults(fn=cmd_menu)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
