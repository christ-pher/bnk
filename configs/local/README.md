# Your configs

Files here are yours: git ignores them, so `git pull` never conflicts with them and updates never overwrite them.

* **Change a shipped model's settings**: create `configs/local/<same name>.json` with only the keys you change. It
  is merged over `configs/<name>.json` (objects key by key; lists and values replace; `null` removes a key), so the
  rest of the shipped config keeps following updates. For example, `configs/local/Inkling-2-Mini-UD-Q8_K_XL.json`:

  ```json
  {
    "sampling": { "temperature": 0.7 },
    "server_args": ["--model-id", "Inkling-2-Mini", "--max-tokens", "16384", "--slots", "1", "--ctx", "131072"]
  }
  ```

* **Change an example**: the variants in `configs/examples/` work the same way: `configs/local/<example name>.json`
  is merged over it. To make one of them your own starting point, copy it here under a new name.

* **Add a model of your own**: `./models.sh add REPO` writes `configs/local/<name>.json`, or copy a shipped config
  here under a new name. A config that is later removed from `configs/` keeps working if you copy it here first.

`./models.sh list` marks the models with an override or of your own. `"mtp"` (a drafter file) may be a file of the
model's download, a path in `~/.cache/bnk`, or an absolute path.
