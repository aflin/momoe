# MoMoE for a program: the JSON commands

For an app that drives MoMoE (Rampart Studio is the first): ask what MoMoE runs and recommends, set a model up, start
it, watch it and remove it, reading one JSON document per command.

- **stdout holds one JSON document and nothing else.** Every message, the tools' output included, goes to stderr (show
  it as the log). The document has `"schema": 1`. New fields may be added; an existing field keeps its meaning.
- **Errors:** a non-zero exit and `{"schema": 1, "ok": false, "error": "...", "hint": "..."}`: setup's own sentence and
  its advice.
- **Nothing is asked** under `--json` (as `--yes`): setup's defaults and recommendations are used.
- `XDG_CONFIG_HOME` (Linux, macOS) or `APPDATA` (Windows) keeps setup's settings in your app's folder. With
  `--leave-model-folder`, nothing is written beside a `--gguf` file. Sizes are in bytes, or GB with `_gb` in the name.
  GPUs are numbered as nvidia-smi numbers them.

## What MoMoE offers here: `momoe models --json [--family F] [--all]`

`pc`: the OS, the backend (`cuda`, `hip`, `metal`, `cpu`), RAM, CPU and GPUs. `families`: one entry per family setup
offers on this machine (`--all`: also those it does not, with `runs_here: false` and `why_not`):

- `id` (what `--family` takes), `title`, `by`, `about`, `license`, `arch`.
- `engine`: what runs it here (`strata`, `strata-q4`, `momoe-cuda`, `momoe-metal`, `strata-dsv41`, `strata-inkling`).
  Qwen4 on a PC also has `engine_with_images` and `engine_note`: with pictures it runs `momoe-cuda` (the engine with
  the image encoder), text only its own faster engine. `inspect` and `options` give the engine for the choice made
  (`--mmproj FILE`, `--vision`), and the other one beside it.
- `images`, and `drafting`: its kind (`mtp`, `dflash2`, `dspark`), whether it is on here by default, and why.
- `sizes`: `id` (what `--model` takes), `about`, `download_gb`, `ram_gb` (setup's figure), `fits` (`yes`, `tight` or
  `no` for this RAM), `recommended` (setup's choice here), `in_menu` (false: a size setup takes but does not list), and
  `files`. Each file has `role` (`model`, `mmproj`, `draft`, `table`), `repo`, `revision`, `path`, `bytes` and
  `sha256`, the way setup downloads it. A drafter file says whether it is `used_here`. The GSQ-RCO files have no pinned
  size or SHA-256: setup checks them against their own tensor directories (`checked_by`). A file a newer pin replaced
  lists the earlier versions under `previous` (`bytes`, `sha256`, `about`, `kept`, `kept_in_your_folder`): every
  version any MoMoE commit pinned that setup does not offer now (data/released_files.json). One already on a disk is
  used as it is: keep it, do not download the current one, and do not read its other hash as a damaged file. `kept`
  false (Qwen4's MTP file of 2026-12-04 so far): setup downloads the current one in its own folders, where it is
  faster; in a folder of your own (`--gguf-dir`, `--gguf`, `--draft FILE`) it is kept too (`kept_in_your_folder`),
  with the settings that suit it.

Download a size's files by repository, revision and path, then set it up with `momoe setup --gguf` on its first model
file. A listed model's files are recognised by their names and sizes, and set up with that model's own settings.

## One file: `momoe inspect FILE --json [--mmproj FILE] [--draft FILE]`

What the file is (`arch`, `layers`, `experts`, `experts_per_token`, `embedding`, `mtp_layers`, `routed_expert_bits`),
whether MoMoE runs it here (`runs`, `why_not`, `engine`), whose settings it would get (`family`), and `listed` when it
is a listed model's file. `images.mmproj` and `drafting.draft` check the companions you name. `ok` is `true` (it fits),
`false` (it does not, `why`) or `null` (the file does not say enough to check). A draft layer fits when the model has a
drafter here, and the draft has the model's architecture (an MTP head carries its model's; a DFlash 2 or DSpark drafter
says `dflash`), the model's width, and does not name another model. An image encoder fits when its projection width is
the model's embedding. `same_model` says whether the file names the same model as the model file (its name, base name
or base model); an encoder of the right width named for another model loads, with a `note`. Setup runs the same checks
on `--draft FILE` and `--mmproj FILE`: what does not fit is refused, and the `note` is a warning. `ram_gb`, and
`prepared_gb` with `prepared_note`: about what setup will write in its data folder.

## A model's options here: `momoe options --json (--gguf FILE | --family F [--model M]) [--gpu N]`

Every option setup takes for that model: `flag`, `label`, `type` (`choice`, `int`, `float`, `bool`), `choices` (with
`recommended`, `experimental`, `note`), `default`, `min` and `max`, and `help` (setup's own). An option that does not
apply here has `applies: false` and `why`; one that depends on another has `applies_if`. Pass the chosen values back
to `momoe setup`. `--port`, `--host`, `--api-key` and `--gpu` are yours to set.
`--context` lists sizes up to the model's own trained length: its file's (with `--gguf FILE`), else the family's (Qwen4, GLM-5.3, DeepSeek, MiniMax and others: 1M; LFM2.5: 128K). Sizes past 256K that were not run on this engine are `experimental`, with a `note`; the trained length's own entry says so in its `note`. Strata's engine (Flash-Next on a PC) lists 384K and 512K as before, with rope scaling.
With drafting off, Strata's engine still gets `--spec 4` (its native pack needs that window to decode), not `--spec-min-p`. `estimate` gives the RAM setup's
figure. VRAM and speed are not known before setup runs.

## Set up: `momoe setup ... --json`

```
momoe setup --gguf FILE [--mmproj FILE|none] [--draft FILE|off] --leave-model-folder \
            --config-name NAME --no-start --gpu N --port P [options] --json < /dev/null
```

`--progress-file FILE` appends setup's progress to FILE as JSON lines: `{"event": "step", "step", "name"}` for each step,
and `{"event": "bytes", "what", "done", "total"}` for a download or a file's checksum, at most once a second for each
file, and at its end.

The result: `config`, `config_name` (the name `momoe start` and `momoe remove` take), `model`, `port`, `gpu`, `context`, `images`, `drafting`, `engine`,
`prepared_bytes` (what it made in the data folder), `byo` (where an unlisted file came from) and `warnings`. A
running model is stopped first: setup measures the free VRAM.

## Watch: `momoe status --json`

`running`, `ready`, `state` (`stopped`, `starting`, `ready`), `activity` (the server log's last line while it starts),
`version`, `release`, `model`, `config`, `config_name` (as `setup --json` gives it), `gpus`, `pid`, `pids` (`server`, `engine`, `image_encoder`:
nvidia-smi lists the GPU's memory under the engine, not the server), `vram_mib` and `vram_by_process`, `ram_mib`,
the URLs (`base_url`, `openai_url`, `anthropic_url`, `health_url`), `max_context`, `images`, `api_key_required` and
`log`. Exit 0 while it runs, 3 when it does not. The API key itself is never in it.

## Version: `momoe --version --json`

`version`, `commit`, `build`, `cuda`, `release` (also `momoe version`; `-V`). A release reads its `RELEASE.json`
(`build` such as `linux-x86_64-cu13` or `macos12-arm64`, `release` true); a source checkout gives `git describe` of
the `momoe-*` tags (`0.1.8`, or `0.1.8-3-g1234abcd` past it, `-dirty` with local changes), `build` `source` and
`release` false; anything else `version` null. `momoe status --json`'s `version` is the same (before 0.1.8 it was null
in a source checkout). Without `--json`: one line, `MoMoE 0.1.8 (linux-x86_64-cu13, CUDA 13.0, commit 1234abcd5)`.

## Remove: `momoe remove NAME --yes --json`

The config, its logs, its pack and what setup made for it (Qwen4's trunk view, a draft layer in the pack, the finish
marks in `marks/`) are deleted. Files that other configs use are kept (`kept_for_other_configs`); `--wipe` deletes
those configs too. A `--gguf` file and its companions outside MoMoE's folders are never touched. `deleted` lists what
went. `--dry-run` lists it without deleting. Without `--yes`, `--wipe` or `--dry-run`, `--json` deletes nothing and
says so.

## After an update

`./update.sh` (`setup --update`) checks every config made from your own GGUF against the current rules. It names one
that should be set up again (a listed model's file now, a file that no longer runs, a draft layer that is another
model's) with the command to do it, and under `--json` in `warnings`. It does not rewrite it: the options it was set
up with are not in the config.
