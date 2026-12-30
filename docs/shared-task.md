# Shared Task Walkthrough

This page takes you from a clean machine to a submission for the [StyleMatters shared task](https://stylematters.info/shared-task.html) at ACL 2027.
You check your model, run exactly what is scored, score yourself locally, and then submit.

## Tracks and rules

| Track | `--track` | Ranked by |
|---|---|---|
| General-purpose style representations | `general` | The operational score, over all six STEB tasks |
| Application-oriented style representations | `applications` | Each application on its own: AI-text detection, authorship verification (all, and the hard cases alone) and authorship retrieval |
| Linguistically grounded style representations | `linguistic` | The definitional score |

You can enter one or more tracks with the same model.

- **Every submission must complete the `shared-task` preset**, whichever tracks it enters. `steb submit` refuses incomplete results.
- There are no limits on compute or training data.
- The organizers also evaluate the submitted models on private datasets, so they need access to your model. It can be public, or a private model in a Hugging Face organization that they can read (see [Private models](#private-models)).
- The revision you submit is the one that is evaluated.

| Date | |
|---|---|
| January 11, 2027 | Launch |
| March 15, 2027 | Private test sets announced: domains, applications and languages, no data |
| **April 23, 2027** | **Model submission deadline** |
| May 7, 2027 | Results released to participants |
| May 21, 2027 | System description papers due |
| June 4, 2027 | Notification for system papers |
| June 12, 2027 | Camera-ready |

Deadlines are 23:59 AoE (UTC-12). The [workshop site](https://stylematters.info/shared-task.html) has the latest dates.

**Contact:** Rafael A. Rivera Soto, <rafaelriverasoto@jhu.edu>

## 1. Install

STEB needs Python 3.11, 3.12 or 3.13. Python 3.14 does not work yet. Check with `python3 --version`, and use e.g. `python3.12` below if your default is another version.

```bash
python3 -m venv steb-env
source steb-env/bin/activate
pip install steb
```

The shared task needs STEB 1.1.0 or newer. If you installed STEB before, update it with `pip install -U steb`: version 1.0.0 submits to the earlier `v1` boards without a warning.

A new install gets Transformers 5, which some recent models need. If your environment still has Transformers 4, see [Transformers versions](getting-started.md#transformers-versions).

You do not need to clone the repository. The commands below work from any folder.

## 2. Download the data

```bash
steb download
```

It needs [`git`](https://git-scm.com/downloads), about 6 GB and 30 to 45 minutes. You do not need a Hugging Face account for this step. See [Getting Started](getting-started.md#downloading-datasets) for how failed downloads are retried.
Hugging Face datasets are downloaded on first use, at pinned revisions.

## 3. Check your model

If your model is private or gated, first log in with `hf auth login` (see [step 6](#6-submit)).

```bash
steb check "<org/your-model>" --revision "<commit>"
```

`steb check` loads the model exactly as the shared task will, embeds a few texts, and prints a `PASS` or `FAIL` line per check.
It exits with a non-zero status if any check fails.
It takes seconds for a small model on a CPU.

| Check | What it verifies |
|---|---|
| `load` | The model loads |
| `outputs` | One embedding per text, all finite, not all zeros, and not the same for every text |
| `deterministic` | The same call twice gives the same embeddings |
| `batch_size` | A text gets the same embedding alone as in a batch |
| `batch_content` | A text gets the same embedding whatever the other texts in its batch are |
| `dataset` | Only with `--dataset <name>`: every task of that dataset runs, at its shared-task episode configuration |

Before the checks, it prints how the model was loaded: the model type and loader, pooling, embedding dimension, maximum length, dtype, and the resolved commit.
If this is not what you intended, change `--model-type` (see [Model Loading](usage/cli.md#model-loading)).

`steb check` accepts the loading options of the run commands (`--model-type`, `--revision`, `--truncate`, `--max-tokens`).

Useful options:

| Option | Description |
|---|---|
| `--dataset eWAVE --progress-bar` | Also run one small dataset. This can take an hour on a CPU; a larger `--batch-size`, such as 64, can shorten it |
| `--debug` | Print every embedding difference |
| `--tolerance 1e-2` | Relative difference allowed (default 1e-3, 5e-2 in float16 or bfloat16) |

## 4. Run the shared task

```bash
steb "<org/your-model>" --preset shared-task --revision "<commit>" \
    --output-folder my_results --progress-bar
```

Pass the same loading options as in step 3, so that you run the model you checked.

The `shared-task` preset runs every (dataset, task) pair that the `v1.1` boards score, once, at the episode configuration the boards expect, and nothing else.
It is read from the board file, so it always matches the boards.
The `benchmark` preset runs more: episode sizes 2 and 3, and datasets that are not scored.

Do not use `--truncate` or `--max-tokens` here: those runs are written to `tokens_<N>` subfolders, which are not scored.

To try the preset first on one dataset per task, with every planned run printed (20 to 30 minutes for a small model on a laptop):

```bash
steb "<org/your-model>" --preset shared-task --debug --output-folder my_results
```

To run only some datasets, with the preset's settings:

```bash
steb "<org/your-model>" --preset shared-task --dataset eWAVE sms_spam --output-folder my_results
```

At the end, the run reports how many planned runs have results at their episode configuration.
Existing results are kept; use `--force-rerun` after changing the loading options.

Clustering runs k-means with 50 fixed seeds on the same embeddings, and the `v1.1` boards score the mean V-measure.
This needs STEB 1.1.0 or newer (`pip install -U steb`).

## 5. Score yourself

```bash
steb score my_results --model your-model
```

`steb score` reads your results folder and the board file shipped with STEB.
It needs no other model and no results archive, and other models never change your score.
It writes the tidy scores to `scores.jsonl` (change with `--output`) and prints, for every board:

- your score, or `null` if the board is incomplete;
- the task means (and for the definitional board, the axis and column means);
- which boards you are complete on;
- the runs that are missing, and the runs made at another episode configuration, which do not count;
- the runs whose data differ from the reference data, which do not count either;
- the runs whose data could not be checked ("unverified"), which are scored.

Every run writes a `data.json` next to its `metrics.json`.
It holds a fingerprint of the data the run evaluated: the number of classes and texts, and a SHA-256 of the texts and their labels.
STEB ships the fingerprint that each scored run must have, in `steb/scoring/boards/v1_data.json` (`v1.1` scores the data of `v1`).
A run whose fingerprint differs evaluated other data, usually because a download is incomplete or the processed-data cache is stale, so it does not count.
A run without `data.json`, e.g. one made before STEB wrote it, is still scored, but listed as unverified.
The two `hate_speech` runs are always unverified, because the texts they evaluate depend on the order in which your file system lists a folder.

| Option | Description |
|---|---|
| `--version` | Board version: `v1.1` (default, the shared task), `v1` (the same, but clustering is scored with one k-means seed) or `paper` (the published benchmark) |
| `--model` | Model folder names (or Hub ids) to score. Default: every model in the folders |
| `--output` | The tidy scores file to write (default `scores.jsonl`) |
| `--json` | Print the report as JSON |

Several results folders can be given; when they hold the same run, the first wins.
The model folder name is the last part of the model id, e.g. `LUAR-MUD` for `rrivera1849/LUAR-MUD`.

## 6. Submit

You submit your results from the command line. You need a [Hugging Face](https://huggingface.co) account, but you do not have to join any organization.

Create a token of type **Write** in your [token settings](https://huggingface.co/settings/tokens), and paste it when `hf auth login` asks for it.
A token of type Read cannot open the pull request.
You can answer no to `Add token as git credential?`.

```bash
hf auth login
```

First check your results without sending anything. This does not check that your token may open a pull request:

```bash
steb submit my_results --model "<org/your-model>" --revision "<commit>" --dry-run
```

Then submit:

```bash
steb submit my_results --model "<org/your-model>" --revision "<commit>"
```

`steb submit`:

1. scores your results as `steb score` does, and stops if a run evaluated other data than the reference, if a run of the `shared-task` preset is missing, or if a clustering run lacks the scores of the 50 k-means seeds;
2. asks for your team or author name, whether you are submitting to the shared task and, if so, in which tracks;
3. writes everything to one file, `<name>.submission.json`: these details, your Hugging Face user name, and the metrics and data fingerprint of every run;
4. shows you what it will send and, once you confirm, opens a pull request with that file on [`steb-benchmark/steb-results`](https://huggingface.co/datasets/steb-benchmark/steb-results).

The organizers review the pull request and reply there, so keep its notifications on.
After they merge it and update the page, your model is on the leaderboard.
Do not put anything private in these fields: the pull request is public, and so is the id of your model, even if the model is private.

| Option | Description |
|---|---|
| `--revision` | The commit you evaluated. Default: the commit that STEB loads now without `--revision`, which is printed |
| `--name` | The name on the leaderboard. Default: the model's name |
| `--team` | Your team or author name, instead of being asked |
| `--track` | Submit to these tracks of the shared task, instead of being asked: one or more of `general`, `applications` and `linguistic` |
| `--no-shared-task` | Submit to the leaderboard only, instead of being asked |
| `--run-command` | How to reproduce your results, if you used other options than `--preset shared-task` |
| `--dry-run` | Check and write the file, but send nothing |
| `--check <file>` | Check an existing submission file, as the organizers do |

To correct a submission, run the command again with the same name. This opens a new pull request, so close the earlier one.
The two `hate_speech` runs are always listed as unverified, which is fine.

### Private models

`steb submit` accepts private models, but it cannot check that the organizers can read them.

- A private model under your personal account can only be read by you. Move it to an organization, or make it public. To move it, you must be a member of the organization with at least the `contributor` role.
- In an organization, a private model can be read by the organization's members. Invite the organizers with the `read` role. That role lets them read the other repositories of the organization too, so you may prefer an organization with only this model.

Write to the contact above to ask which accounts to invite.
STEB 1.1.0 asks you to give the organizers access also when the model is in your personal account, where that is not possible.

## FAQ

**`pip install steb` fails with `No matching distribution found`.**
Your Python version is probably not supported. Create the environment again with Python 3.11, 3.12 or 3.13.

**`steb submit` says `Log in to Hugging Face first`, but I am logged in.**
If the `HF_TOKEN` environment variable is set, it is used instead of your login. STEB 1.1.0 shows this message when that token is not valid.
Remove it with `unset HF_TOKEN`, or set it to a token of type Write.
If it is not set, your stored token may have expired: run `hf auth login` again.

**`steb submit` says `Hugging Face request failed, try again` with `Revision Not Found`.**
The model has no such revision. Give a commit that is on Hugging Face with `--revision`.

**`steb download` says `No such file or directory: 'git'`.**
Install [`git`](https://git-scm.com/downloads), then run the command again.

**My model fails `batch_size` or `batch_content`.**
Its embedding of a text depends on the rest of the batch, usually because of padding: for example, last-token pooling that assumes right padding on a left-padded tokenizer.
Such a model gets different scores depending on the batch size.

**A run fails with `CUDA out of memory`.**
Retrieval on `amazon` and `fanfiction` can need more than a 40 GB GPU at the default batch size of 32, as LUAR-MUD does.
Run the same command again with `--batch-size 8`; finished runs are skipped.
A model that passes `steb check` should get the same scores at any batch size.

**My rerun of a leaderboard model gives slightly different probing scores.**
The stored results other than clustering were made before every run started from the same seed, so their probing scores depend on which runs came before them.
A fresh run can differ by up to 0.07 on one probing feature; for LUAR-MUD the v1 operational score was 49.27 against 49.31 on the v1 board.
Other tasks are not affected.

**`steb score` says that clustering runs have no valid `v_measure_per_seed`.**
They were made before STEB 1.1.0, which only stored the score of one k-means seed, so `v1.1` cannot score them.
Run them again with the command that it prints, adding the `--output-folder`, `--revision` and loading options that you used before.
Without `--force-rerun`, finished runs are skipped. The command also repeats the other tasks of these datasets.

**`steb score` lists runs "at another episode configuration".**
They were run with other settings than the boards expect, e.g. with the `benchmark` preset on a dataset whose download is incomplete, or with `-e`/`--n-episodes-per-class`.
Run them again with `--preset shared-task`.

**`steb score` lists runs "whose data differ from the reference".**
The run evaluated other texts or classes than the boards expect, and the line shows how many were expected and found.
Check it with `steb download --verify --only <name>`, delete its folder if it differs and run `steb download` again, then run it again without the processed-data cache:

```bash
steb "<org/your-model>" --preset shared-task --dataset <name> --force-reload --force-rerun --output-folder my_results
```

**`steb score` lists "unverified" runs.**
They have no `data.json`, because they were made before STEB recorded the evaluated data.
Run them again with `--force-rerun` to check them.
