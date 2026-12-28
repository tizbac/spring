# Recoil replay imitation-learning pipeline

This branch (`aitrain`) adds replay-to-dataset extraction to `spring-headless`
and provides a PyTorch transformer training script.

## 1. Build the patched headless engine

```bash
cmake --build build --target engine-headless -j 12
```

## 2. Extract training data from replays

The patched engine accepts one or more replay paths and an output directory:

```bash
./build/spring-headless --only-local \
  --ai-extract-out dataset \
  --ai_extract_stride=15 \
  replay1.sdfz replay2.sdfz
```

Or through the helper:

```bash
python tools/aitrain/extract_replays.py --out dataset replay1.sdfz replay2.sdfz
```

To extract every replay in a directory concurrently (default 2 workers) with a
progress bar and idempotent skipping of already completed replays:

```bash
python tools/aitrain/extract_dir.py ~/.spring/demos --out dataset -j 2
```

Completed games get a `.extract_done.json` marker; legacy completed directories
are validated by reading each `samples.bin` to its exact end before being
skipped. `--max-frames N` limits work per replay; `--recursive` searches
subdirectories; `--engine`, `--isolation-dir`, `--spring-data`, `--no-isolation`
and `--engine-arg` handle custom engine/data setups.

Options:

- `--ai-extract-out DIR`: enable extraction and choose the output root.
- `--ai_extract_stride N`: capture state every N simulation frames (default 15 = 0.5 s).
- `--ai_extract_max_frames N`: stop collecting after frame N (0 = full replay).
- `--ai_extract_max_speed=false`: disable the max-speed replay driver.
- `--ai-extract-all-players`: extract every active non-spectator player,
  including losing players (default: winning ally team only).
- `--only-local`: avoid binding network ports while replaying.

While extracting, replay playback is driven as fast as the local client can
consume simulation frames instead of sleeping in real time.

### Player filtering

By default only players on the winning ally team are extracted. Winner IDs
come from the winners recorded in the replay's demo stats
(`CDemoReader::GetWinningAllyTeams` after `LoadStats()`). Replays without
recorded winners, or winning allies with no active non-spectator players, are
skipped with a warning.

Pass `--ai-extract-all-players` (or `--all-players` to `extract_dir.py` /
`extract_replays.py`) to extract active losing players as well. Each player is
marked with `"won": true/false` in `meta.json`; training still filters to
winning players unless `--include-losing-players` is passed to `train.py`.

### Output layout

```
dataset/<replay-stem>/
  meta.json
  map.bin
  player_<num>_<name>/samples.bin
```

`meta.json` contains the replay path/game id, map dimensions/reference to
`map.bin`, winning ally teams, player/team information, unit-definition
metadata (names, health, cost, attack, build power, movement/domain/factory,
commander flag, etc.) and discovered `command_names` (command id -> description
name). `map.bin` stores the raw center heightmap and raw metal
distribution map for the replay map.

Each sample captured for a player contains:

- simulation frame index;
- team resources (`metal`, `energy`, storage, income, pull);
- visible units to that player's ally team, encoded with:
  - unit id and unit-def id (plus static unit-def metadata in `meta.json`);
  - relation: self / ally / enemy / neutral;
  - position and velocity;
  - health / max health / health ratio;
  - attack range and attack power;
  - build power and build progress;
  - flags: selected, can attack, being built, stunned, in LOS, in radar, builder;
  - own-unit active/queued commands (up to 3): command ids, morph flags, queue
    length, and the active command target kind/unit/position;
- commands received from that player during the following stride interval:
  both normal `NETMSG_COMMAND` orders and LuaUI orders arriving through
  `NETMSG_AICOMMAND` / `NETMSG_AICOMMAND_TRACKED` / `NETMSG_AICOMMANDS`
  (`Spring.GiveOrderToUnit*` and other Lua UI widgets):

  - command id (negative ids are build commands, `-unitDefId`);
  - options and up to 8 raw float params;
  - resolved target unit id and target position;
  - selected unit ids at the time of the command;
  - command flags (bit 0 marks commands whose command description action is
    `morph`, allowing canonical morph tokenization).

A sample with zero commands is a no-command example.

All build commands (`cmd_id < 0`) are tokenized as a single canonical `build`
class; the specific target unit is learned as normalized build characteristics
(14 features: mobile/land/air/water/factory/builder/can-attack, normalized
attack range/power, health, metal/energy cost, speed, build power). Morph
commands are tokenized as one canonical `morph` class across units.

### Binary sample format (`samples.bin`)

Little-endian, x86 layout:

- File header (16 bytes):
  - `char magic[8] = "AITRAIN1"`
  - `uint32 version = 2` (reader also accepts legacy v1 files)
  - `uint32 stride`
- Repeated samples:
  - `int32 frame`
  - `uint32 num_units`
  - `uint32 num_commands`
  - `float32 resources[8]` (metal, energy, metal storage, energy storage,
    metal income, energy income, metal pull, energy pull)
  - `num_units` records of 96 bytes (64-byte v1 base + 32-byte v2 order block):
    - `int32 unit_id`, `int32 unit_def_id`
    - `uint8 relation`, `uint8 flags`, `uint16 reserved`
    - `float32 pos[3]`, `float32 vel[3]`
    - `float32 health`, `max_health`, `health_ratio`, `build_progress`,
      `attack_range`, `attack_power`, `build_power`
    - `int32 order_cmd_ids[3]`, `int32 order_target_unit_id`,
      `float32 order_target_pos[2]`
    - `uint8 order_slot_flags[3]`, `uint8 order_queue_count`,
      `uint8 order_target_kind`, `uint8 order_flags`, `uint16 reserved`
  - `num_commands` records:
    - `int32 cmd_id`, `uint8 options`, `uint8 num_params`, `uint16 flags`
      (flags bit 0 = morph command)
    - `float32 params[8]`
    - `int32 target_unit_id`, `float32 target_pos[3]`
    - `uint32 num_selected`, `int32 selected_unit_ids[num_selected]`

Flags: bit 0 selected, bit 1 can attack, bit 2 being built, bit 3 stunned,
bit 4 neutral, bit 5 in LOS, bit 6 in radar, bit 7 builder.
`order_target_kind`: 0 none, 1 position, 2 unit. Order state is captured only
for own units.

### Map file (`map.bin`)

Little-endian: `char magic[8] = "AITMAP01"`, `uint32 version = 1`,
`uint32 height_width`, `uint32 height_height`, `uint32 metal_width`,
`uint32 metal_height`, `float32 min_height`, `float32 max_height`, followed by
`height_width * height_height` raw float32 center heights, then
`metal_width * metal_height` raw uint8 metal distribution values.

## 3. Train the transformer

```bash
python tools/aitrain/train.py \
  --data dataset \
  --out checkpoints/aitrain \
  --epochs 10
```

Training is resumable by default: it loads `--out/last.pt` (falling back to
`best.pt` only if `last.pt` is missing), reloads model, optimizer/scheduler
state when available, the completed epoch and best validation loss, and
continues from the next epoch. `--epochs` is the total target epoch (for
example, resuming an epoch-5 checkpoint with `--epochs 20` runs epochs 6..20).
Use `--resume PATH` for an explicit checkpoint or `--no-resume` to start fresh.
In addition to `last.pt` and `best.pt`, each epoch writes an `epoch_NNNN.pt`
checkpoint and keeps the most recent 10 (`--keep-checkpoints N`).

Dataset readers tolerate partially written/truncated `samples.bin` files from
interrupted extractions: they read all complete samples and the usable portion
of the final sample up to EOF (complete unit records and complete command
records; truncated trailing records are ignored) rather than skipping the
file. Recovered partial samples are reported in the training log.

Performance defaults are tuned for a GPU: `batch_size=32`, four DataLoader
workers with prefetch/persistent workers, vectorized feature construction, and
automatic bf16 AMP on CUDA (override with `--amp none/bf16/fp16`). `--device
cpu` is still supported.

The script prints a per-command-type sample count table (including `NOOP`
target slots up to `--max-commands`) before training, showing command names
from the extracted command descriptions / standard Spring command table along
with `cmd:<id>` for unmatched custom commands, and renders a per-batch
progress bar with running loss, batch rate and ETA for each training and
validation pass. Because most decision frames have no commands, training caps
no-command samples with `--max-noop-fraction` (default `0.5` = at most half of
training samples; `1` keeps all). Command-bearing samples are always kept and
validation still uses the complete split. On resume, the cosine LR scheduler
is re-anchored to the current `--epochs` horizon instead of a previous run's
`T_max`.

The script builds global unit-type and command-token vocabularies, creates a
train/validation split (`--val-fraction`, seeded; whole games when several
replays are present and that stays close to the requested fraction, otherwise
a seeded sample split), and trains `CommandTransformer`:

- encoder over a global resource token + 16x16 map tokens (normalized cell
  position, mean height, height range, metal mean/max/nonzero/rich fractions)
  + visible unit tokens;
- unit tokens use a unit-def embedding, 43 features (the original 31 plus
  sampled height/slope/metal/local-metal, queue size/active-order target
  features, and a commander flag), plus an embedding over up to 3 active/queued
  command tokens per unit; commanders are also kept first when truncating units;
- learned command-slot queries cross-attending the encoded state;
- per-slot heads for:
  - command class (class 0 = `NOOP`, plus canonical `build` and `morph`),
  - normalized target position,
  - pointer over visible units for unit-targeted commands,
  - 14 normalized build characteristics for the canonical `build` command.

History (`--history N`, default 4; `0` disables it) is a context of the last N
**command-bearing decision states**: for every past sample where a command was
issued, the model receives a pooled encoding of that state (including its
active/queued order tokens), the past command token and its target position.
No-command decision frames are not added to the history ring; the history is
chronological with padded invalid slots before the first commands.

Checkpoints (`best.pt` and `last.pt`) include the model config, vocabularies,
the `unit_dictionary` mapping unit names to the game's unit-def ids, the
`unit_build_features` characteristic table and `unit_commander` flags, plus
training args. Checkpoints from the old stateless/31-feature format are not
compatible with the v2 feature dimensions; use `--no-resume` and re-extract
input with the patched v2 engine.
Unit positions and command target coordinates are normalized by each replay's
map width/height (`x / map_width`, `z / map_height`) so maps of different sizes
share the same coordinate representation; map dimensions are not model inputs.

Unit tokens in the game state use the training game's unit-def id dictionary
(for a Tech Annihilation model, the Techa unit id table; saved as
`unit_dictionary` / `state_unit_token_to_unit_id` in the checkpoint). Unknown
or unhandled unit names from another game map to the explicit `<UNK>` token
(index 1, not padding index 0), while the unit's position, health, attack,
build power and other continuous characteristics are still encoded and used by
the transformer.

Some LuaUI widgets issue automated orders; notably Tech Annihilation's
`auto_reclaim_heal_assist-comless.lua` gives idle reclaimers a `CMD.FIGHT`
order at their own position every second, and `unit_immobile_builder.lua`
does the same for immobile builders. Training filters `cmd:16` (`Fight`) by
default via `--ignore-commands cmd:16` (also accepts ids/names like `16` or
`Fight`; pass `--ignore-commands` with no values to keep it). Ignored commands
are excluded from the vocabulary, command slots, order queue features and
history/no-command accounting.

Useful options: `--val-fraction`, `--seed`, `--batch-size`, `--workers`,
`--prefetch-factor`, `--amp`, `--lr`, `--max-units`, `--max-commands`,
`--history`, `--noop-weight`, `--include-losing-players`, `--ignore-commands`,
`--device`, `--resume`, `--no-resume`, `--export-onnx`.

## 4. Export ONNX and run the AI in-game

Export directly after training (or from any checkpoint):

```bash
python tools/aitrain/train.py --data dataset --out checkpoints/aitrain \
  --epochs 100 --export-onnx checkpoints/aitrain/onnx

# or standalone
python tools/aitrain/export_onnx.py \
  --checkpoint checkpoints/aitrain/best.pt \
  --out checkpoints/aitrain/onnx
```

This writes `model.onnx`, `model_meta.json` and the engine-facing
`model_meta.txt`. The ONNX graph has dynamic batch and `num_units` dimensions
and is verified against PyTorch with ONNX Runtime when available. Inputs are
`unit_def_ids`, `unit_features`, `unit_mask`, `global_features`, plus
`unit_order_ids`, `map_features`, `map_mask` and history variants; outputs are
`command_logits`, `target_xy`, `target_unit_logits`, `build_features`.

Put `model.onnx` and `model_meta.txt` inside the game files, e.g. at
`models/aitrain/model.onnx` and `models/aitrain/model_meta.txt` in the game
archive. The native Skirmish AI `AI/Skirmish/RecoilNeuralAI` loads both files
from the game VFS via the AI callback (no external model path required), runs
ONNX Runtime inference, decodes command tokens, and issues unit commands. A
`build` token uses the predicted build-characteristics vector to pick the
closest option among the builder's buildable units; `morph` scans the unit's
supported commands for a morph command and issues it via a custom command.

Build it with:

```bash
# Debian/Ubuntu: install libonnxruntime-dev first (headers are also vendored
# under rts/lib/onnxruntime/include; runtime library is still required)
cmake -S . -B build
cmake --build build --target RecoilNeuralAI -j 8
```

If ONNX Runtime is in a custom location, pass
`-DONNXRUNTIME_INCLUDE_DIR=...` and `-DONNXRUNTIME_LIBRARY=...` at configure.
The AI exposes `modelpath`, `metapath`, `decisioninterval`, `maxunits` and
`debug` in `AIOptions.lua`. Select `RecoilNeuralAI` version `0.1` in the start
script/team AI options.

For quick local testing without packing the model into the game files, set
`RECOIL_NEURAL_ONNX=/path/to/model.onnx` (or `RECOIL_NEURAL_MODEL`). Metadata
defaults to the sibling `model_meta.txt` (`model.onnx` -> `model_meta.txt`) and
can be overridden with `RECOIL_NEURAL_META=/path/to/model_meta.txt`.

## 5. Browse training data with the GUI viewer

`tools/aitrain/viewer.py` starts a local browser-based viewer for extracted
datasets:

```bash
python tools/aitrain/viewer.py   --data /home/tiziano/aitrain_datasets_v3   --port 8765   --open
```

It renders the map height/metal preview, visible units (own/allied/enemy/
neutral/commander/selected), current unit order targets, and command target
arrows. Use the sidebar to switch games/players, scrub or play samples, jump
only between command-bearing frames, reload the dataset directory, and toggle
layers; the right panel lists the sample's commands (with names, targets and
selected counts) and units, with click-to-highlight for units and commands.
Left/Right arrows step samples and Space toggles playback.

## 6. Launch a 1v1 game versus the AI

`tools/aitrain/play_vs_ai.py` generates a start script (human on team 0, the AI
on team 1) and launches the engine:

```bash
python tools/aitrain/play_vs_ai.py \
  --game "Tech Annihilation test-12131-a6a3284" \
  --map "Epic_Black_Dragon_Island_x40_V3.1" \
  --model checkpoints/aitrain/onnx/model.onnx
```

Generate only the start script without launching the engine:

```bash
python tools/aitrain/play_vs_ai.py \
  --game "Tech Annihilation test-12131-a6a3284" \
  --map "Epic_Black_Dragon_Island_x40_V3.1" \
  --write-only
```

This writes `aitrain_1v1_script.txt` in the current directory. Use
`--script-out PATH` to choose another output path, `--headless` or
`--engine PATH` to choose the executable, `--side/--enemy-side` to pick
factions, and `--debug` to log AI decisions. `--model`/`--meta` set the
quick-test environment overrides (`RECOIL_NEURAL_ONNX` /
`RECOIL_NEURAL_META`) automatically; without them the AI reads
`models/aitrain/model.onnx` and `models/aitrain/model_meta.txt` from the game
VFS.
