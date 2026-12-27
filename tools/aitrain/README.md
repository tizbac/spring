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

Options:

- `--ai-extract-out DIR`: enable extraction and choose the output root.
- `--ai_extract_stride N`: capture state every N simulation frames (default 15 = 0.5 s).
- `--ai_extract_max_frames N`: stop collecting after frame N (0 = full replay).
- `--ai_extract_max_speed=false`: disable the max-speed replay driver.
- `--only-local`: avoid binding network ports while replaying.

While extracting, replay playback is driven as fast as the local client can
consume simulation frames instead of sleeping in real time.

### Winner filtering

Only players on the winning ally team are extracted. Winner IDs come from the
winners recorded in the replay's demo stats (`CDemoReader::GetWinningAllyTeams`
after `LoadStats()`). Replays without recorded winners, or winning allies with
no active non-spectator players, are skipped with a warning.

### Output layout

```
dataset/<replay-stem>/
  meta.json
  player_<num>_<name>/samples.bin
```

`meta.json` contains the replay path/game id, map dimensions, winning ally
teams, player/team information, and unit-definition metadata (names, health,
cost, attack, build power, etc.).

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
- the `NETMSG_COMMAND` game commands received from that player during the
  following stride interval (the same commands stored in the replay):
  - command id (negative ids are build commands, `-unitDefId`);
  - options and up to 8 raw float params;
  - resolved target unit id and target position;
  - selected unit ids at the time of the command.

A sample with zero commands is a no-command example.

### Binary sample format (`samples.bin`)

Little-endian, x86 layout:

- File header (16 bytes):
  - `char magic[8] = "AITRAIN1"`
  - `uint32 version = 1`
  - `uint32 stride`
- Repeated samples:
  - `int32 frame`
  - `uint32 num_units`
  - `uint32 num_commands`
  - `float32 resources[8]` (metal, energy, metal storage, energy storage,
    metal income, energy income, metal pull, energy pull)
  - `num_units` records of 64 bytes:
    - `int32 unit_id`, `int32 unit_def_id`
    - `uint8 relation`, `uint8 flags`, `uint16 reserved`
    - `float32 pos[3]`, `float32 vel[3]`
    - `float32 health`, `max_health`, `health_ratio`, `build_progress`,
      `attack_range`, `attack_power`, `build_power`
  - `num_commands` records:
    - `int32 cmd_id`, `uint8 options`, `uint8 num_params`, `uint16 reserved`
    - `float32 params[8]`
    - `int32 target_unit_id`, `float32 target_pos[3]`
    - `uint32 num_selected`, `int32 selected_unit_ids[num_selected]`

Flags: bit 0 selected, bit 1 can attack, bit 2 being built, bit 3 stunned,
bit 4 neutral, bit 5 in LOS, bit 6 in radar, bit 7 builder.

## 3. Train the transformer

```bash
python tools/aitrain/train.py \
  --data dataset \
  --out checkpoints/aitrain \
  --epochs 10
```

The script builds global unit-type and command-token vocabularies, creates a
train/validation split (`--val-fraction`, seeded; whole games when several
replays are present and that stays close to the requested fraction, otherwise
a seeded sample split), and trains `CommandTransformer`:

- encoder over a global resource token + visible unit tokens;
- learned command-slot queries cross-attending the encoded state;
- per-slot heads for:
  - command class (class 0 = `NOOP`, so no-command and command-needed cases are
    both trained directly),
  - normalized target position,
  - pointer over visible units for unit-targeted commands.

Checkpoints (`best.pt` and `last.pt`) include the model config, vocabularies,
the `unit_dictionary` mapping unit names to the game's unit-def ids (for Tech
Annihilation, its unit id table; build command tokens are stored as
`build:<unit-name>` so they stay stable across replays), plus
`build_command_unit_ids` / `unit_id_commands` for converting a predicted build
command token back to the signed Techa command id (`-unitDefId`), and training
args.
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

Useful options: `--val-fraction`, `--seed`, `--batch-size`, `--lr`,
`--max-units`, `--max-commands`, `--noop-weight`, `--device`.
