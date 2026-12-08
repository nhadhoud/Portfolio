# On-device DQN for Pong

Interactive project site for Nour Hadhoud. Plain HTML, CSS and JavaScript; no build step or external runtime dependencies.

## Run

From this directory, run `python -m http.server 8082 --bind 127.0.0.1`, then open http://127.0.0.1:8082. Serve over HTTP so the checkpoint can load. Deploy this directory to any static host.

## Controls

- Train: start with random weights against the bottom tracking paddle. Choose 1x, 4x or 16x simulation speed.
- Play your agent: use arrows, A/D or the touch slider against this session's trained network. Focus the game for keyboard control.
- Pretrained AI: challenge the supplied microcontroller checkpoint without modifying it.
- Board A/B switch to training/session play. Pause freezes simulation; reset game clears scores and pending transitions but retains weights. New agent discards session training. Reload also clears session training.
- Replay rankings show the top five priority and similarity candidates at the last sampling step, before updates. Orange marks priority, blue marks similarity, split colours mark overlap, and a dot marks each selected slot. Tables include the score, action and return; similarity candidates follow the original stride-four scan.
- Inspect latest update pauses the game and shows the actual replay sample, pre-update activations, TD error and nonzero weight changes. Click replay slots to read transitions.

## Implementation

`engine.js` ports the supplied `Microcontroller_Code/ai_paddle.py` and game physics: six inputs, sixteen ReLU units, three linear outputs, 163 parameters, learning rate 0.05, discount 0.95, clipped TD error, three-step returns, 97 replay entries and batch size two. Highest stored priority and nearest state among every fourth slot are selected deterministically; duplicate samples are retained. A soft target update uses tau 0.05 every five training steps. Exploration falls from 0.3 to zero over 3,000 updates. The source's terminal return handling and five end-of-round updates are retained.

`checkpoint.json` contains the 163 little-endian float32 weights decoded from the supplied 665-byte `Microcontroller_Code/weights.bin`, header AB 03 06 10 03 A3 00. Its stored update counter is 6,703,997; this is file metadata, not an independently verified training benchmark. It is not guaranteed to beat every opponent.

`main.js` connects the game to the canvas, board controls, network and replay views. The simulation uses fixed 60Hz steps; display updates use requestAnimationFrame. The browser uses JavaScript numbers and browser memory, not CircuitPython allocation or board timing. Random starts are used in each mode. Browser controls replace the accelerometer. The board illustration is simplified.

## Verification

Forward output and one training update (all 163 parameters) were compared against the supplied Python implementation using the original checkpoint, matching within 1e-10. A 20,000-frame training run filled the replay buffer, updated weights and kept every parameter finite. A 100,000-frame checkpoint-versus-tracker run completed with both sides scoring. These checks establish functionality, not convergence or hardware performance.

The page runs locally; publishing and repository migration are separate from the browser port. The source link points to the existing project repository, which may not yet contain this newer local version.
