#!/usr/bin/env node
// mock_ts_bridge.mjs — a stand-in for ts_bridge/dist/ts_engine_bridge.mjs that plays pseudo-random legal moves
// but is STRICT about the protocol: every request the C++ side sends is checked against the invariants the real
// bridge/engine rely on, and any violation is reported back as {"ok":false,"error":...}, which makes the C++
// test fail loudly. Used by tests/smoke_tsbridge.cpp so the C++ <-> Node plumbing can be tested without the
// real (slow, ~1 s/decision) engine.
import * as readline from 'node:readline';
import * as fs from 'node:fs';

// Failure injection for the C++ tests:  MOCK_FAIL_AFTER=N  -> exit abruptly after N act requests (a crash);
//                                       MOCK_BAD_INDEX=1   -> answer with an out-of-range action index.
const failAfter = Number(process.env.MOCK_FAIL_AFTER || 0);
const badIndex = process.env.MOCK_BAD_INDEX === '1';
let seed = 12345, faction = -1, started = false;
let lastTurn = 0, setupSeen = false, actsLogged = 0, ownActs = 0, requests = 0, combatsSeen = 0, spawnsSeen = 0, revealedEnemySeen = 0;
const rnd = (n) => { seed = (Math.imul(seed, 1103515245) + 12345) & 0x7fffffff; return seed % n; };
const out = (o) => fs.writeSync(1, JSON.stringify(o) + '\n');

const FORMATION = (f) => {
  const y = f === 0 ? [0, 1, 2] : [6, 5, 4];
  const suits = f === 0 ? [1, 2] : [0, 3];
  return [
    { x: 0, y: y[0], rank: 1, suit: suits[0] }, { x: 6, y: y[0], rank: 1, suit: suits[1] },
    { x: 3, y: y[0], rank: 0, suit: 4 }, { x: 2, y: y[1], rank: 13, suit: suits[0] },
    { x: 4, y: y[1], rank: 13, suit: suits[1] }, { x: 3, y: y[2], rank: 12, suit: suits[0] },
    { x: 1, y: y[1], rank: 12, suit: suits[1] },
  ];
};

function check(cond, msg) { if (!cond) throw new Error('PROTOCOL VIOLATION: ' + msg); }

function act(req) {
  requests++;
  if (failAfter && requests > failAfter) process.exit(3);
  check(started, 'act before new_game');
  const st = req.state;
  check(st && st.phase === 'play', 'state.phase must be "play"');
  check(Array.isArray(st.board) && st.board.length === 49, 'board must have 49 tiles');
  check(st.mover === faction && st.human === faction, `mover/human must be the TS side (${faction}); got mover=${st.mover} human=${st.human}`);
  check(st.movesRemaining >= 1 && st.movesRemaining <= 3, 'movesRemaining out of range: ' + st.movesRemaining);
  check(st.turn >= lastTurn, 'turn went backwards'); lastTurn = st.turn;
  check(Array.isArray(st.draw) && st.draw.length === 2, 'draw must be [red, black]');
  check(Array.isArray(st.legal) && st.legal.length > 0, 'legal must be non-empty');
  check(Array.isArray(req.log), 'log must be an array');

  // --- fog of war: the opponent's unrevealed cards must be anonymous -----------------------------------------
  let own = 0, hiddenEnemy = 0;
  st.board.forEach((tile, idx) => tile.forEach((c) => {
    if (c.owner === faction) { own++; check(typeof c.name === 'string' && Number.isInteger(c.rank) && Number.isInteger(c.suit), `own card at tile ${idx} must be identified`); }
    else if (!c.revealed) { hiddenEnemy++; check(c.name === undefined && c.rank === undefined && c.suit === undefined, `LEAK: hidden enemy card at tile ${idx} carries identity ${JSON.stringify(c)}`); }
    else { revealedEnemySeen++; check(typeof c.name === 'string', `revealed enemy card at tile ${idx} should be identified`); }
  }));
  check(own > 0, 'TS side has no cards');

  // --- the public log -----------------------------------------------------------------------------------------
  for (const ev of req.log) {
    if (ev.ev === 'setup_done') {
      check(!setupSeen, 'setup_done sent twice'); setupSeen = true;
      check(Array.isArray(ev.squares) && ev.squares.length === 14, 'setup_done must list the 14 starting cards, got ' + (ev.squares && ev.squares.length));
      check(ev.squares.every((s) => s.name === undefined && s.rank === undefined), 'LEAK: setup_done squares carry identities');
    } else if (ev.ev === 'act') {
      check(setupSeen, 'act event before setup_done');
      actsLogged++;
      check(ev.mover === 0 || ev.mover === 1, 'bad mover in log');
      check(Array.isArray(ev.to) && ev.to.length === 2 && Array.isArray(ev.from), 'bad coordinates in log');
      if (ev.mover === faction) { ownActs++; check(typeof ev.card === 'string' && ev.card.length > 0, 'own act must name its card'); }
      else check(ev.card === '', `LEAK: opponent act event names its card (${ev.card})`);
      check(Array.isArray(ev.combat), 'act.combat must be an array');
      combatsSeen += ev.combat.length; if (ev.spawn) spawnsSeen++;
      for (const c of ev.combat) check(Array.isArray(c.att) && Array.isArray(c.def) && (c.attackerDied === 0 || c.attackerDied === 1) && (c.defenderDied === 0 || c.defenderDied === 1), 'bad combat record ' + JSON.stringify(c));
    } else check(false, 'unknown log event ' + ev.ev);
  }
  check(setupSeen, 'first act request must carry the setup_done event');

  // --- legal list sanity: every action's card exists at `from` with the stated ordinal ---------------------
  for (const a of st.legal) {
    if (a.spawn) { check(a.card === '' && st.movesRemaining === 3, 'spawn only as first action, with empty card'); continue; }
    const tile = st.board[a.from[0] * 7 + a.from[1]];
    check(tile[a.ord] && tile[a.ord].owner === faction && tile[a.ord].name === a.card, `legal action ${JSON.stringify(a)} does not match the board`);
  }

  // Pseudo-random choice, biased toward attacks so combat (and the combat log records) get exercised.
  const attacks = st.legal.map((a, i) => i).filter((i) => { const a = st.legal[i]; return !a.spawn && st.board[a.to[0] * 7 + a.to[1]].some((c) => c.owner !== faction); });
  const idx = badIndex ? 9999 : (attacks.length && rnd(100) < 40 ? attacks[rnd(attacks.length)] : rnd(st.legal.length));
  return { ok: true, actionIndex: idx, score: 0, reason: 'mock', ms: 1 };
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', (line) => {
  let resp;
  try {
    const req = JSON.parse(line);
    switch (req.cmd) {
      case 'hello': resp = { ok: true, protocol: 1, engine: 'mock', node: process.version }; break;
      case 'new_game': faction = req.faction; started = true; lastTurn = 0; setupSeen = false; actsLogged = 0; ownActs = 0; combatsSeen = 0; spawnsSeen = 0; revealedEnemySeen = 0; resp = { ok: true }; break;
      case 'setup': resp = { ok: true, variant: 0, placements: FORMATION(req.faction) }; break;
      case 'act': resp = act(req); break;
      case 'stats': resp = { ok: true, requests, actsLogged, ownActs, combatsSeen, spawnsSeen, revealedEnemySeen }; break;
      case 'quit': resp = { ok: true }; out(resp); process.exit(0); break;
      default: resp = { ok: false, error: 'unknown cmd ' + req.cmd };
    }
  } catch (e) { resp = { ok: false, error: String(e.message || e) }; }
  out(resp);
});
rl.on('close', () => process.exit(0));
out({ ok: true, ready: true, protocol: 1, engine: 'mock' });
