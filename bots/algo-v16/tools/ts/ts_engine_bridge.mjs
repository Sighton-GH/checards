// ts_bridge/src/quiet.ts
import { format } from "node:util";
var toStderr = (...args) => {
  try {
    process.stderr.write(format(...args) + "\n");
  } catch {
  }
};
console.log = toStderr;
console.info = toStderr;
console.debug = toStderr;
console.warn = toStderr;

// ts_bridge/src/bridge.ts
import * as fs from "node:fs";
import * as readline from "node:readline";

// ts_bridge/engine/stockfishEngine.ts
var RANK_MASK = 15;
var OWNER_SHIFT = 4;
var REVEALED_BIT = 32;
var LOCKED_BIT = 64;
var STATIONARY_BIT = 128;
var MOVE_FROM_MASK = 63;
var MOVE_TO_SHIFT = 6;
var MOVE_TO_MASK = 63;
var MOVE_RANK_SHIFT = 12;
var MOVE_RANK_MASK = 15;
var SPAWN_MOVE_BIT = 1 << 16;
var PASS_MOVE_BIT = 1 << 17;
function encodeMicroMove(fromSq, toSq, rank) {
  return fromSq & 63 | (toSq & 63) << 6 | (rank & 15) << 12;
}
function encodeSpawnMove(spawnSq) {
  return SPAWN_MOVE_BIT | (spawnSq & 63) << 6;
}
function rankPointsFast(r) {
  if (r === 0 || r === 1) return 1;
  if (r >= 9 && r <= 13) return r;
  return 11;
}
function cardMaterialValue(r) {
  switch (r) {
    case 1:
      return 95e3;
    case 0:
      return 15500;
    case 13:
      return 2700;
    case 12:
      return 2350;
    case 11:
      return 1980;
    case 10:
      return 1680;
    case 9:
      return 1420;
    default:
      return 2e3;
  }
}
var NEIGHBORS = new Int8Array(49 * 8);
var NEIGHBOR_COUNTS = new Uint8Array(49);
var CHEB_DIST = new Uint8Array(49 * 49);
(function initGeometryTables() {
  for (let sq = 0; sq < 49; sq++) {
    const x = sq / 7 | 0;
    const y = sq % 7;
    let cnt = 0;
    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        if (dx === 0 && dy === 0) continue;
        const nx = x + dx;
        const ny = y + dy;
        if (nx >= 0 && nx < 7 && ny >= 0 && ny < 7) {
          NEIGHBORS[sq * 8 + cnt++] = nx * 7 + ny;
        }
      }
    }
    NEIGHBOR_COUNTS[sq] = cnt;
    for (let sq2 = 0; sq2 < 49; sq2++) {
      const x2 = sq2 / 7 | 0;
      const y2 = sq2 % 7;
      const d = Math.max(Math.abs(x - x2), Math.abs(y - y2));
      CHEB_DIST[sq * 49 + sq2] = d;
    }
  }
})();
var ZOBRIST_SQ_CARD_LO = new Uint32Array(49 * 256 * 4);
var ZOBRIST_SQ_CARD_HI = new Uint32Array(49 * 256 * 4);
var ZOBRIST_MOVER_LO = new Uint32Array(2);
var ZOBRIST_MOVER_HI = new Uint32Array(2);
var ZOBRIST_MOVES_REM_LO = new Uint32Array(4);
var ZOBRIST_MOVES_REM_HI = new Uint32Array(4);
var ZOBRIST_DRAW_LO = new Uint32Array(2 * 8);
var ZOBRIST_DRAW_HI = new Uint32Array(2 * 8);
(function initZobristTables() {
  let s0 = 2654435769 >>> 0;
  let s1 = 608135816 >>> 0;
  const nextRand32 = () => {
    let x = s0;
    const y = s1;
    s0 = y;
    x ^= x << 23 >>> 0;
    x ^= x >>> 17;
    x ^= y ^ y >>> 26;
    s1 = x >>> 0;
    return s0 + s1 >>> 0;
  };
  for (let i = 0; i < ZOBRIST_SQ_CARD_LO.length; i++) {
    ZOBRIST_SQ_CARD_LO[i] = nextRand32();
    ZOBRIST_SQ_CARD_HI[i] = nextRand32();
  }
  for (let i = 0; i < 2; i++) {
    ZOBRIST_MOVER_LO[i] = nextRand32();
    ZOBRIST_MOVER_HI[i] = nextRand32();
  }
  for (let i = 0; i < 4; i++) {
    ZOBRIST_MOVES_REM_LO[i] = nextRand32();
    ZOBRIST_MOVES_REM_HI[i] = nextRand32();
  }
  for (let i = 0; i < 16; i++) {
    ZOBRIST_DRAW_LO[i] = nextRand32();
    ZOBRIST_DRAW_HI[i] = nextRand32();
  }
})();
var TT_BITS = 18;
var TT_SIZE = 1 << TT_BITS;
var TT_MASK = TT_SIZE - 1;
var TT_FLAG_NONE = 0;
var TT_FLAG_EXACT = 1;
var TT_FLAG_LOWER = 2;
var TT_FLAG_UPPER = 3;
var ttHashLo = new Uint32Array(TT_SIZE);
var ttHashHi = new Uint32Array(TT_SIZE);
var ttScore = new Int32Array(TT_SIZE);
var ttDepth = new Int8Array(TT_SIZE);
var ttFlag = new Uint8Array(TT_SIZE);
var ttBestMove = new Uint32Array(TT_SIZE);
var ttGeneration = new Uint8Array(TT_SIZE);
var currentSearchGen = 1;
function clearTranspositionTable() {
  ttFlag.fill(TT_FLAG_NONE);
  killerMoves.fill(0);
  historyTable.fill(0);
  counterMoves.fill(0);
}
var MAX_PLY = 48;
var FlatBoard = class {
  constructor() {
    // Up to 8 cards per square (4 Red + 4 Black)
    this.cells = new Uint8Array(49 * 8);
    this.counts = new Uint8Array(49);
    this.factionCounts = new Uint8Array(49 * 2);
    // [sq * 2 + faction]
    this.aceCounts = new Uint8Array(2);
    // total surviving Aces on board for [Red, Black]
    this.drawCount = new Uint8Array(2);
    this.drawPile = new Uint8Array(2 * 8);
    // [faction * 8 + drawIdx] -> cardByte
    this.acePrior = new Uint8Array(49);
    // 0..100 Bayesian Ace probability prior
    this.jokerPrior = new Uint8Array(49);
    // 0..100 Bayesian Joker probability prior
    this.camouflagedHomeAce = new Uint8Array(49);
    // 1 if unrevealed 1-card home-row Ace has no enemy within d<=2
    this.mover = 0;
    this.movesRemaining = 3;
    this.turnNumber = 1;
    this.hashLo = 0;
    this.hashHi = 0;
    // Pre-allocated Undo Stack for MAX_PLY plies
    this.undoMover = new Uint8Array(MAX_PLY);
    this.undoMovesRem = new Uint8Array(MAX_PLY);
    this.undoTurnNumber = new Uint16Array(MAX_PLY);
    this.undoHashLo = new Uint32Array(MAX_PLY);
    this.undoHashHi = new Uint32Array(MAX_PLY);
    this.undoAce0 = new Uint8Array(MAX_PLY);
    this.undoAce1 = new Uint8Array(MAX_PLY);
    this.undoDraw0 = new Uint8Array(MAX_PLY);
    this.undoDraw1 = new Uint8Array(MAX_PLY);
    // Per-ply modified square snapshots (handles both normal micro-moves and turn-ending combat/unlocks)
    this.undoModSqCount = new Uint8Array(MAX_PLY);
    this.undoModSqIdx = new Uint8Array(MAX_PLY * 16);
    this.undoModSqLen = new Uint8Array(MAX_PLY * 16);
    this.undoModSqF0 = new Uint8Array(MAX_PLY * 16);
    this.undoModSqF1 = new Uint8Array(MAX_PLY * 16);
    this.undoModSqCards = new Uint8Array(MAX_PLY * 16 * 8);
  }
  reset() {
    this.counts.fill(0);
    this.factionCounts.fill(0);
    this.aceCounts[0] = 0;
    this.aceCounts[1] = 0;
    this.drawCount[0] = 0;
    this.drawCount[1] = 0;
    this.acePrior.fill(0);
    this.jokerPrior.fill(0);
    this.camouflagedHomeAce.fill(0);
    this.hashLo = 0;
    this.hashHi = 0;
  }
  xorCardOnSquare(sq, cardByte) {
    const canonicalByte = cardByte & 127;
    const base = sq << 3;
    const len = this.counts[sq];
    let occ = 0;
    for (let i = 0; i < len; i++) {
      if ((this.cells[base + i] & 127) === canonicalByte) {
        occ++;
      }
    }
    const zIdx = (sq << 8 | canonicalByte) * 4 + (occ & 3);
    this.hashLo = (this.hashLo ^ ZOBRIST_SQ_CARD_LO[zIdx]) >>> 0;
    this.hashHi = (this.hashHi ^ ZOBRIST_SQ_CARD_HI[zIdx]) >>> 0;
  }
  addCardToSquare(sq, cardByte) {
    this.xorCardOnSquare(sq, cardByte);
    const base = sq << 3;
    const len = this.counts[sq];
    this.cells[base + len] = cardByte;
    this.counts[sq] = len + 1;
    const owner = cardByte >> OWNER_SHIFT & 1;
    this.factionCounts[(sq << 1) + owner]++;
    if ((cardByte & RANK_MASK) === 1) {
      this.aceCounts[owner]++;
    }
  }
  removeCardSlotFromSquare(sq, slot) {
    const base = sq << 3;
    const len = this.counts[sq];
    const cardByte = this.cells[base + slot];
    for (let i = slot; i < len - 1; i++) {
      this.cells[base + i] = this.cells[base + i + 1];
    }
    this.counts[sq] = len - 1;
    const owner = cardByte >> OWNER_SHIFT & 1;
    this.factionCounts[(sq << 1) + owner]--;
    if ((cardByte & RANK_MASK) === 1) {
      this.aceCounts[owner]--;
    }
    this.xorCardOnSquare(sq, cardByte);
    return cardByte;
  }
  recomputeFullHash() {
    let lo = ZOBRIST_MOVER_LO[this.mover] ^ ZOBRIST_MOVES_REM_LO[this.movesRemaining & 3];
    let hi = ZOBRIST_MOVER_HI[this.mover] ^ ZOBRIST_MOVES_REM_HI[this.movesRemaining & 3];
    lo ^= ZOBRIST_DRAW_LO[this.drawCount[0] & 7] ^ ZOBRIST_DRAW_LO[8 + (this.drawCount[1] & 7)];
    hi ^= ZOBRIST_DRAW_HI[this.drawCount[0] & 7] ^ ZOBRIST_DRAW_HI[8 + (this.drawCount[1] & 7)];
    for (let sq = 0; sq < 49; sq++) {
      const len = this.counts[sq];
      if (len === 0) continue;
      const base = sq << 3;
      for (let i = 0; i < len; i++) {
        const c = this.cells[base + i] & 127;
        let occ = 0;
        for (let j = 0; j < i; j++) {
          if ((this.cells[base + j] & 127) === c) occ++;
        }
        const zIdx = (sq << 8 | c) * 4 + (occ & 3);
        lo ^= ZOBRIST_SQ_CARD_LO[zIdx];
        hi ^= ZOBRIST_SQ_CARD_HI[zIdx];
      }
    }
    this.hashLo = lo >>> 0;
    this.hashHi = hi >>> 0;
  }
  saveSquareForUndo(ply, sq) {
    const count = this.undoModSqCount[ply];
    const plyBase = ply * 16;
    for (let i = 0; i < count; i++) {
      if (this.undoModSqIdx[plyBase + i] === sq) return;
    }
    const idx = plyBase + count;
    this.undoModSqIdx[idx] = sq;
    const len = this.counts[sq];
    this.undoModSqLen[idx] = len;
    this.undoModSqF0[idx] = this.factionCounts[sq << 1];
    this.undoModSqF1[idx] = this.factionCounts[(sq << 1) + 1];
    const srcBase = sq << 3;
    const dstBase = idx << 3;
    for (let k = 0; k < len; k++) {
      this.undoModSqCards[dstBase + k] = this.cells[srcBase + k];
    }
    this.undoModSqCount[ply] = count + 1;
  }
  // Execute a micro-move or spawn; if this ends the turn, automatically resolve
  // end-of-turn combats, unlock surviving cards, and advance to opponent's turn!
  makeStep(mv, ply) {
    this.undoMover[ply] = this.mover;
    this.undoMovesRem[ply] = this.movesRemaining;
    this.undoTurnNumber[ply] = this.turnNumber;
    this.undoHashLo[ply] = this.hashLo;
    this.undoHashHi[ply] = this.hashHi;
    this.undoAce0[ply] = this.aceCounts[0];
    this.undoAce1[ply] = this.aceCounts[1];
    this.undoDraw0[ply] = this.drawCount[0];
    this.undoDraw1[ply] = this.drawCount[1];
    this.undoModSqCount[ply] = 0;
    const myFaction = this.mover;
    const opFaction = 1 - myFaction;
    if ((mv & PASS_MOVE_BIT) !== 0) {
      this.finishTurnAndResolveCombats(ply);
      return;
    }
    if ((mv & SPAWN_MOVE_BIT) !== 0) {
      const spawnSq = mv >> MOVE_TO_SHIFT & MOVE_TO_MASK;
      this.saveSquareForUndo(ply, spawnSq);
      const dLeft = this.drawCount[myFaction];
      let spawnedCard = (9 | myFaction << OWNER_SHIFT) >>> 0;
      if (dLeft > 0) {
        const drawIdx = Math.max(0, 6 - dLeft);
        spawnedCard = this.drawPile[(myFaction << 3) + drawIdx];
        this.hashLo = (this.hashLo ^ ZOBRIST_DRAW_LO[(myFaction << 3) + (dLeft & 7)] ^ ZOBRIST_DRAW_LO[(myFaction << 3) + (dLeft - 1 & 7)]) >>> 0;
        this.hashHi = (this.hashHi ^ ZOBRIST_DRAW_HI[(myFaction << 3) + (dLeft & 7)] ^ ZOBRIST_DRAW_HI[(myFaction << 3) + (dLeft - 1 & 7)]) >>> 0;
        this.drawCount[myFaction] = dLeft - 1;
      }
      const hasEnemy = this.factionCounts[(spawnSq << 1) + opFaction] > 0;
      if (hasEnemy) spawnedCard |= LOCKED_BIT;
      this.addCardToSquare(spawnSq, spawnedCard);
      this.finishTurnAndResolveCombats(ply);
      return;
    }
    const fromSq = mv & MOVE_FROM_MASK;
    const toSq = mv >> MOVE_TO_SHIFT & MOVE_TO_MASK;
    const targetRank = mv >> MOVE_RANK_SHIFT & MOVE_RANK_MASK;
    this.saveSquareForUndo(ply, fromSq);
    this.saveSquareForUndo(ply, toSq);
    const fromBase = fromSq << 3;
    const fromLen = this.counts[fromSq];
    let slotToMove = -1;
    for (let i = 0; i < fromLen; i++) {
      const c = this.cells[fromBase + i];
      if ((c >> OWNER_SHIFT & 1) !== myFaction) continue;
      if ((c & LOCKED_BIT) !== 0) continue;
      if ((c & RANK_MASK) === targetRank) {
        slotToMove = i;
        break;
      }
      if (slotToMove === -1) slotToMove = i;
    }
    if (slotToMove !== -1) {
      let movedCard = this.removeCardSlotFromSquare(fromSq, slotToMove);
      movedCard &= ~STATIONARY_BIT;
      if (this.factionCounts[(toSq << 1) + opFaction] > 0) {
        movedCard |= LOCKED_BIT;
      }
      this.addCardToSquare(toSq, movedCard);
    }
    if (this.movesRemaining > 1) {
      const oldRem = this.movesRemaining;
      const newRem = oldRem - 1;
      this.movesRemaining = newRem;
      this.hashLo = (this.hashLo ^ ZOBRIST_MOVES_REM_LO[oldRem] ^ ZOBRIST_MOVES_REM_LO[newRem]) >>> 0;
      this.hashHi = (this.hashHi ^ ZOBRIST_MOVES_REM_HI[oldRem] ^ ZOBRIST_MOVES_REM_HI[newRem]) >>> 0;
    } else {
      this.finishTurnAndResolveCombats(ply);
    }
  }
  finishTurnAndResolveCombats(ply) {
    const attFaction = this.mover;
    const defFaction = 1 - attFaction;
    for (let sq = 0; sq < 49; sq++) {
      const len = this.counts[sq];
      if (len === 0) continue;
      const f0 = this.factionCounts[sq << 1];
      const f1 = this.factionCounts[(sq << 1) + 1];
      if (f0 > 0 && f1 > 0) {
        this.saveSquareForUndo(ply, sq);
        this.resolveSquareCombatExact(sq, attFaction, defFaction);
      } else {
        const base = sq << 3;
        let hasLocked = false;
        for (let i = 0; i < len; i++) {
          if ((this.cells[base + i] & LOCKED_BIT) !== 0) {
            hasLocked = true;
            break;
          }
        }
        if (hasLocked) {
          this.saveSquareForUndo(ply, sq);
          for (let i = 0; i < len; i++) {
            const c = this.cells[base + i];
            if ((c & LOCKED_BIT) !== 0) {
              this.xorCardOnSquare(sq, c);
              this.cells[base + i] = c & ~LOCKED_BIT;
              this.xorCardOnSquare(sq, c & ~LOCKED_BIT);
            }
          }
        }
      }
    }
    const nextMover = 1 - attFaction;
    this.mover = nextMover;
    this.movesRemaining = 3;
    this.turnNumber++;
    this.recomputeFullHash();
  }
  resolveSquareCombatExact(sq, attFaction, defFaction) {
    const base = sq << 3;
    const len = this.counts[sq];
    let attAces = 0;
    let attTotal = 0;
    let defAces = 0;
    let defJokers = 0;
    let defTotal = 0;
    for (let i = 0; i < len; i++) {
      const c = this.cells[base + i];
      const owner = c >> OWNER_SHIFT & 1;
      const r = c & RANK_MASK;
      const pts = rankPointsFast(r);
      if (owner === attFaction) {
        if (r === 1) attAces++;
        attTotal += pts;
      } else {
        if (r === 1) defAces++;
        else if (r === 0) defJokers++;
        defTotal += pts;
      }
    }
    let attDies = false;
    let defDies = false;
    if (attAces >= 2 && defJokers >= 1) {
      defDies = true;
    } else if (attAces === 1 && defJokers >= 1) {
      attDies = true;
      defDies = true;
    } else if (attAces >= 1 && defJokers === 0) {
      defDies = true;
    } else if (attAces === 0 && defJokers >= 1) {
      attDies = true;
    } else if (attTotal > defTotal) {
      defDies = true;
    } else if (defTotal > attTotal) {
      attDies = true;
    } else {
      attDies = true;
      defDies = true;
    }
    this.aceCounts[attFaction] -= attAces;
    this.aceCounts[defFaction] -= defAces;
    if (attDies && defDies) {
      this.counts[sq] = 0;
      this.factionCounts[sq << 1] = 0;
      this.factionCounts[(sq << 1) + 1] = 0;
    } else if (defDies) {
      let newLen = 0;
      for (let i = 0; i < len; i++) {
        const c = this.cells[base + i];
        if ((c >> OWNER_SHIFT & 1) === attFaction) {
          const r = c & RANK_MASK;
          const surv = (c | REVEALED_BIT) & ~LOCKED_BIT;
          this.cells[base + newLen++] = surv;
          if (r === 1) this.aceCounts[attFaction]++;
        }
      }
      this.counts[sq] = newLen;
      this.factionCounts[(sq << 1) + attFaction] = newLen;
      this.factionCounts[(sq << 1) + defFaction] = 0;
    } else {
      let newLen = 0;
      for (let i = 0; i < len; i++) {
        const c = this.cells[base + i];
        if ((c >> OWNER_SHIFT & 1) === defFaction) {
          const r = c & RANK_MASK;
          const surv = (c | REVEALED_BIT) & ~LOCKED_BIT;
          this.cells[base + newLen++] = surv;
          if (r === 1) this.aceCounts[defFaction]++;
        }
      }
      this.counts[sq] = newLen;
      this.factionCounts[(sq << 1) + defFaction] = newLen;
      this.factionCounts[(sq << 1) + attFaction] = 0;
    }
  }
  unmakeStep(ply) {
    this.mover = this.undoMover[ply];
    this.movesRemaining = this.undoMovesRem[ply];
    this.turnNumber = this.undoTurnNumber[ply];
    this.hashLo = this.undoHashLo[ply];
    this.hashHi = this.undoHashHi[ply];
    this.aceCounts[0] = this.undoAce0[ply];
    this.aceCounts[1] = this.undoAce1[ply];
    this.drawCount[0] = this.undoDraw0[ply];
    this.drawCount[1] = this.undoDraw1[ply];
    const modCount = this.undoModSqCount[ply];
    const plyBase = ply * 16;
    for (let i = modCount - 1; i >= 0; i--) {
      const idx = plyBase + i;
      const sq = this.undoModSqIdx[idx];
      const len = this.undoModSqLen[idx];
      this.counts[sq] = len;
      this.factionCounts[sq << 1] = this.undoModSqF0[idx];
      this.factionCounts[(sq << 1) + 1] = this.undoModSqF1[idx];
      const dstBase = sq << 3;
      const srcBase = idx << 3;
      for (let k = 0; k < len; k++) {
        this.cells[dstBase + k] = this.undoModSqCards[srcBase + k];
      }
    }
  }
};
var plyMoveList = new Uint32Array(MAX_PLY * 128);
var plyMoveScores = new Int32Array(MAX_PLY * 128);
var plyMoveCount = new Uint8Array(MAX_PLY);
var killerMoves = new Uint32Array(MAX_PLY * 2);
var historyTable = new Int32Array(2 * 49 * 49);
var counterMoves = new Uint32Array(2 * 4096);
function resetSearchHeuristics() {
  killerMoves.fill(0);
  for (let i = 0; i < historyTable.length; i++) {
    historyTable[i] = historyTable[i] * 3 >> 2;
  }
}
function generateFlatMoves(board, ply, ttMove, prevMove) {
  const myFaction = board.mover;
  const opFaction = 1 - myFaction;
  const listBase = ply * 128;
  let count = 0;
  const prevFrom = prevMove > 0 && (prevMove & SPAWN_MOVE_BIT) === 0 ? prevMove & MOVE_FROM_MASK : -1;
  const prevTo = prevMove > 0 && (prevMove & SPAWN_MOVE_BIT) === 0 ? prevMove >> MOVE_TO_SHIFT & MOVE_TO_MASK : -1;
  const killer0 = killerMoves[ply * 2];
  const killer1 = killerMoves[ply * 2 + 1];
  const counterMv = prevMove > 0 ? counterMoves[myFaction << 12 | prevMove & 4095] : 0;
  let opAceSq0 = -1;
  let opAceSq1 = -1;
  let myAceSq0 = -1;
  let myAceSq1 = -1;
  for (let sq = 0; sq < 49; sq++) {
    const len = board.counts[sq];
    if (len === 0) continue;
    const base = sq << 3;
    const y = sq % 7;
    const opDepth = opFaction === 0 ? y : 6 - y;
    for (let i = 0; i < len; i++) {
      const c = board.cells[base + i];
      if ((c & RANK_MASK) === 1) {
        if ((c >> OWNER_SHIFT & 1) === opFaction) {
          if ((c & REVEALED_BIT) !== 0 || opDepth <= 1 || len >= 2) {
            if (opAceSq0 === -1) opAceSq0 = sq;
            else opAceSq1 = sq;
          }
        } else {
          if (myAceSq0 === -1) myAceSq0 = sq;
          else myAceSq1 = sq;
        }
      }
    }
  }
  if (board.movesRemaining === 3 && board.drawCount[myFaction] > 0) {
    const homeY = myFaction === 0 ? 0 : 6;
    for (let x = 0; x < 7; x++) {
      const spawnSq = x * 7 + homeY;
      if (board.counts[spawnSq] === 0) {
        const mv = encodeSpawnMove(spawnSq);
        plyMoveList[listBase + count] = mv;
        let sc = board.turnNumber <= 2 ? 45e3 : 165e3 + (3 - Math.abs(x - 3)) * 9e3;
        if (mv === ttMove) {
          sc = 1e7;
        } else {
          if (myAceSq0 !== -1 && CHEB_DIST[spawnSq * 49 + myAceSq0] === 1 || myAceSq1 !== -1 && CHEB_DIST[spawnSq * 49 + myAceSq1] === 1) {
            sc += 135e3;
          }
        }
        plyMoveScores[listBase + count] = sc;
        count++;
      }
    }
  }
  const histBase = myFaction * 2401;
  for (let sq = 0; sq < 49; sq++) {
    if (board.factionCounts[(sq << 1) + myFaction] === 0) continue;
    const base = sq << 3;
    const len = board.counts[sq];
    let seenRanksMask = 0;
    for (let slot = 0; slot < len; slot++) {
      const c = board.cells[base + slot];
      if ((c >> OWNER_SHIFT & 1) !== myFaction) continue;
      if ((c & LOCKED_BIT) !== 0) continue;
      const r = c & RANK_MASK;
      const rBit = 1 << r;
      if ((seenRanksMask & rBit) !== 0) continue;
      seenRanksMask |= rBit;
      const nCnt = NEIGHBOR_COUNTS[sq];
      const nBase = sq * 8;
      for (let n = 0; n < nCnt; n++) {
        const toSq = NEIGHBORS[nBase + n];
        const myDestCnt = board.factionCounts[(toSq << 1) + myFaction];
        if (myDestCnt >= 4) continue;
        const opDestCnt = board.factionCounts[(toSq << 1) + opFaction];
        if (r === 1 && opDestCnt === 0 && (toSq === myAceSq0 || toSq === myAceSq1)) {
          continue;
        }
        if (ply <= 2 && board.camouflagedHomeAce[toSq] === 1) {
          continue;
        }
        if (board.movesRemaining < 3 && sq === prevTo && prevFrom >= 0) {
          if (toSq === prevFrom) continue;
          if (opDestCnt === 0 && myDestCnt === 0 && board.factionCounts[(prevTo << 1) + opFaction] === 0 && CHEB_DIST[prevFrom * 49 + toSq] <= 1) {
            continue;
          }
        }
        const mv = encodeMicroMove(sq, toSq, r);
        let sc = 0;
        if (mv === ttMove) {
          sc = 1e7;
        } else {
          if (opDestCnt > 0) {
            let opVal = 0;
            let opSum = 0;
            let opHasAce = false;
            let opHasJoker = false;
            let myExistingAces = r === 1 ? 1 : 0;
            let myExistingSum = rankPointsFast(r);
            const dstBase = toSq << 3;
            const dstLen = board.counts[toSq];
            for (let k = 0; k < dstLen; k++) {
              const dc = board.cells[dstBase + k];
              const dr = dc & RANK_MASK;
              if ((dc >> OWNER_SHIFT & 1) === opFaction) {
                if (dr === 1) opHasAce = true;
                if (dr === 0) opHasJoker = true;
                opVal += cardMaterialValue(dr);
                opSum += rankPointsFast(dr);
              } else {
                if (dr === 1) myExistingAces++;
                myExistingSum += rankPointsFast(dr);
              }
            }
            if (opHasAce) {
              if (!opHasJoker && (myExistingAces >= 1 || myExistingSum >= opSum)) {
                sc = 65e5 + opVal - (r === 1 ? 5e3 : r * 100);
              } else if (opHasJoker && myExistingAces >= 1) {
                sc = 58e5 + opVal;
              } else {
                sc = 28e5 + opVal;
              }
            } else if (r === 0) {
              if (!opHasJoker && myExistingAces === 0 && myDestCnt >= 1 && myExistingSum > opSum || opHasJoker && myExistingAces >= 2) {
                sc = 46e5 + opVal * 12;
              } else {
                sc = -85e4;
              }
            } else if (opHasJoker && myExistingAces === 0) {
              sc = -65e4;
            } else if (r === 1 && opHasJoker && board.aceCounts[myFaction] <= 1 && !opHasAce) {
              sc = -9e5;
            } else if (r === 1 && !opHasJoker && !opHasAce && myDestCnt >= 1 && myExistingSum - 1 > opSum) {
              sc = -55e4;
            } else if (opHasJoker && myExistingAces >= 2) {
              sc = 54e5 + opVal * 14;
            } else if (opHasJoker && myExistingAces === 1 && !opHasAce) {
              const otherAceSq = sq === myAceSq0 ? myAceSq1 : myAceSq0;
              const otherAceDist = otherAceSq !== -1 ? CHEB_DIST[otherAceSq * 49 + toSq] : 99;
              if (board.movesRemaining > 1 && otherAceDist <= board.movesRemaining - 1) {
                sc = 48e5 + opVal * 12;
              } else {
                sc = -65e4;
              }
            } else if (!opHasJoker && (myExistingAces >= 1 || myExistingSum > opSum)) {
              sc = 26e5 + opVal * 12 - (r === 1 ? opDestCnt >= 2 ? 2e3 : 35e3 : r * 80);
            } else if (!opHasJoker && board.movesRemaining > 1) {
              sc = 115e4 + opVal * 6;
            } else {
              sc = -45e4;
            }
          } else {
            if (sq === prevFrom && toSq === prevTo) {
              sc += 11e5;
            }
            if (board.movesRemaining === 2 && prevTo >= 0 && board.factionCounts[(prevTo << 1) + opFaction] > 0 && board.factionCounts[(prevTo << 1) + myFaction] > 0 && CHEB_DIST[toSq * 49 + prevTo] === 1 && CHEB_DIST[sq * 49 + prevTo] === 2) {
              sc += r === 1 ? 195e4 : 165e4;
            }
            if (sq === prevTo && toSq !== prevFrom) {
              sc += 52e4;
            }
            if (sq === prevTo && toSq === prevFrom) {
              sc -= 75e4;
            }
            if (myDestCnt > 0 && r !== 1) {
              if (r === 0 && board.aceCounts[opFaction] >= 1 && (toSq === myAceSq0 || toSq === myAceSq1)) {
                sc -= 45e4;
              } else {
                sc += 31e4 + myDestCnt * 65e3;
              }
            }
            const dBefore0 = opAceSq0 !== -1 ? CHEB_DIST[sq * 49 + opAceSq0] : 99;
            const dAfter0 = opAceSq0 !== -1 ? CHEB_DIST[toSq * 49 + opAceSq0] : 99;
            const dBefore1 = opAceSq1 !== -1 ? CHEB_DIST[sq * 49 + opAceSq1] : 99;
            const dAfter1 = opAceSq1 !== -1 ? CHEB_DIST[toSq * 49 + opAceSq1] : 99;
            if (dAfter0 < dBefore0 && dAfter0 <= board.movesRemaining - 1 || dAfter1 < dBefore1 && dAfter1 <= board.movesRemaining - 1) {
              const minD = dAfter0 < dAfter1 ? dAfter0 : dAfter1;
              sc += 155e4 + (3 - minD) * 25e4;
            } else if (dAfter0 === 1 || dAfter1 === 1) {
              sc += r === 0 ? 92e4 : r !== 1 ? 85e4 : 38e4;
            } else if (dAfter0 === 2 && dBefore0 === 3 || dAfter1 === 2 && dBefore1 === 3) {
              sc += 44e4;
            }
            if (r === 1) {
              let minEnemyBefore = 99;
              let minEnemyAfter = 99;
              let canAssassinateStackThisTurn = false;
              for (let eSq = 0; eSq < 49; eSq++) {
                const opCntOnE = board.factionCounts[(eSq << 1) + opFaction];
                if (opCntOnE > 0) {
                  const db = CHEB_DIST[sq * 49 + eSq];
                  const da = CHEB_DIST[toSq * 49 + eSq];
                  if (db < minEnemyBefore) minEnemyBefore = db;
                  if (da < minEnemyAfter) minEnemyAfter = da;
                  if (da < db && da <= board.movesRemaining - 1 && board.aceCounts[myFaction] >= 2) {
                    const eBase = eSq << 3;
                    const eLen = board.counts[eSq];
                    let eHasJoker = false;
                    for (let k = 0; k < eLen; k++) {
                      const ec = board.cells[eBase + k];
                      if ((ec >> OWNER_SHIFT & 1) === opFaction && (ec & RANK_MASK) === 0) {
                        eHasJoker = true;
                        break;
                      }
                    }
                    if (!eHasJoker && opCntOnE >= 2 || eHasJoker && opCntOnE === 1) {
                      canAssassinateStackThisTurn = true;
                    }
                  }
                }
              }
              if (canAssassinateStackThisTurn) {
                sc += 145e4;
              } else if (minEnemyBefore <= 3 && (minEnemyAfter > minEnemyBefore || myDestCnt > 0)) {
                sc += 135e4 + (minEnemyAfter - minEnemyBefore) * 2e5;
              } else if (minEnemyBefore > 3 && myDestCnt === 0 && !(board.aceCounts[myFaction] === 2 && board.aceCounts[opFaction] === 1)) {
                sc -= 65e4;
              }
            } else if (myAceSq0 !== -1 && CHEB_DIST[toSq * 49 + myAceSq0] === 1 || myAceSq1 !== -1 && CHEB_DIST[toSq * 49 + myAceSq1] === 1) {
              sc += 24e4;
            }
            if (mv === killer0) sc += 65e4;
            else if (mv === killer1) sc += 58e4;
            else if (mv === counterMv) sc += 51e4;
            sc += Math.min(35e4, historyTable[histBase + sq * 49 + toSq]);
            const fromY = sq % 7;
            const toY = toSq % 7;
            const dy = myFaction === 0 ? toY - fromY : fromY - toY;
            if (r !== 1) {
              sc += dy * 18e3;
            } else {
              sc -= dy * 25e3;
            }
          }
        }
        plyMoveList[listBase + count] = mv;
        plyMoveScores[listBase + count] = sc;
        count++;
      }
    }
  }
  plyMoveCount[ply] = count;
  return count;
}
function pickNextBestMove(ply, idx, total) {
  const base = ply * 128;
  let bestIdx = idx;
  let bestScore = plyMoveScores[base + idx];
  for (let i = idx + 1; i < total; i++) {
    const sc = plyMoveScores[base + i];
    if (sc > bestScore) {
      bestScore = sc;
      bestIdx = i;
    }
  }
  if (bestIdx !== idx) {
    const tmpMv = plyMoveList[base + idx];
    plyMoveList[base + idx] = plyMoveList[base + bestIdx];
    plyMoveList[base + bestIdx] = tmpMv;
    const tmpSc = plyMoveScores[base + idx];
    plyMoveScores[base + idx] = plyMoveScores[base + bestIdx];
    plyMoveScores[base + bestIdx] = tmpSc;
  }
  return plyMoveList[base + idx];
}
var evalMySq = new Uint8Array(24);
var evalMyCnt = new Uint8Array(24);
var evalMyAces = new Uint8Array(24);
var evalMyJokers = new Uint8Array(24);
var evalMySum = new Uint16Array(24);
var evalMyMax1 = new Uint8Array(24);
var evalMyMax2 = new Uint8Array(24);
var evalMyVal = new Int32Array(24);
var evalMyCondemned = new Uint8Array(24);
var evalMyAceExposed = new Uint8Array(24);
var evalOpSq = new Uint8Array(24);
var evalOpCnt = new Uint8Array(24);
var evalOpAces = new Uint8Array(24);
var evalOpJokers = new Uint8Array(24);
var evalOpSum = new Uint16Array(24);
var evalOpMax1 = new Uint8Array(24);
var evalOpMax2 = new Uint8Array(24);
var evalOpVal = new Int32Array(24);
var evalOpCondemned = new Uint8Array(24);
var evalOpAceExposed = new Uint8Array(24);
function minStepsObstacleAware(board, attackerFaction, fromSq, toSq) {
  const cheb = CHEB_DIST[fromSq * 49 + toSq];
  if (cheb === 0 || cheb > 3) return 99;
  if (board.factionCounts[(toSq << 1) + attackerFaction] >= 4) return 99;
  if (cheb === 1) return 1;
  const defFaction = 1 - attackerFaction;
  const n1Cnt = NEIGHBOR_COUNTS[fromSq];
  const n1Base = fromSq * 8;
  if (cheb === 2) {
    for (let i = 0; i < n1Cnt; i++) {
      const midSq = NEIGHBORS[n1Base + i];
      if (CHEB_DIST[midSq * 49 + toSq] !== 1) continue;
      if (board.factionCounts[(midSq << 1) + defFaction] > 0) continue;
      if (board.factionCounts[(midSq << 1) + attackerFaction] >= 4) continue;
      return 2;
    }
    return 99;
  }
  for (let i = 0; i < n1Cnt; i++) {
    const mid1 = NEIGHBORS[n1Base + i];
    if (CHEB_DIST[mid1 * 49 + toSq] > 2) continue;
    if (board.factionCounts[(mid1 << 1) + defFaction] > 0) continue;
    if (board.factionCounts[(mid1 << 1) + attackerFaction] >= 4) continue;
    const n2Cnt = NEIGHBOR_COUNTS[mid1];
    const n2Base = mid1 * 8;
    for (let j = 0; j < n2Cnt; j++) {
      const mid2 = NEIGHBORS[n2Base + j];
      if (CHEB_DIST[mid2 * 49 + toSq] !== 1) continue;
      if (board.factionCounts[(mid2 << 1) + defFaction] > 0) continue;
      if (board.factionCounts[(mid2 << 1) + attackerFaction] >= 4) continue;
      return 3;
    }
  }
  return 99;
}
var PST_MG = new Int16Array(4 * 49);
var PST_EG = new Int16Array(4 * 49);
(function initTaperedPST() {
  for (let x = 0; x < 7; x++) {
    const centerDist = Math.abs(x - 3);
    for (let fd = 0; fd < 7; fd++) {
      const idx = x * 7 + fd;
      PST_MG[0 * 49 + idx] = (fd >= 1 && fd <= 3 ? 650 : fd === 0 ? 150 : 420) + (3 - centerDist) * 180;
      PST_EG[0 * 49 + idx] = fd * 290 + (3 - centerDist) * 210;
      if (fd === 0) {
        PST_MG[1 * 49 + idx] = x === 1 || x === 5 ? 3800 : x === 2 || x === 4 ? 3100 : x === 3 ? -1600 : 2100;
        PST_EG[1 * 49 + idx] = x === 0 || x === 6 ? 1200 : x !== 3 ? 2600 : 400;
      } else if (fd === 1) {
        PST_MG[1 * 49 + idx] = -1800;
        PST_EG[1 * 49 + idx] = 600 + (3 - centerDist) * 150;
      } else {
        PST_MG[1 * 49 + idx] = -fd * 4200;
        PST_EG[1 * 49 + idx] = -fd * 1100 + (3 - centerDist) * 180;
      }
      PST_MG[2 * 49 + idx] = fd * 360 + (3 - centerDist) * 210 + (fd >= 1 && fd <= 3 ? 350 : 0);
      PST_EG[2 * 49 + idx] = fd * 620 + (3 - centerDist) * 160 + (fd >= 4 ? 750 : 0);
      PST_MG[3 * 49 + idx] = fd * 290 + (3 - centerDist) * 160 + (fd >= 1 && fd <= 2 ? 280 : 0);
      PST_EG[3 * 49 + idx] = fd * 510 + (3 - centerDist) * 140 + (fd >= 4 ? 550 : 0);
    }
  }
})();
function evaluateFlatBoard(board, perspectiveFaction) {
  const opFaction = 1 - perspectiveFaction;
  const myAcesTotal = board.aceCounts[perspectiveFaction];
  const opAcesTotal = board.aceCounts[opFaction];
  if (opAcesTotal === 0 && myAcesTotal > 0) return 9e5;
  if (myAcesTotal === 0 && opAcesTotal > 0) return -9e5;
  if (myAcesTotal === 0 && opAcesTotal === 0) return 0;
  let score = (myAcesTotal - opAcesTotal) * 165e3;
  score += (board.drawCount[perspectiveFaction] - board.drawCount[opFaction]) * 3100;
  let myStackCount = 0;
  let opStackCount = 0;
  let myAceSq0 = -1;
  let myAceSq1 = -1;
  let opAceSq0 = -1;
  let opAceSq1 = -1;
  for (let sq = 0; sq < 49; sq++) {
    const len = board.counts[sq];
    if (len === 0) continue;
    const base = sq << 3;
    const owner = board.cells[base] >> OWNER_SHIFT & 1;
    let aces = 0;
    let jokers = 0;
    let sum = 0;
    let max1 = 0;
    let max2 = 0;
    let matVal = 0;
    let hiddenInfoBonus = 0;
    for (let i = 0; i < len; i++) {
      const c = board.cells[base + i];
      const r = c & RANK_MASK;
      const pts = rankPointsFast(r);
      if (r === 1) aces++;
      else if (r === 0) jokers++;
      sum += pts;
      if (pts >= max1) {
        max2 = max1;
        max1 = pts;
      } else if (pts > max2) {
        max2 = pts;
      }
      matVal += r === 1 ? 22e3 : cardMaterialValue(r);
      if ((c & REVEALED_BIT) === 0) {
        if (r === 1) hiddenInfoBonus += 2600;
        else if (r === 0) hiddenInfoBonus += 2800;
        else hiddenInfoBonus += 750;
      }
    }
    if (aces > 0 && len >= 2 && hiddenInfoBonus > 0) {
      hiddenInfoBonus += (len - 1) * 450;
    }
    const x = sq / 7 | 0;
    const y = sq % 7;
    const forwardDepth = owner === 0 ? y : 6 - y;
    const pstSq = x * 7 + forwardDepth;
    const phaseWeight = Math.min(24, board.drawCount[0] + board.drawCount[1] + 10);
    let posBonus = hiddenInfoBonus;
    if (aces >= 2) {
      posBonus -= jokers > 0 ? 16e3 : 85e3;
    }
    if (aces > 0) {
      const mgAce = PST_MG[1 * 49 + pstSq];
      const egAce = PST_EG[1 * 49 + pstSq];
      posBonus += (mgAce * phaseWeight + egAce * (24 - phaseWeight)) / 24 | 0;
      if (len === 2 && jokers === 0) {
        posBonus += hiddenInfoBonus === 0 || forwardDepth >= 1 ? 1400 : -900;
      } else if (len >= 2 && jokers > 0) {
        posBonus -= board.aceCounts[1 - owner] >= 1 ? board.aceCounts[owner] <= 1 ? 36e3 : 22e3 : 2e3;
      }
    } else {
      const role = jokers > 0 ? 0 : sum / len >= 12 ? 2 : 3;
      const mgRole = PST_MG[role * 49 + pstSq];
      const egRole = PST_EG[role * 49 + pstSq];
      posBonus += (mgRole * phaseWeight + egRole * (24 - phaseWeight)) / 24 | 0;
      if (len === 1 && jokers === 0 && forwardDepth >= 3) {
        posBonus -= 5200;
      } else if (len === 2) {
        posBonus += 1850;
        if (jokers > 0) posBonus += 4200;
        else if (sum >= 25) posBonus += 4200;
        else if (sum >= 23) posBonus += 3100;
      } else if (len === 3) {
        if (jokers > 0) posBonus += 4800;
        else if (sum >= 33) posBonus += 2400;
        else posBonus -= 2800;
      } else if (len >= 4) {
        posBonus -= 12e3;
      }
    }
    if (owner === perspectiveFaction) {
      score += matVal + posBonus;
      const idx = myStackCount++;
      evalMySq[idx] = sq;
      evalMyCnt[idx] = len;
      evalMyAces[idx] = aces;
      evalMyJokers[idx] = jokers;
      evalMySum[idx] = sum;
      evalMyMax1[idx] = max1;
      evalMyMax2[idx] = max2;
      evalMyVal[idx] = matVal;
      evalMyCondemned[idx] = 0;
      evalMyAceExposed[idx] = aces > 0 && (hiddenInfoBonus === 0 || forwardDepth >= 1) ? 1 : 0;
      if (aces > 0) {
        if (myAceSq0 === -1) myAceSq0 = sq;
        else myAceSq1 = sq;
      }
    } else {
      score -= matVal + posBonus;
      const idx = opStackCount++;
      evalOpSq[idx] = sq;
      evalOpCnt[idx] = len;
      evalOpAces[idx] = aces;
      evalOpJokers[idx] = jokers;
      evalOpSum[idx] = sum;
      evalOpMax1[idx] = max1;
      evalOpMax2[idx] = max2;
      evalOpVal[idx] = matVal;
      evalOpCondemned[idx] = 0;
      evalOpAceExposed[idx] = aces > 0 && (hiddenInfoBonus === 0 || forwardDepth >= 1) ? 1 : 0;
      if (aces > 0) {
        if (opAceSq0 === -1) opAceSq0 = sq;
        else opAceSq1 = sq;
      }
    }
  }
  if (myAceSq0 !== -1 && myAceSq1 !== -1) {
    const aceDist = CHEB_DIST[myAceSq0 * 49 + myAceSq1];
    if (aceDist >= 3) score += 3200;
    else if (aceDist === 1) score -= 5500;
  }
  if (opAceSq0 !== -1 && opAceSq1 !== -1) {
    const aceDist = CHEB_DIST[opAceSq0 * 49 + opAceSq1];
    if (aceDist >= 3) score -= 3200;
    else if (aceDist === 1) score += 5500;
  }
  const opMovesFirst = board.mover === opFaction;
  const myMovesFirst = board.mover === perspectiveFaction;
  let firstCondemnedMyAceDist = 99;
  let firstCondemnedOpAceDist = 99;
  let opScreenBlockBonusForOp = 0;
  let myScreenBlockBonus = 0;
  const evaluateMyAttacks = () => {
    for (let j = 0; j < opStackCount; j++) {
      const oSq = evalOpSq[j];
      const oAces = evalOpAces[j];
      const oJokers = evalOpJokers[j];
      const oSum = evalOpSum[j];
      const oVal = evalOpVal[j];
      let canWeKill = false;
      let minKillDist = 99;
      let mTop1_0 = 0;
      let mTop1_1 = 0;
      let mTop1_2 = 0;
      let mTop2_0 = 0;
      let mTop2_1 = 0;
      let mTop2_2 = 0;
      let mTop3_0 = 0;
      let mTop3_1 = 0;
      let mAceDist0 = 99;
      let mAceDist1 = 99;
      for (let i = 0; i < myStackCount; i++) {
        if (evalMyCondemned[i] === 1) continue;
        const mSq = evalMySq[i];
        const dCheb = CHEB_DIST[mSq * 49 + oSq];
        if (dCheb > 3) continue;
        const d = minStepsObstacleAware(board, perspectiveFaction, mSq, oSq);
        if (oAces > 0 && d > dCheb && !(board.camouflagedHomeAce[oSq] === 1 && dCheb === 3)) {
          opScreenBlockBonusForOp += d > 3 ? 2200 : 1100;
        }
        if (d > 3) continue;
        const mCnt = evalMyCnt[i];
        const mAces = evalMyAces[i];
        const mJokers = evalMyJokers[i];
        const mSum = evalMySum[i];
        const mMax1 = evalMyMax1[i];
        const mMax2 = evalMyMax2[i];
        if (mAces > 0) {
          for (let a = 0; a < mAces; a++) {
            if (d <= mAceDist0) {
              mAceDist1 = mAceDist0;
              mAceDist0 = d;
            } else if (d < mAceDist1) {
              mAceDist1 = d;
            }
          }
        }
        if (oJokers === 0 && oSum === 1 && mJokers > 0) {
          canWeKill = true;
          if (d < minKillDist) minKillDist = d;
        }
        if (d === 1) {
          const c0 = mMax1;
          const c1 = mCnt >= 2 ? mMax2 : 0;
          const c2 = mCnt >= 3 ? Math.max(1, mSum - mMax1 - mMax2) : 0;
          const arr = [c0, c1, c2];
          for (let k = 0; k < 3; k++) {
            const pts = arr[k];
            if (pts <= 0) break;
            if (pts >= mTop1_0) {
              mTop1_2 = mTop1_1;
              mTop1_1 = mTop1_0;
              mTop1_0 = pts;
            } else if (pts >= mTop1_1) {
              mTop1_2 = mTop1_1;
              mTop1_1 = pts;
            } else if (pts > mTop1_2) {
              mTop1_2 = pts;
            }
          }
        } else if (d === 2) {
          const c0 = mMax1;
          const c1 = mCnt >= 2 ? mMax2 : 0;
          const arr = [c0, c1];
          for (let k = 0; k < 2; k++) {
            const pts = arr[k];
            if (pts <= 0) break;
            if (pts >= mTop2_0) {
              mTop2_2 = mTop2_1;
              mTop2_1 = mTop2_0;
              mTop2_0 = pts;
            } else if (pts >= mTop2_1) {
              mTop2_2 = mTop2_1;
              mTop2_1 = pts;
            } else if (pts > mTop2_2) {
              mTop2_2 = pts;
            }
          }
        } else if (d === 3) {
          const c0 = mMax1;
          const c1 = mCnt >= 2 ? mMax2 : 0;
          if (c0 >= mTop3_0) {
            mTop3_1 = mTop3_0;
            mTop3_0 = c0;
            if (c1 > mTop3_1) mTop3_1 = c1;
          } else if (c0 > mTop3_1) {
            mTop3_1 = c0;
          }
        }
      }
      const neededPts = oAces > 0 ? oSum : oSum + 1;
      let maxReachPts = 0;
      if (oJokers > 0) {
        if (oAces > 0 && mAceDist0 <= 3 && (myAcesTotal >= 2 || opAcesTotal === 1)) {
          canWeKill = true;
          if (mAceDist0 < minKillDist) minKillDist = mAceDist0;
        } else if (mAceDist0 + mAceDist1 <= 3) {
          canWeKill = true;
          if (mAceDist0 < minKillDist) minKillDist = mAceDist0;
        }
      } else {
        if (mAceDist0 <= 3 && (oAces > 0 || evalOpCnt[j] >= 2 || myAcesTotal >= 2)) {
          canWeKill = true;
          if (mAceDist0 < minKillDist) minKillDist = mAceDist0;
        } else {
          const reach1 = Math.max(mTop1_0, mTop2_0, mTop3_0);
          const reach2 = mTop1_0 > 0 ? mTop1_0 + Math.max(mTop1_1, mTop2_0) : 0;
          const reach3 = mTop1_0 > 0 && mTop1_1 > 0 && mTop1_2 > 0 ? mTop1_0 + mTop1_1 + mTop1_2 : 0;
          maxReachPts = Math.max(reach1, reach2, reach3);
          if (maxReachPts >= neededPts) {
            canWeKill = true;
            if (mTop1_0 >= neededPts || reach2 >= neededPts || reach3 >= neededPts) {
              minKillDist = Math.min(minKillDist, 1);
            } else if (mTop2_0 >= neededPts) {
              minKillDist = Math.min(minKillDist, 2);
            } else {
              minKillDist = Math.min(minKillDist, 3);
            }
          }
        }
      }
      if (canWeKill) {
        if (oAces > 0 && board.camouflagedHomeAce[oSq] === 1 && minKillDist === 3) {
          score += myMovesFirst ? 4500 : 1800;
        } else if (myMovesFirst) {
          evalOpCondemned[j] = 1;
          if (oAces > 0) {
            if (opAcesTotal <= oAces) {
              score += 48e4;
            } else if (firstCondemnedOpAceDist === 99) {
              firstCondemnedOpAceDist = minKillDist;
              score += 135e3;
            } else if (firstCondemnedOpAceDist + minKillDist <= 3 && myStackCount >= 2) {
              score += 42e4;
            } else {
              score += 32e3;
            }
          } else if (oJokers > 0 && mAceDist0 + mAceDist1 <= 3) {
            score += Math.round(oVal * 0.92) + 26e3;
          } else {
            score += Math.round(oVal * 0.78);
          }
        } else {
          if (oAces > 0) {
            if (minKillDist === 1) score += opAcesTotal === 1 ? 115e3 : 48e3;
            else if (minKillDist === 2) score += opAcesTotal === 1 ? 42e3 : 18e3;
          } else if (oJokers > 0 && mAceDist0 + mAceDist1 <= 2) {
            score += Math.round(oVal * 0.55) + 14e3;
          } else if (minKillDist <= 2) {
            score += Math.round(oVal * 0.35);
          }
        }
      } else {
        const two2 = Math.max(
          mTop2_0 > 0 && mTop2_1 > 0 ? mTop2_0 + mTop2_1 : 0,
          mTop2_0 > 0 && mTop3_0 > 0 ? mTop2_0 + mTop3_0 : 0,
          mTop3_0 > 0 && mTop3_1 > 0 ? mTop3_0 + mTop3_1 : 0
        );
        const two3 = Math.max(
          mTop2_0 > 0 && mTop2_1 > 0 && mTop2_2 > 0 ? mTop2_0 + mTop2_1 + mTop2_2 : 0,
          mTop1_0 > 0 && mTop2_0 > 0 && mTop2_1 > 0 ? mTop1_0 + mTop2_0 + mTop2_1 : 0,
          mTop1_0 > 0 && mTop2_0 > 0 && mTop3_0 > 0 ? mTop1_0 + mTop2_0 + mTop3_0 : 0
        );
        const twoTurnReachPts = Math.max(maxReachPts, two2, two3);
        const canKillInTwoTurns = oJokers === 0 && twoTurnReachPts >= neededPts || oJokers > 0 && mAceDist0 + mAceDist1 <= 5;
        if (canKillInTwoTurns) {
          if (oAces > 0) {
            score += myMovesFirst ? opAcesTotal === 1 ? 28e3 : 14500 : opAcesTotal === 1 ? 14e3 : 7200;
          } else if (evalOpCnt[j] >= 2) {
            score += Math.round(oVal * (myMovesFirst ? 0.24 : 0.14));
          }
        }
      }
    }
  };
  const evaluateOpAttacks = () => {
    for (let i = 0; i < myStackCount; i++) {
      const mSq = evalMySq[i];
      const mAces = evalMyAces[i];
      const mJokers = evalMyJokers[i];
      const mSum = evalMySum[i];
      const mVal = evalMyVal[i];
      let canOpKill = false;
      let minOpKillDist = 99;
      let top1_0 = 0;
      let top1_1 = 0;
      let top1_2 = 0;
      let top2_0 = 0;
      let top2_1 = 0;
      let top2_2 = 0;
      let top3_0 = 0;
      let top3_1 = 0;
      let minAceDist0 = 99;
      let minAceDist1 = 99;
      for (let j = 0; j < opStackCount; j++) {
        if (evalOpCondemned[j] === 1) continue;
        const oSq = evalOpSq[j];
        const dCheb = CHEB_DIST[oSq * 49 + mSq];
        if (dCheb > 3) continue;
        const d = minStepsObstacleAware(board, opFaction, oSq, mSq);
        if (mAces > 0 && d > dCheb && !(board.camouflagedHomeAce[mSq] === 1 && dCheb === 3)) {
          myScreenBlockBonus += d > 3 ? 2400 : 1200;
        }
        if (d > 3) continue;
        const oCnt = evalOpCnt[j];
        const oAces = evalOpAces[j];
        const oJokers = evalOpJokers[j];
        const oSum = evalOpSum[j];
        const oMax1 = evalOpMax1[j];
        const oMax2 = evalOpMax2[j];
        if (oAces > 0) {
          for (let a = 0; a < oAces; a++) {
            if (d <= minAceDist0) {
              minAceDist1 = minAceDist0;
              minAceDist0 = d;
            } else if (d < minAceDist1) {
              minAceDist1 = d;
            }
          }
        }
        if (mJokers === 0 && mSum === 1 && oJokers > 0) {
          canOpKill = true;
          if (d < minOpKillDist) minOpKillDist = d;
        }
        if (d === 1) {
          const c0 = oMax1;
          const c1 = oCnt >= 2 ? oMax2 : 0;
          const c2 = oCnt >= 3 ? Math.max(1, oSum - oMax1 - oMax2) : 0;
          const arr = [c0, c1, c2];
          for (let k = 0; k < 3; k++) {
            const pts = arr[k];
            if (pts <= 0) break;
            if (pts >= top1_0) {
              top1_2 = top1_1;
              top1_1 = top1_0;
              top1_0 = pts;
            } else if (pts >= top1_1) {
              top1_2 = top1_1;
              top1_1 = pts;
            } else if (pts > top1_2) {
              top1_2 = pts;
            }
          }
        } else if (d === 2) {
          const c0 = oMax1;
          const c1 = oCnt >= 2 ? oMax2 : 0;
          const arr = [c0, c1];
          for (let k = 0; k < 2; k++) {
            const pts = arr[k];
            if (pts <= 0) break;
            if (pts >= top2_0) {
              top2_2 = top2_1;
              top2_1 = top2_0;
              top2_0 = pts;
            } else if (pts >= top2_1) {
              top2_2 = top2_1;
              top2_1 = pts;
            } else if (pts > top2_2) {
              top2_2 = pts;
            }
          }
        } else if (d === 3) {
          const c0 = oMax1;
          const c1 = oCnt >= 2 ? oMax2 : 0;
          if (c0 >= top3_0) {
            top3_1 = top3_0;
            top3_0 = c0;
            if (c1 > top3_1) top3_1 = c1;
          } else if (c0 > top3_1) {
            top3_1 = c0;
          }
        }
      }
      const neededPts = mAces > 0 ? mSum : mSum + 1;
      const reach1 = Math.max(top1_0, top2_0, top3_0);
      const reach2 = top1_0 > 0 ? top1_0 + Math.max(top1_1, top2_0) : 0;
      const reach3 = top1_0 > 0 && top1_1 > 0 && top1_2 > 0 ? top1_0 + top1_1 + top1_2 : 0;
      const maxReachablePts = Math.max(reach1, reach2, reach3);
      if (mJokers > 0) {
        if (mAces > 0 && minAceDist0 <= 3) {
          canOpKill = true;
          if (minAceDist0 < minOpKillDist) minOpKillDist = minAceDist0;
        } else if (minAceDist0 + minAceDist1 <= 3) {
          canOpKill = true;
          if (minAceDist0 < minOpKillDist) minOpKillDist = minAceDist0;
        }
      } else {
        if (minAceDist0 <= 3) {
          canOpKill = true;
          if (minAceDist0 < minOpKillDist) minOpKillDist = minAceDist0;
        } else if (maxReachablePts >= neededPts) {
          canOpKill = true;
          if (top1_0 >= neededPts || reach2 >= neededPts || reach3 >= neededPts) {
            minOpKillDist = Math.min(minOpKillDist, 1);
          } else if (top2_0 >= neededPts) {
            minOpKillDist = Math.min(minOpKillDist, 2);
          } else {
            minOpKillDist = Math.min(minOpKillDist, 3);
          }
        }
      }
      let avTop1_0 = 0;
      let avTop1_1 = 0;
      let avTop2_0 = 0;
      let avTop3_0 = 0;
      let avHasAce = false;
      for (let k = 0; k < myStackCount; k++) {
        if (k === i || evalMyCondemned[k] === 1) continue;
        const aSq = evalMySq[k];
        const dAv = CHEB_DIST[aSq * 49 + mSq];
        if (dAv < 1 || dAv > 3) continue;
        if (evalMyAces[k] > 0 && myAcesTotal > mAces) {
          avHasAce = true;
        }
        const aMax1 = evalMyMax1[k];
        const aMax2 = evalMyCnt[k] >= 2 ? evalMyMax2[k] : 0;
        if (dAv === 1) {
          if (aMax1 >= avTop1_0) {
            avTop1_1 = avTop1_0;
            avTop1_0 = aMax1;
            if (aMax2 > avTop1_1) avTop1_1 = aMax2;
          } else if (aMax1 > avTop1_1) {
            avTop1_1 = aMax1;
          }
        } else if (dAv === 2) {
          if (aMax1 > avTop2_0) avTop2_0 = aMax1;
        } else if (dAv === 3) {
          if (aMax1 > avTop3_0) avTop3_0 = aMax1;
        }
      }
      const avMax1 = Math.max(avTop1_0, avTop2_0, avTop3_0);
      const avMax2 = avTop1_0 > 0 ? avTop1_0 + Math.max(avTop1_1, avTop2_0) : 0;
      const avMaxReachPts = Math.max(avMax1, avMax2);
      if (canOpKill) {
        if (mAces > 0 && board.camouflagedHomeAce[mSq] === 1 && minOpKillDist === 3) {
          score -= opMovesFirst ? 4500 : 1800;
        } else if (opMovesFirst) {
          evalMyCondemned[i] = 1;
          if (mAces > 0) {
            if (myAcesTotal <= mAces) {
              score -= 48e4;
            } else if (firstCondemnedMyAceDist === 99) {
              firstCondemnedMyAceDist = minOpKillDist;
              score -= 135e3;
            } else if (firstCondemnedMyAceDist + minOpKillDist <= 3 && opStackCount >= 2) {
              score -= 42e4;
            } else {
              score -= 32e3;
            }
          } else if (mJokers > 0 && minAceDist0 + minAceDist1 <= 3) {
            score -= Math.round(mVal * 0.92) + 26e3;
          } else {
            const oppCommittedPts = reach1 >= neededPts ? reach1 : reach2 >= neededPts ? reach2 : Math.max(neededPts, reach3);
            const hasAvenger = avHasAce || avMaxReachPts >= oppCommittedPts;
            score -= Math.round(hasAvenger ? mVal * 0.48 : mVal * 0.88);
          }
        } else {
          if (mAces > 0) {
            if (minOpKillDist === 1) score -= myAcesTotal === 1 ? 115e3 : 48e3;
            else if (minOpKillDist === 2) score -= myAcesTotal === 1 ? 42e3 : 18e3;
          } else if (mJokers > 0 && minAceDist0 + minAceDist1 <= 2) {
            score -= Math.round(mVal * 0.55) + 14e3;
          } else if (minOpKillDist <= 2) {
            score -= Math.round(mVal * 0.35);
          }
        }
      } else {
        const opTwo2 = Math.max(
          top2_0 > 0 && top2_1 > 0 ? top2_0 + top2_1 : 0,
          top2_0 > 0 && top3_0 > 0 ? top2_0 + top3_0 : 0,
          top3_0 > 0 && top3_1 > 0 ? top3_0 + top3_1 : 0
        );
        const opTwo3 = Math.max(
          top2_0 > 0 && top2_1 > 0 && top2_2 > 0 ? top2_0 + top2_1 + top2_2 : 0,
          top1_0 > 0 && top2_0 > 0 && top2_1 > 0 ? top1_0 + top2_0 + top2_1 : 0,
          top1_0 > 0 && top2_0 > 0 && top3_0 > 0 ? top1_0 + top2_0 + top3_0 : 0
        );
        const opTwoTurnReachPts = Math.max(maxReachablePts, opTwo2, opTwo3);
        const myReinforceCap = Math.max(0, 4 - evalMyCnt[i]);
        const myReinforcePts = myReinforceCap === 0 ? 0 : myReinforceCap === 1 ? avMax1 : avMaxReachPts;
        if (mJokers === 0 && opTwoTurnReachPts >= neededPts) {
          const unreinforceable = opTwoTurnReachPts >= neededPts + myReinforcePts;
          if (mAces > 0) {
            score -= unreinforceable ? myAcesTotal <= mAces ? 36e3 : 18500 : myAcesTotal <= mAces ? 16e3 : 8500;
          } else if (evalMyCnt[i] >= 2 && unreinforceable && !avHasAce) {
            score -= Math.round(mVal * 0.22);
          }
        }
      }
    }
  };
  if (myMovesFirst) {
    evaluateMyAttacks();
    evaluateOpAttacks();
  } else {
    evaluateOpAttacks();
    evaluateMyAttacks();
  }
  if (opScreenBlockBonusForOp > 0) {
    score -= Math.min(4400, opScreenBlockBonusForOp);
  }
  if (myScreenBlockBonus > 0) {
    score += Math.min(4800, myScreenBlockBonus);
  }
  for (let i = 0; i < myStackCount; i++) {
    const mSq = evalMySq[i];
    const mAces = evalMyAces[i];
    const mJokers = evalMyJokers[i];
    const mCnt = evalMyCnt[i];
    if (mAces > 0) continue;
    if (myAceSq0 !== -1 && CHEB_DIST[mSq * 49 + myAceSq0] === 1 || myAceSq1 !== -1 && CHEB_DIST[mSq * 49 + myAceSq1] === 1) {
      score += 1750 + (mCnt >= 2 ? 950 : 0);
    }
    if (evalMyCondemned[i] === 0) {
      const d0 = opAceSq0 !== -1 ? CHEB_DIST[mSq * 49 + opAceSq0] : 99;
      const d1 = opAceSq1 !== -1 ? CHEB_DIST[mSq * 49 + opAceSq1] : 99;
      const minD = d0 < d1 ? d0 : d1;
      if (minD <= 4) {
        const siegeBonus = (5 - minD) * (mJokers > 0 ? 2200 : mCnt >= 2 ? 1650 : 950);
        score += siegeBonus;
      }
      for (let j = 0; j < opStackCount; j++) {
        const oSq = evalOpSq[j];
        const d = CHEB_DIST[mSq * 49 + oSq];
        if (d <= 3) {
          const pAce = board.acePrior[oSq];
          if (pAce >= 38 && oSq !== opAceSq0 && oSq !== opAceSq1) {
            score += (4 - d) * (mCnt >= 2 ? 950 : 480) * pAce / 100 | 0;
          }
          const pJkr = board.jokerPrior[oSq];
          if (d === 1 && pJkr >= 42 && mJokers === 0 && mCnt >= 2 && opMovesFirst) {
            score -= 2800 * pJkr / 100 | 0;
          }
        }
      }
    }
  }
  for (let aIdx = 0; aIdx < 2; aIdx++) {
    const targetAceSq = aIdx === 0 ? opAceSq0 : opAceSq1;
    if (targetAceSq === -1) continue;
    let pincerAttackers = 0;
    let pincerAt1 = 0;
    let pincerWithin2 = 0;
    let insideTrackCutoffs = 0;
    let quadrantMask = 0;
    const ax = targetAceSq / 7 | 0;
    const ay = targetAceSq % 7;
    const opCenterDist = Math.max(Math.abs(ax - 3), Math.abs(ay - 3));
    const targetAceIsLone = board.counts[targetAceSq] === 1;
    for (let i = 0; i < myStackCount; i++) {
      if (evalMyCondemned[i] === 1) continue;
      const mSq = evalMySq[i];
      const d = CHEB_DIST[mSq * 49 + targetAceSq];
      if (d <= 4 && (evalMyCnt[i] >= 2 || evalMyJokers[i] > 0 || evalMySum[i] >= 12 || evalMyAces[i] > 0 && myAcesTotal >= 2)) {
        pincerAttackers++;
        if (d === 1) pincerAt1++;
        if (d <= 2) pincerWithin2++;
        const mx = mSq / 7 | 0;
        const my = mSq % 7;
        const myCenterDist = Math.max(Math.abs(mx - 3), Math.abs(my - 3));
        if (d <= 3 && myCenterDist <= opCenterDist && opCenterDist >= 2) {
          insideTrackCutoffs++;
        }
        const qBit = (mx < ax ? 1 : mx > ax ? 2 : 4) | (my < ay ? 8 : my > ay ? 16 : 32);
        quadrantMask |= qBit;
      }
    }
    const nCnt = NEIGHBOR_COUNTS[targetAceSq];
    const nBase = targetAceSq * 8;
    let safeEscapes = 0;
    for (let n = 0; n < nCnt; n++) {
      const escSq = NEIGHBORS[nBase + n];
      if (board.factionCounts[(escSq << 1) + opFaction] >= 4) continue;
      let controlledByUs = false;
      for (let i = 0; i < myStackCount; i++) {
        if (evalMyCondemned[i] === 1) continue;
        if (CHEB_DIST[evalMySq[i] * 49 + escSq] <= 2 && (evalMySum[i] >= 10 || evalMyAces[i] > 0 && myAcesTotal >= 2 || evalMyJokers[i] > 0 && targetAceIsLone)) {
          controlledByUs = true;
          break;
        }
      }
      if (!controlledByUs) safeEscapes++;
    }
    const endgameMult = opAcesTotal === 1 ? 1.85 : 1;
    if (insideTrackCutoffs > 0) {
      score += Math.round(insideTrackCutoffs * opCenterDist * 850 * endgameMult);
    }
    if (pincerAttackers >= 2) {
      const oppositeFlank = (quadrantMask & 3) === 3 || (quadrantMask & 24) === 24;
      const orthogonalL = (quadrantMask & 3) !== 0 && (quadrantMask & 24) !== 0;
      const multiAngle = oppositeFlank ? 1.4 : orthogonalL ? 1.25 : 1;
      score += Math.round(pincerAttackers * 4800 * endgameMult * multiAngle);
      if (pincerAt1 >= 1 && pincerWithin2 >= 2) {
        score += Math.round(3200 * endgameMult);
      } else if (pincerWithin2 >= 2) {
        score += Math.round(1600 * endgameMult);
      }
    }
    if (safeEscapes <= 2) {
      score += Math.round((3 - safeEscapes) * 6500 * endgameMult);
    }
    if (pincerAttackers >= 1) {
      const isCorner = (ax === 0 || ax === 6) && (ay === 0 || ay === 6);
      const isEdge = ax === 0 || ax === 6 || ay === 0 || ay === 6;
      if (isCorner) score += Math.round(8500 * endgameMult);
      else if (isEdge && safeEscapes <= 3) score += Math.round(3800 * endgameMult);
    }
  }
  for (let aIdx = 0; aIdx < 2; aIdx++) {
    const myAceSq = aIdx === 0 ? myAceSq0 : myAceSq1;
    if (myAceSq === -1) continue;
    let enemySiegeStacks = 0;
    let enemyAt1 = 0;
    let enemyWithin2 = 0;
    const myAceIsLone = board.counts[myAceSq] === 1;
    for (let j = 0; j < opStackCount; j++) {
      const oSq = evalOpSq[j];
      const d = CHEB_DIST[oSq * 49 + myAceSq];
      if (d <= 4) {
        enemySiegeStacks++;
        if (d === 1) enemyAt1++;
        if (d <= 2) enemyWithin2++;
      }
    }
    if (enemySiegeStacks > 0) {
      const nCnt = NEIGHBOR_COUNTS[myAceSq];
      const nBase = myAceSq * 8;
      let mySafeEscapes = 0;
      for (let n = 0; n < nCnt; n++) {
        const escSq = NEIGHBORS[nBase + n];
        if (board.factionCounts[(escSq << 1) + perspectiveFaction] >= 4) continue;
        let controlledByOp = false;
        for (let j = 0; j < opStackCount; j++) {
          if (CHEB_DIST[evalOpSq[j] * 49 + escSq] <= 2 && (evalOpSum[j] >= 10 || evalOpAces[j] > 0 || evalOpJokers[j] > 0 && myAceIsLone)) {
            controlledByOp = true;
            break;
          }
        }
        if (!controlledByOp) mySafeEscapes++;
      }
      const myEndgameMult = myAcesTotal === 1 ? 1.85 : 1;
      if (mySafeEscapes <= 2) {
        score -= Math.round((3 - mySafeEscapes) * 6800 * myEndgameMult);
      }
      if (enemySiegeStacks >= 2) {
        score -= Math.round(enemySiegeStacks * 4200 * myEndgameMult);
        if (enemyAt1 >= 1 && enemyWithin2 >= 2) {
          score -= Math.round(3200 * myEndgameMult);
        } else if (enemyWithin2 >= 2) {
          score -= Math.round(1600 * myEndgameMult);
        }
      }
      const mx = myAceSq / 7 | 0;
      const my = myAceSq % 7;
      const isCorner = (mx === 0 || mx === 6) && (my === 0 || my === 6);
      const isEdge = mx === 0 || mx === 6 || my === 0 || my === 6;
      if (isCorner) score -= Math.round(9200 * myEndgameMult);
      else if (isEdge && mySafeEscapes <= 3) score -= Math.round(4200 * myEndgameMult);
    }
  }
  let totalMyJokers = 0;
  let totalOpJokers = 0;
  for (let i = 0; i < myStackCount; i++) totalMyJokers += evalMyJokers[i];
  for (let j = 0; j < opStackCount; j++) totalOpJokers += evalOpJokers[j];
  if (myAcesTotal === 2 && opAcesTotal === 1 && opAceSq0 !== -1) {
    const dA0 = myAceSq0 !== -1 ? CHEB_DIST[myAceSq0 * 49 + opAceSq0] : 99;
    const dA1 = myAceSq1 !== -1 ? CHEB_DIST[myAceSq1 * 49 + opAceSq0] : 99;
    const minHunterDist = dA0 < dA1 ? dA0 : dA1;
    if (minHunterDist <= 4) {
      score += (5 - minHunterDist) * 2800;
    }
  } else if (opAcesTotal === 2 && myAcesTotal === 1 && myAceSq0 !== -1) {
    const dA0 = opAceSq0 !== -1 ? CHEB_DIST[opAceSq0 * 49 + myAceSq0] : 99;
    const dA1 = opAceSq1 !== -1 ? CHEB_DIST[opAceSq1 * 49 + myAceSq0] : 99;
    const minHunterDist = dA0 < dA1 ? dA0 : dA1;
    if (minHunterDist <= 4) {
      score -= (5 - minHunterDist) * 2800;
    }
  }
  for (let i = 0; i < myStackCount; i++) {
    if (evalMyCondemned[i] === 1 || evalMyAces[i] > 0) continue;
    const mSq = evalMySq[i];
    const mCnt = evalMyCnt[i];
    const mSum = evalMySum[i];
    const mJokers = evalMyJokers[i];
    if (mJokers > 0 && mCnt >= 2 && mSum >= 13 && totalOpJokers === 0 && board.drawCount[opFaction] === 0) {
      score += 6800;
    }
    if (mCnt >= 2) {
      for (let j = 0; j < opStackCount; j++) {
        if (evalOpCnt[j] < 2) continue;
        const oSq = evalOpSq[j];
        const d = CHEB_DIST[mSq * 49 + oSq];
        if (d === 2) {
          if (mSum > evalOpSum[j] || mJokers > 0 && evalOpJokers[j] === 0) {
            score += opMovesFirst ? 2600 : -1200;
          }
        }
      }
    }
  }
  return score;
}
var searchNodes = 0;
var searchTTHits = 0;
var searchDeadlineMs = 0;
var searchMaxNodes = 3600;
var searchAborted = false;
var lastStockfishTelemetry = {
  nodesSearched: 0,
  ttHits: 0,
  ttHitRate: 0,
  depthReached: 0,
  worldsEvaluated: 0,
  mateDetected: "NONE",
  timeSpentMs: 0
};
function pvs(board, plyRemaining, alpha, beta, treePly, prevMove) {
  searchNodes++;
  if (searchNodes >= searchMaxNodes) {
    searchAborted = true;
    return 0;
  }
  const myFaction = board.mover;
  const opFaction = 1 - myFaction;
  if (board.movesRemaining === 3) {
    if (board.aceCounts[myFaction] === 0) return -9e5 + treePly;
    if (board.aceCounts[opFaction] === 0) return 9e5 - treePly;
  }
  if (plyRemaining <= 0 && board.movesRemaining === 3 || treePly >= MAX_PLY - 4) {
    return evaluateFlatBoard(board, myFaction);
  }
  const ttIdx = (board.hashLo ^ board.hashHi) & TT_MASK;
  const isTTHit = ttFlag[ttIdx] !== TT_FLAG_NONE && ttHashLo[ttIdx] === board.hashLo && ttHashHi[ttIdx] === board.hashHi;
  let ttMove = 0;
  if (isTTHit) {
    searchTTHits++;
    ttMove = ttBestMove[ttIdx];
    if (ttDepth[ttIdx] >= plyRemaining && treePly > 0) {
      const storedScore = ttScore[ttIdx];
      const flag = ttFlag[ttIdx];
      if (flag === TT_FLAG_EXACT) return storedScore;
      if (flag === TT_FLAG_LOWER && storedScore >= beta) return storedScore;
      if (flag === TT_FLAG_UPPER && storedScore <= alpha) return storedScore;
    }
  }
  const origAlpha = alpha;
  const numMoves = generateFlatMoves(board, treePly, ttMove, prevMove);
  if (numMoves === 0) {
    board.makeStep(PASS_MOVE_BIT, treePly);
    const sc = -pvs(board, plyRemaining - 1, -beta, -alpha, treePly + 1, 0);
    board.unmakeStep(treePly);
    return sc;
  }
  let bestScore = -1e6;
  let bestMove = plyMoveList[treePly * 128];
  const maxMovesToSearch = treePly === 0 ? Math.min(numMoves, 22) : treePly <= 2 ? Math.min(numMoves, board.movesRemaining === 1 ? 10 : 12) : Math.min(numMoves, board.movesRemaining === 1 ? 7 : 9);
  for (let i = 0; i < maxMovesToSearch; i++) {
    const mv = pickNextBestMove(treePly, i, numMoves);
    const isSpawn = (mv & SPAWN_MOVE_BIT) !== 0;
    const endsTurn = board.movesRemaining === 1 || isSpawn;
    const stepCost = isSpawn ? Math.min(plyRemaining, 3) : 1;
    let nextPlyRem = plyRemaining - stepCost;
    const opAcesBefore = board.aceCounts[opFaction];
    board.makeStep(mv, treePly);
    let isForcingCheckOrAceKill = false;
    if (endsTurn && !isSpawn && board.aceCounts[myFaction] > 0 && board.aceCounts[opFaction] > 0) {
      if (board.aceCounts[opFaction] < opAcesBefore) {
        isForcingCheckOrAceKill = true;
      } else {
        const toSq = mv >> MOVE_TO_SHIFT & MOVE_TO_MASK;
        const nCnt = NEIGHBOR_COUNTS[toSq];
        const nBase = toSq * 8;
        for (let n = 0; n < nCnt; n++) {
          const adjSq = NEIGHBORS[nBase + n];
          const adjLen = board.counts[adjSq];
          if (adjLen === 0) continue;
          const adjBase = adjSq << 3;
          for (let k = 0; k < adjLen; k++) {
            const c = board.cells[adjBase + k];
            if ((c >> OWNER_SHIFT & 1) === opFaction && (c & RANK_MASK) === 1) {
              isForcingCheckOrAceKill = true;
              break;
            }
          }
          if (isForcingCheckOrAceKill) break;
        }
      }
      if (isForcingCheckOrAceKill && treePly <= 6 && nextPlyRem === 0) {
        nextPlyRem += 3;
      }
    }
    let score;
    if (endsTurn) {
      if (i === 0) {
        score = -pvs(board, nextPlyRem, -beta, -alpha, treePly + 1, 0);
      } else {
        let reduction = 0;
        if (!isForcingCheckOrAceKill && i >= 3 && nextPlyRem >= 3) {
          reduction = 3;
        }
        score = -pvs(board, nextPlyRem - reduction, -alpha - 1, -alpha, treePly + 1, 0);
        if (score > alpha && (score < beta || reduction > 0)) {
          score = -pvs(board, nextPlyRem, -beta, -alpha, treePly + 1, 0);
        }
      }
    } else {
      if (i === 0) {
        score = pvs(board, nextPlyRem, alpha, beta, treePly + 1, mv);
      } else {
        let intraRed = 0;
        if (i >= 4 && nextPlyRem >= 4) {
          intraRed = 3;
        }
        score = pvs(board, nextPlyRem - intraRed, alpha, alpha + 1, treePly + 1, mv);
        if (score > alpha && (score < beta || intraRed > 0)) {
          score = pvs(board, nextPlyRem, alpha, beta, treePly + 1, mv);
        }
      }
    }
    board.unmakeStep(treePly);
    if (searchAborted) {
      return treePly === 0 && bestScore > -999999 ? bestScore : 0;
    }
    if (score > bestScore) {
      bestScore = score;
      bestMove = mv;
      if (score > alpha) {
        alpha = score;
        if (alpha >= beta) {
          if (!isSpawn) {
            const toSq = mv >> MOVE_TO_SHIFT & MOVE_TO_MASK;
            if (board.factionCounts[(toSq << 1) + opFaction] === 0) {
              if (killerMoves[treePly * 2] !== mv) {
                killerMoves[treePly * 2 + 1] = killerMoves[treePly * 2];
                killerMoves[treePly * 2] = mv;
              }
              const fromSq = mv & MOVE_FROM_MASK;
              historyTable[myFaction * 2401 + fromSq * 49 + toSq] += (plyRemaining + 1) * (plyRemaining + 1) * 64;
              if (prevMove > 0 && (prevMove & SPAWN_MOVE_BIT) === 0) {
                counterMoves[myFaction << 12 | prevMove & 4095] = mv;
              }
            }
          }
          break;
        }
      }
    }
  }
  const prevGen = ttGeneration[ttIdx];
  if (ttFlag[ttIdx] === TT_FLAG_NONE || prevGen !== currentSearchGen || plyRemaining >= ttDepth[ttIdx] - 1) {
    ttHashLo[ttIdx] = board.hashLo;
    ttHashHi[ttIdx] = board.hashHi;
    ttScore[ttIdx] = bestScore;
    ttDepth[ttIdx] = plyRemaining;
    ttBestMove[ttIdx] = bestMove;
    ttGeneration[ttIdx] = currentSearchGen;
    if (bestScore <= origAlpha) {
      ttFlag[ttIdx] = TT_FLAG_UPPER;
    } else if (bestScore >= beta) {
      ttFlag[ttIdx] = TT_FLAG_LOWER;
    } else {
      ttFlag[ttIdx] = TT_FLAG_EXACT;
    }
  }
  return bestScore;
}
var sharedRootBoard = new FlatBoard();
function advanceStockfishSearchGeneration() {
  currentSearchGen = currentSearchGen + 1 & 255;
  if (currentSearchGen === 0) currentSearchGen = 1;
  resetSearchHeuristics();
  lastStockfishTelemetry.nodesSearched = 0;
  lastStockfishTelemetry.ttHits = 0;
  lastStockfishTelemetry.ttHitRate = 0;
  lastStockfishTelemetry.depthReached = 0;
  lastStockfishTelemetry.worldsEvaluated = 0;
  lastStockfishTelemetry.mateDetected = "NONE";
  lastStockfishTelemetry.timeSpentMs = 0;
}
function runStockfishPVSOnPostTurnBoard(postMyBoard, myFaction, myDraw, opDraw, turnNumber, timeBudgetMs = 22, maxMicroMoveDepth = 6, myDrawRanks, opDrawRanks, opAceProb, opJokerProb) {
  const opFaction = 1 - myFaction;
  const b = sharedRootBoard;
  b.reset();
  if (opAceProb) {
    for (let sq = 0; sq < 49; sq++) {
      b.acePrior[sq] = Math.min(100, Math.round(opAceProb[sq] * 100));
    }
  }
  if (opJokerProb) {
    for (let sq = 0; sq < 49; sq++) {
      b.jokerPrior[sq] = Math.min(100, Math.round(opJokerProb[sq] * 100));
    }
  }
  for (let sq = 0; sq < 49; sq++) {
    const tile = postMyBoard[sq];
    const len = Math.min(8, tile.length);
    if (len === 0) continue;
    const base = sq << 3;
    let f0 = 0;
    let f1 = 0;
    for (let i = 0; i < len; i++) {
      const c = tile[i];
      const r = c.rank >= 0 ? c.rank & 15 : 11;
      const owner = c.owner & 1;
      let cardByte = r | owner << OWNER_SHIFT;
      if (c.revealed) cardByte |= REVEALED_BIT;
      if (c.locked) cardByte |= LOCKED_BIT;
      b.cells[base + i] = cardByte;
      if (owner === 0) f0++;
      else f1++;
      if (r === 1) b.aceCounts[owner]++;
    }
    b.counts[sq] = len;
    b.factionCounts[sq << 1] = f0;
    b.factionCounts[(sq << 1) + 1] = f1;
  }
  if (b.aceCounts[myFaction] === 0) {
    return { opScore: 9e5, nodes: 1, depthReached: 0 };
  }
  if (b.aceCounts[opFaction] === 0) {
    return { opScore: -9e5, nodes: 1, depthReached: 0 };
  }
  if (b.aceCounts[myFaction] >= 2) {
    let unrevHomeSingles = 0;
    for (let sq = 0; sq < 49; sq++) {
      const y = sq % 7;
      const myDepth = myFaction === 0 ? y : 6 - y;
      if (myDepth <= 1 && b.counts[sq] === 1 && b.factionCounts[(sq << 1) + myFaction] === 1) {
        if ((b.cells[sq << 3] & REVEALED_BIT) === 0) {
          unrevHomeSingles++;
        }
      }
    }
    if (unrevHomeSingles >= 2) {
      for (let sq = 0; sq < 49; sq++) {
        const y = sq % 7;
        const myDepth = myFaction === 0 ? y : 6 - y;
        if (myDepth === 0 && b.counts[sq] === 1 && b.factionCounts[(sq << 1) + myFaction] === 1) {
          const cardByte = b.cells[sq << 3];
          if ((cardByte & REVEALED_BIT) === 0 && (cardByte & RANK_MASK) === 1) {
            let enemyWithin2 = false;
            for (let eSq = 0; eSq < 49; eSq++) {
              if (b.factionCounts[(eSq << 1) + opFaction] > 0 && CHEB_DIST[eSq * 49 + sq] <= 2) {
                enemyWithin2 = true;
                break;
              }
            }
            if (!enemyWithin2) {
              b.camouflagedHomeAce[sq] = 1;
            }
          }
        }
      }
    }
  }
  b.drawCount[myFaction] = Math.max(0, Math.min(6, myDraw));
  b.drawCount[opFaction] = Math.max(0, Math.min(6, opDraw));
  const defaultDrawRanks = [11, 11, 10, 10, 9, 9];
  for (let i = 0; i < 6; i++) {
    const myR = myDrawRanks && myDrawRanks[i] !== void 0 ? myDrawRanks[i] : defaultDrawRanks[i];
    const opR = opDrawRanks && opDrawRanks[i] !== void 0 ? opDrawRanks[i] : defaultDrawRanks[i];
    b.drawPile[(myFaction << 3) + i] = myR & 15 | myFaction << OWNER_SHIFT;
    b.drawPile[(opFaction << 3) + i] = opR & 15 | opFaction << OWNER_SHIFT;
  }
  b.mover = opFaction;
  b.movesRemaining = 3;
  b.turnNumber = turnNumber;
  b.recomputeFullHash();
  searchNodes = 0;
  searchTTHits = 0;
  searchAborted = false;
  const startMs = Date.now();
  searchDeadlineMs = startMs + timeBudgetMs;
  searchMaxNodes = Math.max(1800, timeBudgetMs * 180);
  let bestOpScore = evaluateFlatBoard(b, opFaction);
  let depthReached = 0;
  for (let depth = 3; depth <= maxMicroMoveDepth; depth += 3) {
    const alpha = depth > 3 ? bestOpScore - 45e3 : -95e4;
    const beta = depth > 3 ? bestOpScore + 45e3 : 95e4;
    let sc = pvs(b, depth, alpha, beta, 0, 0);
    if (!searchAborted && (sc <= alpha || sc >= beta)) {
      sc = pvs(b, depth, -95e4, 95e4, 0, 0);
    }
    if (searchAborted) {
      if (sc > bestOpScore && sc <= 95e4) {
        bestOpScore = sc;
      }
      break;
    }
    bestOpScore = sc;
    depthReached = depth;
    if (bestOpScore >= 85e4 || bestOpScore <= -85e4) {
      break;
    }
  }
  const elapsed = Date.now() - startMs;
  lastStockfishTelemetry.nodesSearched += searchNodes;
  lastStockfishTelemetry.ttHits += searchTTHits;
  lastStockfishTelemetry.ttHitRate = lastStockfishTelemetry.nodesSearched > 0 ? Number((lastStockfishTelemetry.ttHits / lastStockfishTelemetry.nodesSearched).toFixed(3)) : 0;
  if (depthReached > lastStockfishTelemetry.depthReached) {
    lastStockfishTelemetry.depthReached = depthReached;
  }
  lastStockfishTelemetry.worldsEvaluated++;
  lastStockfishTelemetry.timeSpentMs += elapsed;
  if (bestOpScore <= -85e4) {
    lastStockfishTelemetry.mateDetected = "MATE_IN_2";
  }
  const initialOpAceDiff = b.aceCounts[opFaction] - b.aceCounts[myFaction];
  const normalizedOpScore = Math.abs(bestOpScore) >= 75e4 ? bestOpScore : bestOpScore - initialOpAceDiff * 187e3;
  return { opScore: normalizedOpScore, nodes: searchNodes, depthReached };
}

// ts_bridge/engine/openingAndEndgameBooks.ts
var lastBookTelemetry = {
  phaseMode: "OPENING_BOOK",
  activeBookName: "Twin-Citadel & Royal Spearhead",
  activeRuleSummary: "Consolidating starting court cards into 24+ pt power stacks before reserve deployment.",
  opponentArchetype: "BALANCED_STANDARD",
  endgamePattern: null
};
function cardPoints(rank) {
  if (rank === 0 || rank === 1) return 1;
  if (rank >= 9 && rank <= 13) return rank;
  return 11;
}
function detectOpponentOpeningArchetype(board, myFaction, opBelief, opDraw, turnNumber) {
  const opFaction = 1 - myFaction;
  let rushingUnits = 0;
  let loneDeepStalkers = 0;
  let backRowStacks = 0;
  let leftFlankCards = 0;
  let rightFlankCards = 0;
  let totalOpBoardCards = 0;
  for (let sq = 0; sq < 49; sq++) {
    const tile = board[sq];
    if (!tile || tile.length === 0) continue;
    let opCnt = 0;
    for (let k = 0; k < tile.length; k++) {
      if (tile[k].owner === opFaction) opCnt++;
    }
    if (opCnt === 0) continue;
    totalOpBoardCards += opCnt;
    const x = sq / 7 | 0;
    const y = sq % 7;
    const opDepth = opFaction === 0 ? y : 6 - y;
    if (x <= 2) leftFlankCards += opCnt;
    else if (x >= 4) rightFlankCards += opCnt;
    if (opDepth >= 3) {
      rushingUnits += opCnt;
      if (opCnt === 1 && (opBelief.tileAceProb[sq] >= 0.25 || opBelief.tileJokerProb[sq] >= 0.2)) {
        loneDeepStalkers++;
      }
    }
    if (opDepth <= 1 && opCnt >= 2) {
      backRowStacks++;
    }
  }
  if (loneDeepStalkers >= 1 && rushingUnits === 1) {
    return "LONE_ASSASSIN_PROBE";
  }
  if (rushingUnits >= 2 || turnNumber <= 3 && rushingUnits >= 1) {
    return "BLITZ_RUSH";
  }
  if (backRowStacks >= 2 || turnNumber <= 4 && opDraw <= 6 && rushingUnits === 0) {
    return "TURTLE_FORTRESS";
  }
  if (totalOpBoardCards >= 6 && leftFlankCards >= totalOpBoardCards - 1) {
    return "FLANK_OVERLOAD_LEFT";
  }
  if (totalOpBoardCards >= 6 && rightFlankCards >= totalOpBoardCards - 1) {
    return "FLANK_OVERLOAD_RIGHT";
  }
  return "BALANCED_STANDARD";
}
function evaluateOpeningBookRules(postBoard, myFaction, opBelief, myDrawAfter, opDraw, turnNumber, wasSpawn, isIntermediateStep, condemnedSq) {
  if (turnNumber > 7) return 0;
  const opFaction = 1 - myFaction;
  const archetype = detectOpponentOpeningArchetype(postBoard, myFaction, opBelief, opDraw, turnNumber);
  let bookScore = 0;
  const myAceSquares = [];
  const myPowerStacks = [];
  let unmergedSingleCourtCardsOnBackRow = 0;
  let unmergedSingleCourtCardsTotal = 0;
  let hasLoneUnrevealedJoker = false;
  let backRowDecoyFile = -1;
  let totalMyCards = 0;
  let totalOpCards = 0;
  const opRushingSquares = [];
  for (let sq = 0; sq < 49; sq++) {
    const tile = postBoard[sq];
    if (!tile || tile.length === 0) continue;
    const x = sq / 7 | 0;
    const y = sq % 7;
    const myDepth = myFaction === 0 ? y : 6 - y;
    const opDepth = opFaction === 0 ? y : 6 - y;
    let myCnt = 0;
    let opCnt = 0;
    let hasMyAce = false;
    let hasMyJoker = false;
    let hasMyUnrevJoker = false;
    let myPts = 0;
    for (let k = 0; k < tile.length; k++) {
      const c = tile[k];
      if (c.owner === myFaction) {
        myCnt++;
        if (c.rank === 1) hasMyAce = true;
        else if (c.rank === 0) {
          hasMyJoker = true;
          if (!c.revealed) hasMyUnrevJoker = true;
        }
        myPts += cardPoints(c.rank);
      } else {
        opCnt++;
      }
    }
    totalMyCards += myCnt;
    totalOpCards += opCnt;
    if (opCnt > 0 && opDepth >= 3) {
      opRushingSquares.push(sq);
    }
    if (myCnt > 0 && !condemnedSq[sq]) {
      if (hasMyAce) {
        myAceSquares.push(sq);
      } else if (myCnt >= 2 && (myPts >= 20 || hasMyJoker && myPts >= 12)) {
        myPowerStacks.push({ sq, x, depth: myDepth, pts: myPts, hasJoker: hasMyJoker });
      } else if (myCnt === 1) {
        if (hasMyUnrevJoker) {
          hasLoneUnrevealedJoker = true;
        } else {
          unmergedSingleCourtCardsTotal++;
          if (myDepth === 0) {
            unmergedSingleCourtCardsOnBackRow++;
            backRowDecoyFile = x;
          }
        }
      }
    }
  }
  for (let i = 0; i < myPowerStacks.length; i++) {
    const st = myPowerStacks[i];
    if (st.depth >= 1 && st.depth <= 3) {
      if (st.hasJoker && st.pts >= 13) {
        bookScore += 4200;
      } else if (st.pts >= 24) {
        bookScore += 3900;
      } else if (st.pts >= 21) {
        bookScore += 2600;
      }
      if (st.x >= 2 && st.x <= 4) {
        bookScore += 950;
      }
    }
  }
  if (myPowerStacks.length >= 2) {
    bookScore += 3400;
    const dx = Math.abs(myPowerStacks[0].x - myPowerStacks[1].x);
    if (dx >= 2 && dx <= 4) {
      bookScore += 1400;
    }
  }
  if (myAceSquares.length === 2) {
    const ax0 = myAceSquares[0] / 7 | 0;
    const ay0 = myAceSquares[0] % 7;
    const ax1 = myAceSquares[1] / 7 | 0;
    const ay1 = myAceSquares[1] % 7;
    const fileSep = Math.abs(ax0 - ax1);
    if (fileSep >= 3) bookScore += 2100;
    else if (fileSep === 2) bookScore += 1400;
    else bookScore -= 2800;
    const d0 = myFaction === 0 ? ay0 : 6 - ay0;
    const d1 = myFaction === 0 ? ay1 : 6 - ay1;
    if (d0 <= 1) bookScore += 1100;
    if (d1 <= 1) bookScore += 1100;
  }
  for (let a = 0; a < myAceSquares.length; a++) {
    const aSq = myAceSquares[a];
    const ax = aSq / 7 | 0;
    const ay = aSq % 7;
    const aDepth = myFaction === 0 ? ay : 6 - ay;
    const aTile = postBoard[aSq];
    let aceArmored = false;
    let aceArmorPts = 0;
    for (let k = 0; k < aTile.length; k++) {
      if (aTile[k].owner === myFaction) {
        aceArmorPts += cardPoints(aTile[k].rank);
        if (aTile[k].rank !== 1) aceArmored = true;
      }
    }
    let hasColumnScreen = false;
    for (let s = 0; s < myPowerStacks.length; s++) {
      const st = myPowerStacks[s];
      if (st.depth >= aDepth + 1 && st.depth <= aDepth + 2 && Math.abs(st.x - ax) <= 1) {
        hasColumnScreen = true;
        break;
      }
    }
    if (aceArmored && aceArmorPts >= 12 && opRushingSquares.length > 0) {
      bookScore += 2200;
    } else if (aceArmored && opRushingSquares.length === 0 && turnNumber <= 4) {
      bookScore -= 1800;
    }
    if (hasColumnScreen) {
      bookScore += 2800;
    }
  }
  if (!isIntermediateStep) {
    if (hasLoneUnrevealedJoker) {
      bookScore -= 5800;
    }
    const preSpawnBackRowSingles = wasSpawn ? Math.max(0, unmergedSingleCourtCardsOnBackRow - 1) : unmergedSingleCourtCardsOnBackRow;
    if (preSpawnBackRowSingles === 1 && turnNumber <= 5 && backRowDecoyFile >= 0) {
      bookScore += 1650;
    } else if (preSpawnBackRowSingles >= 2) {
      bookScore -= (preSpawnBackRowSingles - 1) * 1450;
    }
    if (wasSpawn) {
      if (turnNumber <= 2 && myPowerStacks.length < 2) {
        bookScore -= 6500;
      } else if (preSpawnBackRowSingles >= 2 || unmergedSingleCourtCardsTotal >= 3) {
        bookScore -= 8500;
      } else if (turnNumber >= 3 && myPowerStacks.length >= 2 && unmergedSingleCourtCardsTotal <= 2) {
        const behindInReserves = myDrawAfter >= opDraw || totalMyCards < totalOpCards;
        bookScore += behindInReserves ? 5400 : 2200;
      }
    }
  }
  if (archetype === "BLITZ_RUSH" || archetype === "LONE_ASSASSIN_PROBE") {
    for (let r = 0; r < opRushingSquares.length; r++) {
      const rSq = opRushingSquares[r];
      const rx = rSq / 7 | 0;
      const ry = rSq % 7;
      let bestInterceptorDist = 99;
      for (let s = 0; s < myPowerStacks.length; s++) {
        const st = myPowerStacks[s];
        const sx = st.sq / 7 | 0;
        const sy = st.sq % 7;
        const d = Math.max(Math.abs(sx - rx), Math.abs(sy - ry));
        if (d < bestInterceptorDist) bestInterceptorDist = d;
      }
      if (bestInterceptorDist <= 2) {
        bookScore += (3 - bestInterceptorDist) * 2400;
      }
    }
    if (wasSpawn && opRushingSquares.length > 0 && turnNumber <= 4) {
      bookScore -= 3800;
    }
  } else if (archetype === "FLANK_OVERLOAD_LEFT" || archetype === "FLANK_OVERLOAD_RIGHT") {
    const overloadedLeft = archetype === "FLANK_OVERLOAD_LEFT";
    for (let s = 0; s < myPowerStacks.length; s++) {
      const st = myPowerStacks[s];
      const onWeakFlank = overloadedLeft ? st.x >= 4 : st.x <= 2;
      const onStrongFlank = overloadedLeft ? st.x <= 2 : st.x >= 4;
      if (onWeakFlank && st.depth >= 2) {
        bookScore += st.depth * 1150;
      }
      if (onStrongFlank && st.depth <= 2 && (st.hasJoker || st.pts >= 24)) {
        bookScore += 1800;
      }
    }
  } else if (archetype === "TURTLE_FORTRESS") {
    for (let s = 0; s < myPowerStacks.length; s++) {
      const st = myPowerStacks[s];
      if (st.depth >= 2 && st.depth <= 3 && st.x >= 2 && st.x <= 4) {
        bookScore += 1950;
      }
    }
  }
  if (!isIntermediateStep) {
    lastBookTelemetry.phaseMode = "OPENING_BOOK";
    lastBookTelemetry.opponentArchetype = archetype;
    lastBookTelemetry.endgamePattern = null;
    switch (archetype) {
      case "BLITZ_RUSH":
        lastBookTelemetry.activeBookName = "Counter-Book A: Anti-Blitz Interceptor";
        lastBookTelemetry.activeRuleSummary = "Armoring home Aces and converging 24+ pt / Joker stacks to crush early midline rush.";
        break;
      case "TURTLE_FORTRESS":
        lastBookTelemetry.activeBookName = "Counter-Book B: Siege & Midfield Domination";
        lastBookTelemetry.activeRuleSummary = "Seizing central files (c-e) and deploying reserve reinforcements to break passive fortress.";
        break;
      case "FLANK_OVERLOAD_LEFT":
      case "FLANK_OVERLOAD_RIGHT":
        lastBookTelemetry.activeBookName = "Counter-Book C: Asymmetric Wing Counter-Punch";
        lastBookTelemetry.activeRuleSummary = "Corking overloaded flank with heavy guard while launching rapid strike down weak opposite wing.";
        break;
      case "LONE_ASSASSIN_PROBE":
        lastBookTelemetry.activeBookName = "Counter-Book D: Anti-Assassin Stalker Trap";
        lastBookTelemetry.activeRuleSummary = "Screening court stacks against hidden Ace/Joker probe and preparing low-card/Joker trap.";
        break;
      default:
        lastBookTelemetry.activeBookName = "Grandmaster Book: Twin-Citadel & Spearhead";
        lastBookTelemetry.activeRuleSummary = "Merging starting court cards into dual 24+ pt stacks with screened flank Aces.";
        break;
    }
  }
  return bookScore;
}
function isEndgamePhase(myAcesCount, opAcesCount, myDraw, opDraw, totalBoardCards, turnNumber) {
  if (myAcesCount <= 1 || opAcesCount <= 1) return true;
  if (myDraw + opDraw <= 2) return true;
  if (totalBoardCards <= 12 && turnNumber >= 8) return true;
  if (turnNumber >= 18) return true;
  return false;
}
function evaluateEndgameBookRules(postBoard, myFaction, opBelief, myDrawAfter, opDraw, turnNumber, remainingMyAces, totalOpAcesRemaining, isIntermediateStep, condemnedSq) {
  const opFaction = 1 - myFaction;
  let totalBoardCards = 0;
  const myStacks = [];
  const opStacks = [];
  let opHasAnyJokerAlive = opBelief.unseenJoker;
  const maxCourt = opBelief.maxUnseenCourt || 13;
  const topSetupCourt = Math.round(opBelief.expectedSetupCourt || maxCourt);
  const secondCourt = Math.min(
    12,
    Math.round(opBelief.secondMaxUnseenCourt || opBelief.expectedUnseenCourt || 11)
  );
  for (let sq = 0; sq < 49; sq++) {
    const tile = postBoard[sq];
    if (!tile || tile.length === 0) continue;
    const x = sq / 7 | 0;
    const y = sq % 7;
    const myDepth = myFaction === 0 ? y : 6 - y;
    let myCnt = 0;
    let myPts = 0;
    let myHasAce = false;
    let myHasJoker = false;
    let opCnt = 0;
    let opUnrevCnt = 0;
    let opKnownPts = 0;
    let opRevAce = false;
    let opRevJoker = false;
    for (let k = 0; k < tile.length; k++) {
      const c = tile[k];
      if (c.owner === myFaction) {
        myCnt++;
        myPts += cardPoints(c.rank);
        if (c.rank === 1) myHasAce = true;
        else if (c.rank === 0) myHasJoker = true;
      } else {
        opCnt++;
        if (c.rank !== -1) {
          const pts = cardPoints(c.rank);
          opKnownPts += pts;
          if (c.rank === 1) opRevAce = true;
          else if (c.rank === 0) {
            opRevJoker = true;
            opHasAnyJokerAlive = true;
          }
        } else {
          opUnrevCnt++;
        }
      }
    }
    const sqAceProb = opRevAce ? 1 : opBelief.tileAceProb[sq];
    let opExpectedPts = opKnownPts;
    if (opUnrevCnt > 0) {
      if (!opRevAce && sqAceProb >= 0.65) {
        opExpectedPts += 1 + (opUnrevCnt >= 2 ? maxCourt : 0) + Math.max(0, opUnrevCnt - 2) * 11;
      } else {
        opExpectedPts += maxCourt + (opUnrevCnt >= 2 ? secondCourt : 0) + Math.max(0, opUnrevCnt - 2) * 11;
      }
    }
    totalBoardCards += myCnt + opCnt;
    if (myCnt > 0 && !condemnedSq[sq]) {
      myStacks.push({
        sq,
        x,
        y,
        depth: myDepth,
        cnt: myCnt,
        pts: myPts,
        hasAce: myHasAce,
        hasJoker: myHasJoker
      });
    }
    if (opCnt > 0) {
      opStacks.push({
        sq,
        x,
        y,
        cnt: opCnt,
        knownPts: opKnownPts,
        expectedPts: opExpectedPts,
        hasRevAce: opRevAce,
        hasRevJoker: opRevJoker,
        aceProb: sqAceProb,
        jokerProb: opRevJoker ? 1 : opBelief.tileJokerProb[sq]
      });
    }
  }
  const myAcesCount = remainingMyAces.length;
  if (!isEndgamePhase(
    myAcesCount,
    totalOpAcesRemaining,
    myDrawAfter,
    opDraw,
    totalBoardCards,
    turnNumber
  )) {
    let mgScore = 0;
    if (turnNumber >= 6) {
      let unmergedBackSingles = 0;
      const myPowerStacks = [];
      let totalMyCards = 0;
      let totalOpCards = 0;
      for (let m = 0; m < myStacks.length; m++) {
        const st = myStacks[m];
        totalMyCards += st.cnt;
        if (!st.hasAce) {
          if (st.cnt >= 2 && (st.pts >= 19 || st.hasJoker)) {
            myPowerStacks.push(st);
          } else if (st.cnt === 1 && st.depth <= 1 && !st.hasJoker) {
            unmergedBackSingles++;
          }
        }
      }
      for (let e = 0; e < opStacks.length; e++) {
        totalOpCards += opStacks[e].cnt;
      }
      if (!isIntermediateStep) {
        if (myDrawAfter > opDraw && myPowerStacks.length >= 2 && unmergedBackSingles <= 1) {
          mgScore -= (myDrawAfter - opDraw) * 1650;
        }
        if (totalMyCards < totalOpCards && myDrawAfter > 0 && unmergedBackSingles <= 1) {
          mgScore -= (totalOpCards - totalMyCards) * 1200;
        }
      }
      for (let i = 0; i < myPowerStacks.length; i++) {
        for (let j = i + 1; j < myPowerStacks.length; j++) {
          const d = Math.max(
            Math.abs(myPowerStacks[i].x - myPowerStacks[j].x),
            Math.abs(myPowerStacks[i].y - myPowerStacks[j].y)
          );
          if (d >= 1 && d <= 2) {
            mgScore += 1950;
          }
        }
      }
      for (let e = 0; e < opStacks.length; e++) {
        const opSt = opStacks[e];
        if (opSt.cnt < 2 && opSt.aceProb < 0.4) continue;
        let stagedAt1 = 0;
        let stagedWithin2 = 0;
        let stagedWithin3 = 0;
        let dominantPressAtD1 = false;
        let loneVulnerableAtD1 = false;
        for (let m = 0; m < myPowerStacks.length; m++) {
          const mySt = myPowerStacks[m];
          const d = Math.max(Math.abs(mySt.x - opSt.x), Math.abs(mySt.y - opSt.y));
          if (d === 1) stagedAt1++;
          if (d <= 2) stagedWithin2++;
          if (d <= 3) stagedWithin3++;
          if (d === 1) {
            const safeDominantAtD1 = !opSt.hasRevAce && opSt.aceProb < 0.22 && !opSt.hasRevJoker && opSt.jokerProb < 0.2 && (mySt.hasJoker || mySt.pts > opSt.expectedPts);
            if (safeDominantAtD1) {
              dominantPressAtD1 = true;
            } else if (opSt.cnt >= 2 && !mySt.hasJoker && mySt.cnt === 2 && (mySt.pts <= opSt.expectedPts || opSt.aceProb >= 0.35)) {
              loneVulnerableAtD1 = true;
            }
          }
        }
        if (stagedAt1 >= 1 && stagedWithin2 >= 2) {
          mgScore += 5400 + Math.round(3400 * opSt.aceProb);
        } else if (stagedWithin2 >= 2) {
          mgScore += 4200 + Math.round(2800 * opSt.aceProb);
        } else if (dominantPressAtD1) {
          mgScore += 2800;
        } else if (stagedWithin3 >= 2) {
          mgScore += 1800 + Math.round(1200 * opSt.aceProb);
        } else if (loneVulnerableAtD1 && !isIntermediateStep) {
          mgScore -= 3800;
        }
      }
    }
    if (!isIntermediateStep && turnNumber > 7) {
      lastBookTelemetry.phaseMode = "MIDDLEGAME";
      lastBookTelemetry.activeBookName = "Grandmaster Middlegame Siege & Tempo";
      lastBookTelemetry.activeRuleSummary = "Coordinating Twin-Stack d=2 Siege Pincers, Reserve Deployment Cadence & Multi-World PVS.";
      lastBookTelemetry.endgamePattern = null;
    }
    return mgScore;
  }
  let endgameScore = 0;
  let activePattern = "Reserve Exhaustion Siege";
  let activeSummary = "Mobilizing all court stacks and constricting enemy Ace escape lanes.";
  if (totalOpAcesRemaining === 1) {
    activePattern = "Last-Ace Hound & Mating Net";
    activeSummary = "Enemy is down to 1 Ace: constricting escape box and converging crossfire pincers.";
    for (let e = 0; e < opStacks.length; e++) {
      const opSt = opStacks[e];
      if (opSt.aceProb < 0.25) continue;
      const weight = opSt.hasRevAce ? 1 : opSt.aceProb;
      let pincerUnitsAt1 = 0;
      let pincerUnitsWithin2 = 0;
      let pincerUnitsWithin3 = 0;
      const huntingVectors = [];
      const opCenterDist = Math.max(Math.abs(opSt.x - 3), Math.abs(opSt.y - 3));
      for (let m = 0; m < myStacks.length; m++) {
        const mySt = myStacks[m];
        if (mySt.hasAce && myAcesCount === 1) continue;
        const canCrackTarget = mySt.hasAce && myAcesCount >= 2 || !opSt.hasRevJoker && mySt.pts > opSt.expectedPts || mySt.hasJoker && mySt.cnt >= 2 && !opSt.hasRevJoker && mySt.pts >= 13 || mySt.hasJoker && mySt.cnt === 1 && opSt.cnt === 1 && opSt.hasRevAce;
        if (!canCrackTarget && mySt.pts < 12) continue;
        const d = Math.max(Math.abs(mySt.x - opSt.x), Math.abs(mySt.y - opSt.y));
        if (d === 1) pincerUnitsAt1++;
        if (d <= 2) pincerUnitsWithin2++;
        if (d <= 3) pincerUnitsWithin3++;
        if (d >= 1 && d <= 4) {
          huntingVectors.push({ dx: mySt.x - opSt.x, dy: mySt.y - opSt.y, dist: d });
        }
        const myCenterDist = Math.max(Math.abs(mySt.x - 3), Math.abs(mySt.y - 3));
        if (d <= 3 && myCenterDist <= opCenterDist && opCenterDist >= 2) {
          endgameScore += Math.round((opCenterDist * 650 + (4 - d) * 450) * weight);
        }
        endgameScore += Math.round((10 - d) * 850 * weight);
      }
      if (huntingVectors.length >= 2) {
        let bestFlankScore = 0;
        for (let a = 0; a < huntingVectors.length; a++) {
          for (let b = a + 1; b < huntingVectors.length; b++) {
            const va = huntingVectors[a];
            const vb = huntingVectors[b];
            const dot = va.dx * vb.dx + va.dy * vb.dy;
            if (dot < 0) {
              bestFlankScore = Math.max(bestFlankScore, 5400);
            } else if (dot === 0 || va.dx * vb.dx <= 0 || va.dy * vb.dy <= 0) {
              bestFlankScore = Math.max(bestFlankScore, 3600);
            }
          }
        }
        endgameScore += Math.round(bestFlankScore * weight);
      }
      if (pincerUnitsAt1 >= 1 && pincerUnitsWithin2 >= 2) {
        endgameScore += Math.round(17200 * weight);
      } else if (pincerUnitsWithin2 >= 2) {
        endgameScore += Math.round(14500 * weight);
      } else if (pincerUnitsWithin3 >= 2) {
        endgameScore += Math.round(6800 * weight);
      }
      const isSquareSafeForOpAce = (sqIdx) => {
        const nTile = postBoard[sqIdx];
        if (nTile.length > 0 && nTile[0].owner === myFaction) return false;
        const nx = sqIdx / 7 | 0;
        const ny = sqIdx % 7;
        let topD1_0 = 0;
        let topD1_1 = 0;
        let topD2_0 = 0;
        for (let m = 0; m < myStacks.length; m++) {
          const mySt = myStacks[m];
          if (mySt.hasAce && myAcesCount === 1) continue;
          const dToEscape = Math.max(Math.abs(mySt.x - nx), Math.abs(mySt.y - ny));
          const maxFullStackReach = mySt.cnt === 1 ? 3 : 1;
          if (dToEscape <= maxFullStackReach) {
            if (mySt.hasAce && myAcesCount >= 2 || !opSt.hasRevJoker && mySt.pts > opSt.expectedPts) {
              return false;
            }
          }
          if (opSt.cnt === 1 && !opSt.hasRevJoker && dToEscape <= 3 && (mySt.pts >= 9 || mySt.hasJoker || mySt.hasAce && myAcesCount >= 2)) {
            return false;
          }
          if (!mySt.hasAce && dToEscape <= 2) {
            const topCardPts = mySt.cnt === 1 ? mySt.pts : Math.min(13, Math.ceil((mySt.pts - (mySt.hasJoker ? 1 : 0)) / Math.max(1, mySt.cnt - (mySt.hasJoker ? 1 : 0))));
            if (dToEscape === 1) {
              if (topCardPts >= topD1_0) {
                topD1_1 = topD1_0;
                topD1_0 = topCardPts;
              } else if (topCardPts > topD1_1) {
                topD1_1 = topCardPts;
              }
            } else if (dToEscape === 2 && topCardPts > topD2_0) {
              topD2_0 = topCardPts;
            }
          }
        }
        if (!opSt.hasRevJoker && topD1_0 > 0 && topD1_0 + Math.max(topD1_1, topD2_0) > opSt.expectedPts) {
          return false;
        }
        return true;
      };
      let safeEscapeSquares = 0;
      const step1SafeSqs = [];
      for (let dx = -1; dx <= 1; dx++) {
        const nx = opSt.x + dx;
        if (nx < 0 || nx >= 7) continue;
        for (let dy = -1; dy <= 1; dy++) {
          if (dx === 0 && dy === 0) continue;
          const ny = opSt.y + dy;
          if (ny < 0 || ny >= 7) continue;
          const nSq = nx * 7 + ny;
          if (isSquareSafeForOpAce(nSq)) {
            safeEscapeSquares++;
            step1SafeSqs.push(nSq);
          }
        }
      }
      if (!isIntermediateStep) {
        const visitedEsc = new Uint8Array(49);
        const escQueue = new Int32Array(49);
        const escDepth = new Uint8Array(49);
        let qHead = 0;
        let qTail = 0;
        visitedEsc[opSt.sq] = 1;
        let minEscX = opSt.x;
        let maxEscX = opSt.x;
        let minEscY = opSt.y;
        let maxEscY = opSt.y;
        for (let s = 0; s < step1SafeSqs.length; s++) {
          const sq1 = step1SafeSqs[s];
          visitedEsc[sq1] = 1;
          escQueue[qTail] = sq1;
          escDepth[qTail] = 1;
          qTail++;
          const sx = sq1 / 7 | 0;
          const sy = sq1 % 7;
          if (sx < minEscX) minEscX = sx;
          if (sx > maxEscX) maxEscX = sx;
          if (sy < minEscY) minEscY = sy;
          if (sy > maxEscY) maxEscY = sy;
        }
        const maxStepsForOpAce = opSt.cnt === 1 ? 3 : 2;
        while (qHead < qTail) {
          const curSq = escQueue[qHead];
          const curD = escDepth[qHead];
          qHead++;
          if (curD >= maxStepsForOpAce) continue;
          const cx = curSq / 7 | 0;
          const cy = curSq % 7;
          for (let dx = -1; dx <= 1; dx++) {
            const nx = cx + dx;
            if (nx < 0 || nx >= 7) continue;
            for (let dy = -1; dy <= 1; dy++) {
              if (dx === 0 && dy === 0) continue;
              const ny = cy + dy;
              if (ny < 0 || ny >= 7) continue;
              const nSq = nx * 7 + ny;
              if (visitedEsc[nSq]) continue;
              if (!isSquareSafeForOpAce(nSq)) continue;
              visitedEsc[nSq] = 1;
              escQueue[qTail] = nSq;
              escDepth[qTail] = curD + 1;
              qTail++;
              if (nx < minEscX) minEscX = nx;
              if (nx > maxEscX) maxEscX = nx;
              if (ny < minEscY) minEscY = ny;
              if (ny > maxEscY) maxEscY = ny;
            }
          }
        }
        const escapeComponentSize = qTail;
        const escapeBoxArea = (maxEscX - minEscX + 1) * (maxEscY - minEscY + 1);
        const componentConstriction = Math.max(0, 20 - escapeComponentSize);
        const boxConstriction = Math.max(0, 25 - escapeBoxArea);
        endgameScore += Math.round((componentConstriction * 480 + boxConstriction * 240) * weight);
      }
      const constrictedSquares = Math.max(0, 8 - safeEscapeSquares);
      endgameScore += Math.round(constrictedSquares * 1350 * weight);
      if (safeEscapeSquares === 0) {
        endgameScore += Math.round(18e3 * weight);
      }
    }
  }
  if (totalOpAcesRemaining >= 1) {
    for (let a = 0; a < remainingMyAces.length; a++) {
      const aSq = remainingMyAces[a];
      const aTile = postBoard[aSq];
      if (aTile.some((c) => c.owner === myFaction && c.rank === 0)) {
        endgameScore -= myAcesCount === 1 ? 145e3 : 85e3;
      }
    }
  }
  if (myAcesCount === 1) {
    const myLastAceSq = remainingMyAces[0];
    const ax = myLastAceSq / 7 | 0;
    const ay = myLastAceSq % 7;
    const aTile = postBoard[myLastAceSq];
    let hasJokerOnLastAce = false;
    let lastAcePts = 0;
    let lastAceCnt = 0;
    for (let k = 0; k < aTile.length; k++) {
      if (aTile[k].owner === myFaction) {
        lastAceCnt++;
        lastAcePts += cardPoints(aTile[k].rank);
        if (aTile[k].rank === 0) hasJokerOnLastAce = true;
      }
    }
    if (hasJokerOnLastAce && totalOpAcesRemaining >= 1) {
      endgameScore -= 95e3;
    } else if (!hasJokerOnLastAce && lastAceCnt === 2 && lastAcePts >= 10) {
      endgameScore += lastAcePts >= 13 ? 7500 : 5500;
    } else if (lastAceCnt === 1) {
      endgameScore -= 11500;
    }
    for (let e = 0; e < opStacks.length; e++) {
      const opSt = opStacks[e];
      const dToEnemy = Math.max(Math.abs(opSt.x - ax), Math.abs(opSt.y - ay));
      if (dToEnemy === 1 && (opSt.cnt >= 2 || opSt.hasRevJoker || opSt.aceProb >= 0.35)) {
        endgameScore -= 75e3;
      } else if (dToEnemy === 2 && (opSt.hasRevJoker || opSt.aceProb >= 0.35)) {
        endgameScore -= 24e3;
      } else if (dToEnemy >= 3 && (opSt.hasRevJoker || opSt.aceProb >= 0.35)) {
        endgameScore += Math.min(4, dToEnemy) * 6500;
      }
    }
    for (let m = 0; m < myStacks.length; m++) {
      const st = myStacks[m];
      if (st.sq === myLastAceSq) continue;
      const d = Math.max(Math.abs(st.x - ax), Math.abs(st.y - ay));
      if (d >= 1 && d <= 2) {
        if (st.hasJoker) {
          endgameScore += d === 1 ? 8500 : 4800;
          for (let e = 0; e < opStacks.length; e++) {
            const opSt = opStacks[e];
            if (opSt.hasRevJoker || opSt.aceProb >= 0.25) {
              const dJkrToEnemy = Math.max(Math.abs(st.x - opSt.x), Math.abs(st.y - opSt.y));
              const dAceToEnemy = Math.max(Math.abs(ax - opSt.x), Math.abs(ay - opSt.y));
              if (dJkrToEnemy < dAceToEnemy && d + dJkrToEnemy === dAceToEnemy) {
                endgameScore += 14500;
              } else if (dJkrToEnemy < dAceToEnemy && dJkrToEnemy <= 2) {
                endgameScore += 9500;
              }
            }
          }
        } else if (d === 1 && st.pts >= 12 && lastAceCnt === 1) {
          endgameScore += 3200;
        }
      }
    }
    if ((ax === 0 || ax === 6) && (ay === 0 || ay === 6)) {
      endgameScore -= 3600;
    }
    if (totalOpAcesRemaining >= 2) {
      activePattern = "Last-Ace Fortress & Counter-Strike";
      activeSummary = "Protecting our sole remaining Ace with Court armor and adjacent Joker screen.";
    }
  }
  if (myAcesCount === 2) {
    if (totalOpAcesRemaining === 1) {
      activePattern = "2-Aces vs 1-Ace Liquidation Tablebase";
      activeSummary = "Converging court stacks and hunter Ace to force a winning liquidation.";
    }
    let bestHunterBonus = 0;
    for (let a = 0; a < remainingMyAces.length; a++) {
      const aSq = remainingMyAces[a];
      const aTile = postBoard[aSq];
      const myCntOnAce = aTile.filter((c) => c.owner === myFaction).length;
      if (myCntOnAce > 1) continue;
      const ax = aSq / 7 | 0;
      const ay = aSq % 7;
      for (let e = 0; e < opStacks.length; e++) {
        const opSt = opStacks[e];
        const isJokerPhalanxTarget = opSt.hasRevJoker && opSt.cnt >= 2;
        if (!isJokerPhalanxTarget) continue;
        const d = Math.max(Math.abs(ax - opSt.x), Math.abs(ay - opSt.y));
        if (d <= 4) {
          const weight = Math.max(0.85, opSt.aceProb);
          const b = Math.round((6 - d) * 3200 * weight);
          if (b > bestHunterBonus) bestHunterBonus = b;
        }
      }
    }
    endgameScore += bestHunterBonus;
  }
  for (let e = 0; e < opStacks.length; e++) {
    const opSt = opStacks[e];
    if (opSt.cnt >= 2 && opSt.aceProb >= 0.4) {
      let breakersAt1 = 0;
      let convergingBreakers = 0;
      for (let m = 0; m < myStacks.length; m++) {
        const mySt = myStacks[m];
        if (mySt.hasAce && myAcesCount === 1) continue;
        const d = Math.max(Math.abs(mySt.x - opSt.x), Math.abs(mySt.y - opSt.y));
        if (d <= 2 && (mySt.cnt >= 2 || mySt.pts >= 12 || mySt.hasAce && myAcesCount >= 2)) {
          if (d === 1) breakersAt1++;
          convergingBreakers++;
          if (mySt.cnt === 3 && mySt.pts >= 31 && !opSt.hasRevJoker) {
            endgameScore += Math.round(5800 * opSt.aceProb);
          }
        }
      }
      if (breakersAt1 >= 1 && convergingBreakers >= 2) {
        endgameScore += Math.round(8600 * opSt.aceProb);
      } else if (convergingBreakers >= 2) {
        endgameScore += Math.round(6400 * opSt.aceProb);
      }
    }
  }
  for (let m = 0; m < myStacks.length; m++) {
    const st = myStacks[m];
    if (st.hasAce) continue;
    if (st.hasJoker && st.cnt >= 2 && st.pts >= 13 && !opHasAnyJokerAlive) {
      endgameScore += 8200;
      activePattern = "Immortal Joker-Phalanx Bulldozer";
      activeSummary = "Enemy Joker eliminated: marching invincible Joker+Court phalanx into enemy citadel.";
      for (let e = 0; e < opStacks.length; e++) {
        const opSt = opStacks[e];
        const d = Math.max(Math.abs(st.x - opSt.x), Math.abs(st.y - opSt.y));
        endgameScore += Math.round((8 - d) * 650 * (0.4 + opSt.aceProb));
      }
    }
    if (st.hasJoker && st.cnt === 1) {
      for (let e = 0; e < opStacks.length; e++) {
        const opSt = opStacks[e];
        if (opSt.cnt === 1 && opSt.aceProb >= 0.55) {
          const d = Math.max(Math.abs(st.x - opSt.x), Math.abs(st.y - opSt.y));
          if (d <= 3) {
            endgameScore += Math.round((5 - d) * 3200 * opSt.aceProb);
          }
        }
      }
    }
  }
  if (!isIntermediateStep) {
    for (let e = 0; e < opStacks.length; e++) {
      const opSt = opStacks[e];
      if (opSt.aceProb < 0.48) continue;
      let totalLegalEscapes = 0;
      let deniedEscapes = 0;
      for (let dx = -1; dx <= 1; dx++) {
        const nx = opSt.x + dx;
        if (nx < 0 || nx >= 7) continue;
        for (let dy = -1; dy <= 1; dy++) {
          if (dx === 0 && dy === 0) continue;
          const ny = opSt.y + dy;
          if (ny < 0 || ny >= 7) continue;
          totalLegalEscapes++;
          const nSq = nx * 7 + ny;
          const nTile = postBoard[nSq];
          if (nTile.length > 0 && nTile[0].owner === myFaction) {
            deniedEscapes++;
            continue;
          }
          let deniedSingle = false;
          let topD1_0 = 0;
          let topD1_1 = 0;
          let topD2_0 = 0;
          for (let m = 0; m < myStacks.length; m++) {
            const mySt = myStacks[m];
            if (mySt.hasAce && myAcesCount === 1) continue;
            const dEsc = Math.max(Math.abs(mySt.x - nx), Math.abs(mySt.y - ny));
            const reach = mySt.cnt === 1 ? 3 : 1;
            if (dEsc <= reach && (mySt.pts > opSt.expectedPts || mySt.hasAce && myAcesCount >= 2) || opSt.cnt === 1 && !opSt.hasRevJoker && dEsc <= 3 && (mySt.pts >= 9 || mySt.hasJoker)) {
              deniedSingle = true;
              break;
            }
            if (!mySt.hasAce && dEsc <= 2) {
              const topCardPts = mySt.cnt === 1 ? mySt.pts : Math.min(
                13,
                Math.ceil((mySt.pts - (mySt.hasJoker ? 1 : 0)) / Math.max(1, mySt.cnt - (mySt.hasJoker ? 1 : 0)))
              );
              if (dEsc === 1) {
                if (topCardPts >= topD1_0) {
                  topD1_1 = topD1_0;
                  topD1_0 = topCardPts;
                } else if (topCardPts > topD1_1) {
                  topD1_1 = topCardPts;
                }
              } else if (dEsc === 2 && topCardPts > topD2_0) {
                topD2_0 = topCardPts;
              }
            }
          }
          if (deniedSingle || !opSt.hasRevJoker && topD1_0 > 0 && topD1_0 + Math.max(topD1_1, topD2_0) > opSt.expectedPts) {
            deniedEscapes++;
          }
        }
      }
      if (totalLegalEscapes > 0 && deniedEscapes >= totalLegalEscapes - 1) {
        endgameScore += Math.round((deniedEscapes === totalLegalEscapes ? 12500 : 6200) * opSt.aceProb);
      }
    }
  }
  if (myDrawAfter === 0) {
    for (let m = 0; m < myStacks.length; m++) {
      const st = myStacks[m];
      if (st.hasAce) continue;
      let minDistToEnemy = 99;
      for (let e = 0; e < opStacks.length; e++) {
        const d = Math.max(Math.abs(st.x - opStacks[e].x), Math.abs(st.y - opStacks[e].y));
        if (d < minDistToEnemy) minDistToEnemy = d;
      }
      let minDistToFriendlyAce = 99;
      for (let a = 0; a < remainingMyAces.length; a++) {
        const ax = remainingMyAces[a] / 7 | 0;
        const ay = remainingMyAces[a] % 7;
        const d = Math.max(Math.abs(st.x - ax), Math.abs(st.y - ay));
        if (d < minDistToFriendlyAce) minDistToFriendlyAce = d;
      }
      if (st.cnt === 1 && st.depth <= 1 && minDistToEnemy >= 4 && minDistToFriendlyAce >= 2) {
        endgameScore -= (minDistToEnemy - 2) * 1450;
      }
      if (st.cnt >= 2 || st.pts >= 12) {
        endgameScore += Math.max(0, 7 - minDistToEnemy) * 620;
      }
    }
  }
  if (!isIntermediateStep) {
    for (let m = 0; m < myStacks.length; m++) {
      const mySt = myStacks[m];
      if (mySt.hasAce || mySt.cnt < 2) continue;
      for (let e = 0; e < opStacks.length; e++) {
        const opSt = opStacks[e];
        if (opSt.cnt < 2) continue;
        const d = Math.max(Math.abs(mySt.x - opSt.x), Math.abs(mySt.y - opSt.y));
        const isSafeDominantPressAtD1 = !opSt.hasRevAce && opSt.aceProb < 0.18 && (mySt.hasJoker && !opSt.hasRevJoker || mySt.pts > opSt.expectedPts && !opSt.hasRevJoker && opSt.jokerProb < 0.18);
        if (d === 1 && isSafeDominantPressAtD1) {
          endgameScore += 4400;
        } else if (d === 2) {
          if (mySt.pts > opSt.expectedPts || mySt.hasJoker && !opSt.hasRevJoker) {
            endgameScore += 2900;
          } else {
            endgameScore += 1400;
          }
        }
      }
    }
    lastBookTelemetry.phaseMode = "ENDGAME_TABLEBASE";
    lastBookTelemetry.activeBookName = `Endgame Book: ${activePattern}`;
    lastBookTelemetry.activeRuleSummary = activeSummary;
    lastBookTelemetry.endgamePattern = activePattern;
  }
  return endgameScore;
}

// ts_bridge/engine/smartEngine.ts
var engineBookConfig = {
  enableOpeningBook: true,
  enableEndgameBook: true
};
function parseCardRank(name, explicitRank) {
  if (typeof explicitRank === "number") return explicitRank;
  if (!name) return -1;
  if (name.startsWith("Jkr")) return 0;
  if (name.startsWith("A")) return 1;
  if (name.startsWith("K")) return 13;
  if (name.startsWith("Q")) return 12;
  if (name.startsWith("J")) return 11;
  if (name.startsWith("10")) return 10;
  if (name.startsWith("9")) return 9;
  return -1;
}
function rankPoints(rank) {
  if (rank === 0 || rank === 1) return 1;
  if (rank >= 9 && rank <= 13) return rank;
  return 11;
}
function resolveCombat(attackerCards, defenderCards) {
  if (attackerCards.length === 0 || defenderCards.length === 0) {
    return {
      occurred: false,
      attackerDies: false,
      defenderDies: false,
      attackerLostAces: 0,
      defenderLostAces: 0
    };
  }
  let attAces = 0;
  let defAces = 0;
  let defJokers = 0;
  let attTotal = 0;
  let defTotal = 0;
  for (let i = 0; i < attackerCards.length; i++) {
    const r = parseCardRank(attackerCards[i].name, attackerCards[i].rank);
    if (r === 1) attAces++;
    attTotal += rankPoints(r);
  }
  for (let i = 0; i < defenderCards.length; i++) {
    const r = parseCardRank(defenderCards[i].name, defenderCards[i].rank);
    if (r === 1) defAces++;
    else if (r === 0) defJokers++;
    defTotal += rankPoints(r);
  }
  if (attAces >= 2 && defJokers >= 1) {
    return {
      occurred: true,
      attackerDies: false,
      defenderDies: true,
      attackerLostAces: 0,
      defenderLostAces: defAces
    };
  }
  if (attAces === 1 && defJokers >= 1) {
    return {
      occurred: true,
      attackerDies: true,
      defenderDies: true,
      attackerLostAces: 1,
      defenderLostAces: defAces
    };
  }
  if (attAces >= 1 && defJokers === 0) {
    return {
      occurred: true,
      attackerDies: false,
      defenderDies: true,
      attackerLostAces: 0,
      defenderLostAces: defAces
    };
  }
  if (attAces === 0 && defJokers >= 1) {
    return {
      occurred: true,
      attackerDies: true,
      defenderDies: false,
      attackerLostAces: 0,
      defenderLostAces: 0
    };
  }
  if (attTotal > defTotal) {
    return {
      occurred: true,
      attackerDies: false,
      defenderDies: true,
      attackerLostAces: 0,
      defenderLostAces: defAces
    };
  } else if (defTotal > attTotal) {
    return {
      occurred: true,
      attackerDies: true,
      defenderDies: false,
      attackerLostAces: attAces,
      defenderLostAces: 0
    };
  } else {
    return {
      occurred: true,
      attackerDies: true,
      defenderDies: true,
      attackerLostAces: attAces,
      defenderLostAces: defAces
    };
  }
}
var PersistentBeliefTracker = class {
  constructor() {
    this.lastTurn = -1;
    this.deadCards = [[], []];
    this.seenCombatSignatures = /* @__PURE__ */ new Set();
    this.canBeAceCount = [new Int32Array(49), new Int32Array(49)];
    this.setupMass = [new Float32Array(49), new Float32Array(49)];
    this.stationaryBackRowTurns = [new Int32Array(49), new Int32Array(49)];
    this.jokerSuspectScore = [new Float32Array(49), new Float32Array(49)];
    this.aceBodyguardScore = [new Float32Array(49), new Float32Array(49)];
    this.aceVanguardDiscount = [new Float32Array(49), new Float32Array(49)];
    this.missedKillAceDiscount = [new Float32Array(49), new Float32Array(49)];
    this.prevCounts = [new Int32Array(49), new Int32Array(49)];
    this.prevDraw = [6, 6];
    this.processedLogLen = 0;
    this.recentBoardHashes = [];
    this.startOfTurnMyHash = 0;
    this.plannedTurnQueue = [];
    this.plannedTurnNumber = -1;
    this.plannedTurnFaction = -1;
    this.prevStepTurn = -1;
    this.prevStepFaction = -1;
    this.prevStepFromIdx = -1;
    this.prevStepToIdx = -1;
  }
  reset() {
    this.lastTurn = -1;
    this.deadCards = [[], []];
    this.seenCombatSignatures.clear();
    this.canBeAceCount = [new Int32Array(49), new Int32Array(49)];
    this.setupMass = [new Float32Array(49), new Float32Array(49)];
    this.stationaryBackRowTurns = [new Int32Array(49), new Int32Array(49)];
    this.jokerSuspectScore = [new Float32Array(49), new Float32Array(49)];
    this.aceBodyguardScore = [new Float32Array(49), new Float32Array(49)];
    this.aceVanguardDiscount = [new Float32Array(49), new Float32Array(49)];
    this.missedKillAceDiscount = [new Float32Array(49), new Float32Array(49)];
    this.prevCounts = [new Int32Array(49), new Int32Array(49)];
    this.prevDraw = [6, 6];
    this.processedLogLen = 0;
    this.recentBoardHashes = [];
    clearTranspositionTable();
    this.startOfTurnMyHash = 0;
    this.plannedTurnQueue = [];
    this.plannedTurnNumber = -1;
    this.plannedTurnFaction = -1;
    this.prevStepTurn = -1;
    this.prevStepFaction = -1;
    this.prevStepFromIdx = -1;
    this.prevStepToIdx = -1;
  }
  initSetupBeliefs(state) {
    for (let p = 0; p < 2; p++) {
      for (let i = 0; i < 49; i++) {
        const x = i / 7 | 0;
        const y = i % 7;
        const depth = p === 0 ? y : 6 - y;
        const cnt = (state.board[i] || []).filter((c) => c.owner === p).length;
        this.prevCounts[p][i] = cnt;
        if (cnt > 0) {
          this.canBeAceCount[p][i] = depth <= 2 ? cnt : 0;
          this.setupMass[p][i] = depth <= 2 ? cnt : 0;
          if (depth === 0) {
            this.stationaryBackRowTurns[p][i] = 1;
          }
          if (depth === 2) {
            this.jokerSuspectScore[p][i] = x === 3 ? 6 : x >= 2 && x <= 4 ? 3.5 : 2;
          } else if (depth === 1 && x === 3) {
            this.jokerSuspectScore[p][i] = 3;
          }
        }
      }
    }
    this.prevDraw = [state.draw[0], state.draw[1]];
  }
  applyPublicLogEvents(log, state) {
    this.canBeAceCount = [new Int32Array(49), new Int32Array(49)];
    this.setupMass = [new Float32Array(49), new Float32Array(49)];
    this.stationaryBackRowTurns = [new Int32Array(49), new Int32Array(49)];
    this.jokerSuspectScore = [new Float32Array(49), new Float32Array(49)];
    this.aceBodyguardScore = [new Float32Array(49), new Float32Array(49)];
    this.aceVanguardDiscount = [new Float32Array(49), new Float32Array(49)];
    this.missedKillAceDiscount = [new Float32Array(49), new Float32Array(49)];
    const logCounts = [new Int32Array(49), new Int32Array(49)];
    const maxStackReached = [new Int32Array(49), new Int32Array(49)];
    const splitSiblings = [
      Array.from({ length: 49 }, () => []),
      Array.from({ length: 49 }, () => [])
    ];
    let turnsElapsed = 0;
    let lastMover = -1;
    const attackedSquaresLastTurn = [/* @__PURE__ */ new Set(), /* @__PURE__ */ new Set()];
    for (let idxLog = 0; idxLog < log.length; idxLog++) {
      const ev = log[idxLog];
      if (ev.ev === "setup_done" && Array.isArray(ev.squares)) {
        for (const s of ev.squares) {
          const idx = s.x * 7 + s.y;
          const p = s.owner & 1;
          const depth = p === 0 ? s.y : 6 - s.y;
          logCounts[p][idx]++;
          if (logCounts[p][idx] > maxStackReached[p][idx]) {
            maxStackReached[p][idx] = logCounts[p][idx];
          }
          this.canBeAceCount[p][idx]++;
          this.setupMass[p][idx] += 1;
          if (depth === 0) this.stationaryBackRowTurns[p][idx] = 1;
          if (depth === 2) {
            this.jokerSuspectScore[p][idx] = s.x === 3 ? 6 : s.x >= 2 && s.x <= 4 ? 3.5 : 2;
          } else if (depth === 1 && s.x === 3) {
            this.jokerSuspectScore[p][idx] = 3;
          }
        }
      } else if (ev.ev === "act" && typeof ev.mover === "number") {
        const p = ev.mover & 1;
        if (lastMover !== -1 && lastMover !== p) {
          const backY = lastMover === 0 ? 0 : 6;
          for (let bx = 0; bx < 7; bx++) {
            const bIdx = bx * 7 + backY;
            if (logCounts[lastMover][bIdx] > 0 && this.stationaryBackRowTurns[lastMover][bIdx] > 0) {
              this.stationaryBackRowTurns[lastMover][bIdx] = Math.min(
                12,
                this.stationaryBackRowTurns[lastMover][bIdx] + 1
              );
            }
          }
          attackedSquaresLastTurn[p].clear();
        }
        lastMover = p;
        if (ev.spawn && ev.to) {
          const toIdx = ev.to[0] * 7 + ev.to[1];
          logCounts[p][toIdx]++;
          turnsElapsed++;
        } else if (ev.from && ev.to) {
          const fromIdx = ev.from[0] * 7 + ev.from[1];
          const toIdx = ev.to[0] * 7 + ev.to[1];
          const fromDepth = p === 0 ? ev.from[1] : 6 - ev.from[1];
          const toDepth = p === 0 ? ev.to[1] : 6 - ev.to[1];
          if (logCounts[p][fromIdx] <= 0 && fromDepth <= 2) {
            logCounts[p][fromIdx] = 1;
            this.canBeAceCount[p][fromIdx] = 1;
            this.setupMass[p][fromIdx] = 1;
          }
          const fromCnt = Math.max(1, logCounts[p][fromIdx]);
          const toCntBefore = logCounts[p][toIdx];
          const fromMass = this.setupMass[p][fromIdx];
          let movedMass = fromMass / fromCnt;
          let isBackRowAnchorPeel = false;
          if (fromCnt >= 2 && fromMass > 0) {
            if (fromDepth === 0 && toDepth > 0) {
              movedMass = Math.min(fromMass, fromMass * 0.28);
              this.aceBodyguardScore[p][fromIdx] = Math.min(6, this.aceBodyguardScore[p][fromIdx] + 1.6);
              isBackRowAnchorPeel = true;
            } else if (toDepth === 0 && fromDepth >= 1) {
              movedMass = Math.min(fromMass, Math.max(0.75, fromMass * 0.75));
              this.stationaryBackRowTurns[p][toIdx] = Math.max(
                this.stationaryBackRowTurns[p][toIdx],
                this.stationaryBackRowTurns[p][fromIdx] + 2
              );
              this.stationaryBackRowTurns[p][fromIdx] = 0;
              this.aceBodyguardScore[p][toIdx] = Math.max(
                this.aceBodyguardScore[p][toIdx],
                this.aceBodyguardScore[p][fromIdx] + 1.5
              );
              this.aceBodyguardScore[p][fromIdx] *= 0.15;
            } else if (toDepth === 0 && toCntBefore === 0) {
              movedMass = Math.min(fromMass, fromMass * 0.72);
              this.stationaryBackRowTurns[p][toIdx] = Math.max(
                this.stationaryBackRowTurns[p][toIdx],
                this.stationaryBackRowTurns[p][fromIdx]
              );
              this.stationaryBackRowTurns[p][fromIdx] = Math.round(
                this.stationaryBackRowTurns[p][fromIdx] * 0.25
              );
              this.aceBodyguardScore[p][toIdx] = Math.max(
                this.aceBodyguardScore[p][toIdx],
                this.aceBodyguardScore[p][fromIdx] * 0.85
              );
              this.aceBodyguardScore[p][fromIdx] *= 0.25;
            }
          }
          this.setupMass[p][fromIdx] = Math.max(0, fromMass - movedMass);
          this.setupMass[p][toIdx] += movedMass;
          if (fromCnt === 1) {
            const movedLinks = splitSiblings[p][fromIdx];
            if (movedLinks.length > 0) {
              for (let l = 0; l < movedLinks.length; l++) {
                const peerSq = movedLinks[l].peerSq;
                const peerLinks = splitSiblings[p][peerSq];
                for (let pl = 0; pl < peerLinks.length; pl++) {
                  if (peerLinks[pl].peerSq === fromIdx) {
                    peerLinks[pl].peerSq = toIdx;
                  }
                }
                if (peerSq !== toIdx) {
                  splitSiblings[p][toIdx].push(movedLinks[l]);
                }
              }
              splitSiblings[p][fromIdx] = [];
            }
          } else if (fromCnt >= 2 && fromIdx !== toIdx) {
            const hadJokerSuspect = this.jokerSuspectScore[p][fromIdx] >= 3;
            splitSiblings[p][fromIdx].push({
              peerSq: toIdx,
              transferredMass: movedMass,
              hadJokerSuspect
            });
            splitSiblings[p][toIdx].push({
              peerSq: fromIdx,
              transferredMass: Math.max(0, fromMass - movedMass),
              hadJokerSuspect
            });
          }
          if (toCntBefore >= 1 && this.canBeAceCount[p][toIdx] > 0 && (toDepth === 0 || toDepth === 1 && fromDepth === 0 && movedMass >= 0.45)) {
            this.aceBodyguardScore[p][toIdx] = Math.min(6, this.aceBodyguardScore[p][toIdx] + 2.2);
          }
          if (fromCnt === 1 && toCntBefore === 0 && toDepth >= 3 && idxLog <= 14) {
            this.aceVanguardDiscount[p][toIdx] = 0.52;
          }
          if (this.canBeAceCount[p][fromIdx] > 0) {
            this.canBeAceCount[p][toIdx] = Math.min(
              toCntBefore + 1,
              this.canBeAceCount[p][toIdx] + 1
            );
            if (fromCnt - 1 < this.canBeAceCount[p][fromIdx]) {
              this.canBeAceCount[p][fromIdx] = Math.max(0, fromCnt - 1);
            }
          }
          if (this.jokerSuspectScore[p][fromIdx] > 0) {
            this.jokerSuspectScore[p][toIdx] = Math.max(
              this.jokerSuspectScore[p][toIdx],
              this.jokerSuspectScore[p][fromIdx] * 0.9
            );
          }
          if (fromCnt === 1) {
            this.stationaryBackRowTurns[p][toIdx] = toDepth === 0 ? Math.max(
              this.stationaryBackRowTurns[p][toIdx],
              this.stationaryBackRowTurns[p][fromIdx]
            ) : Math.max(
              this.stationaryBackRowTurns[p][toIdx],
              Math.round(this.stationaryBackRowTurns[p][fromIdx] * 0.75)
            );
            this.stationaryBackRowTurns[p][fromIdx] = 0;
            this.aceBodyguardScore[p][toIdx] = toDepth <= 1 ? Math.max(
              this.aceBodyguardScore[p][toIdx],
              this.aceBodyguardScore[p][fromIdx] * (toDepth === 0 ? 1 : 0.6)
            ) : 0;
            this.aceBodyguardScore[p][fromIdx] = 0;
          } else if (!isBackRowAnchorPeel && toCntBefore >= 1 && movedMass > 0 && toDepth === 0) {
            this.stationaryBackRowTurns[p][toIdx] = Math.max(
              this.stationaryBackRowTurns[p][toIdx],
              this.stationaryBackRowTurns[p][fromIdx]
            );
            this.aceBodyguardScore[p][toIdx] = Math.max(
              this.aceBodyguardScore[p][toIdx],
              this.aceBodyguardScore[p][fromIdx] * 0.85
            );
          }
          logCounts[p][fromIdx] = Math.max(0, logCounts[p][fromIdx] - 1);
          logCounts[p][toIdx]++;
          if (logCounts[p][toIdx] > maxStackReached[p][toIdx]) {
            maxStackReached[p][toIdx] = logCounts[p][toIdx];
          }
          if (logCounts[p][toIdx] >= 3 && toDepth >= 2) {
            this.jokerSuspectScore[p][toIdx] = Math.max(this.jokerSuspectScore[p][toIdx], 7);
            this.aceBodyguardScore[p][toIdx] *= 0.35;
          } else if (logCounts[p][toIdx] === 2 && toDepth >= 2 && ev.to[0] >= 2 && ev.to[0] <= 4) {
            this.jokerSuspectScore[p][toIdx] = Math.max(this.jokerSuspectScore[p][toIdx], 4.2);
          } else if (logCounts[p][toIdx] === 1 && toDepth >= 4) {
            this.jokerSuspectScore[p][toIdx] = Math.max(this.jokerSuspectScore[p][toIdx], 6.2);
          }
        }
        if (Array.isArray(ev.combat)) {
          for (const c of ev.combat) {
            if (!c.at) continue;
            const atIdx = c.at[0] * 7 + c.at[1];
            const att = c.attacker & 1;
            const def = 1 - att;
            attackedSquaresLastTurn[att].add(atIdx);
            const backpropSideReveal = (side, revNames) => {
              if (!Array.isArray(revNames) || revNames.length === 0) return;
              const links = splitSiblings[side][atIdx];
              if (!links || links.length === 0) return;
              let revHasAce = false;
              let revHasJoker = false;
              for (let rIdx = 0; rIdx < revNames.length; rIdx++) {
                const rk = parseCardRank(revNames[rIdx]);
                if (rk === 1) revHasAce = true;
                else if (rk === 0) revHasJoker = true;
              }
              for (let l = 0; l < links.length; l++) {
                const link = links[l];
                const peerSq = link.peerSq;
                if (peerSq === atIdx || logCounts[side][peerSq] <= 0) continue;
                if (!revHasAce) {
                  this.setupMass[side][peerSq] = Math.min(
                    logCounts[side][peerSq],
                    this.setupMass[side][peerSq] + Math.max(0.35, link.transferredMass)
                  );
                  this.canBeAceCount[side][peerSq] = Math.min(
                    logCounts[side][peerSq],
                    Math.max(1, this.canBeAceCount[side][peerSq] + 1)
                  );
                  const peerY = peerSq % 7;
                  const peerDepth = side === 0 ? peerY : 6 - peerY;
                  if (peerDepth <= 1) {
                    this.aceBodyguardScore[side][peerSq] = Math.min(
                      6,
                      this.aceBodyguardScore[side][peerSq] + 1.65
                    );
                  }
                } else if (logCounts[side][peerSq] === 1) {
                  this.aceBodyguardScore[side][peerSq] *= 0.25;
                }
                if (!revHasJoker && link.hadJokerSuspect) {
                  this.jokerSuspectScore[side][peerSq] = Math.min(
                    12,
                    Math.max(8.6, this.jokerSuspectScore[side][peerSq] + 3.8)
                  );
                }
              }
              splitSiblings[side][atIdx] = [];
            };
            backpropSideReveal(att, c.att);
            backpropSideReveal(def, c.def);
            if (c.attackerDied) {
              logCounts[att][atIdx] = 0;
              maxStackReached[att][atIdx] = 0;
              this.canBeAceCount[att][atIdx] = 0;
              this.setupMass[att][atIdx] = 0;
              this.stationaryBackRowTurns[att][atIdx] = 0;
              this.jokerSuspectScore[att][atIdx] = 0;
              this.aceBodyguardScore[att][atIdx] = 0;
              this.aceVanguardDiscount[att][atIdx] = 0;
              splitSiblings[att][atIdx] = [];
            }
            if (c.defenderDied) {
              logCounts[def][atIdx] = 0;
              maxStackReached[def][atIdx] = 0;
              this.canBeAceCount[def][atIdx] = 0;
              this.setupMass[def][atIdx] = 0;
              this.stationaryBackRowTurns[def][atIdx] = 0;
              this.jokerSuspectScore[def][atIdx] = 0;
              this.aceBodyguardScore[def][atIdx] = 0;
              this.aceVanguardDiscount[def][atIdx] = 0;
              splitSiblings[def][atIdx] = [];
            }
          }
        }
      }
    }
    this.processedLogLen = log.length;
    for (let p = 0; p < 2; p++) {
      for (let i = 0; i < 49; i++) {
        const cards = (state.board[i] || []).filter((c) => c.owner === p);
        const cnt = cards.length;
        this.prevCounts[p][i] = cnt;
        if (cnt === 0) {
          this.canBeAceCount[p][i] = 0;
          this.setupMass[p][i] = 0;
          this.stationaryBackRowTurns[p][i] = 0;
          this.jokerSuspectScore[p][i] = 0;
          this.aceBodyguardScore[p][i] = 0;
          this.aceVanguardDiscount[p][i] = 0;
        } else {
          const y = i % 7;
          const depth = p === 0 ? y : 6 - y;
          if (depth === 0 && this.stationaryBackRowTurns[p][i] > 0) {
            this.stationaryBackRowTurns[p][i] = Math.max(
              this.stationaryBackRowTurns[p][i],
              Math.min(12, Math.floor(state.turn / 2) + 1)
            );
          }
          if (cnt >= 3 && depth >= 2) {
            this.jokerSuspectScore[p][i] = Math.max(this.jokerSuspectScore[p][i], 7);
          } else if (cnt === 1 && depth >= 3 && maxStackReached[p][i] >= 2) {
            this.jokerSuspectScore[p][i] = Math.max(this.jokerSuspectScore[p][i], 7.8);
          }
        }
      }
    }
    if (typeof state.mover === "number" && state.turn >= 2) {
      const myF = state.mover & 1;
      const opP = 1 - myF;
      const highValueLaw3Targets = [];
      for (let sq = 0; sq < 49; sq++) {
        const myCards = (state.board[sq] || []).filter((c) => c.owner === myF);
        if (myCards.length === 0) continue;
        const hasMyJoker = myCards.some((c) => parseCardRank(c.name, c.rank) === 0);
        if (hasMyJoker) continue;
        const hasRevMyAce = myCards.some((c) => Boolean(c.revealed) && parseCardRank(c.name, c.rank) === 1);
        let myKnownPts = 0;
        for (let k = 0; k < myCards.length; k++) {
          myKnownPts += rankPoints(parseCardRank(myCards[k].name, myCards[k].rank));
        }
        if (hasRevMyAce || myCards.length >= 2 && myKnownPts >= 22) {
          highValueLaw3Targets.push(sq);
        }
      }
      if (highValueLaw3Targets.length > 0 && lastMover === opP) {
        for (let uSq = 0; uSq < 49; uSq++) {
          const opCards = (state.board[uSq] || []).filter((c) => c.owner === opP);
          if (opCards.length !== 1 || opCards[0].revealed) continue;
          const uy = uSq % 7;
          const opDepth = opP === 0 ? uy : 6 - uy;
          if (opDepth < 2) continue;
          const ux = uSq / 7 | 0;
          for (let t = 0; t < highValueLaw3Targets.length; t++) {
            const tSq = highValueLaw3Targets[t];
            if (attackedSquaresLastTurn[opP].has(tSq)) continue;
            const tx = tSq / 7 | 0;
            const ty = tSq % 7;
            const d = Math.max(Math.abs(ux - tx), Math.abs(uy - ty));
            if (d === 1) {
              this.missedKillAceDiscount[opP][uSq] = 0.25;
              break;
            }
          }
        }
      }
    }
    this.prevDraw = [state.draw[0], state.draw[1]];
    this.lastTurn = state.turn;
  }
  observeState(state) {
    if (!state || !state.board || state.board.length < 49) return;
    if (this.lastTurn === -1 || state.turn < this.lastTurn || state.turn === 1 && this.lastTurn > 1 || state.publicLog && Array.isArray(state.publicLog) && state.publicLog.length < this.processedLogLen) {
      this.reset();
      this.lastTurn = state.turn;
      this.initSetupBeliefs(state);
      if (state.publicLog && Array.isArray(state.publicLog) && state.publicLog.length > 0) {
        this.applyPublicLogEvents(state.publicLog, state);
      }
      return;
    }
    if (state.dead && Array.isArray(state.dead) && state.dead.length === 2) {
      this.deadCards = [
        Array.isArray(state.dead[0]) ? [...state.dead[0]] : [],
        Array.isArray(state.dead[1]) ? [...state.dead[1]] : []
      ];
    } else if (state.events && Array.isArray(state.events)) {
      for (const ev of state.events) {
        const sig = `${state.turn}-${ev.at?.[0]},${ev.at?.[1]}-${ev.attacker}-${(ev.att || []).join(",")}-${(ev.def || []).join(",")}`;
        if (!this.seenCombatSignatures.has(sig)) {
          this.seenCombatSignatures.add(sig);
          const attOwner = ev.attacker;
          const defOwner = 1 - attOwner;
          if (ev.attackerDied && Array.isArray(ev.att)) {
            this.deadCards[attOwner].push(...ev.att);
          }
          if (ev.defenderDied && Array.isArray(ev.def)) {
            this.deadCards[defOwner].push(...ev.def);
          }
        }
      }
    }
    if (state.publicLog && Array.isArray(state.publicLog) && state.publicLog.length > 0) {
      this.applyPublicLogEvents(state.publicLog, state);
      return;
    }
    if (this.processedLogLen > 0) {
      return;
    }
    for (let p = 0; p < 2; p++) {
      const curCounts = new Int32Array(49);
      for (let i = 0; i < 49; i++) {
        curCounts[i] = (state.board[i] || []).filter((c) => c.owner === p).length;
      }
      const drawDropped = state.draw[p] < this.prevDraw[p];
      if (drawDropped) {
        for (let i = 0; i < 49; i++) {
          this.prevCounts[p][i] = curCounts[i];
        }
      } else {
        const lostSquares = [];
        const gainedSquares = [];
        for (let i = 0; i < 49; i++) {
          if (curCounts[i] < this.prevCounts[p][i]) {
            for (let k = 0; k < this.prevCounts[p][i] - curCounts[i]; k++) lostSquares.push(i);
          } else if (curCounts[i] > this.prevCounts[p][i]) {
            for (let k = 0; k < curCounts[i] - this.prevCounts[p][i]; k++) gainedSquares.push(i);
          }
        }
        if (lostSquares.length > 0 && gainedSquares.length > 0) {
          const pairs = [];
          for (let m = 0; m < lostSquares.length; m++) {
            const fromIdx = lostSquares[m];
            const fx = fromIdx / 7 | 0;
            const fy = fromIdx % 7;
            for (let g = 0; g < gainedSquares.length; g++) {
              const toIdx = gainedSquares[g];
              const tx = toIdx / 7 | 0;
              const ty = toIdx % 7;
              const d = Math.max(Math.abs(fx - tx), Math.abs(fy - ty));
              if (d <= 3) {
                pairs.push({ m, g, d });
              }
            }
          }
          pairs.sort((a, b) => a.d - b.d);
          const usedLost = new Uint8Array(lostSquares.length);
          const usedGained = new Uint8Array(gainedSquares.length);
          for (let k = 0; k < pairs.length; k++) {
            const { m, g } = pairs[k];
            if (usedLost[m] || usedGained[g]) continue;
            usedLost[m] = 1;
            usedGained[g] = 1;
            const fromIdx = lostSquares[m];
            const toIdx = gainedSquares[g];
            if (this.canBeAceCount[p][fromIdx] > 0) {
              this.canBeAceCount[p][fromIdx]--;
              this.canBeAceCount[p][toIdx]++;
              const movedMass = this.setupMass[p][fromIdx] / Math.max(1, this.prevCounts[p][fromIdx]);
              this.setupMass[p][fromIdx] = Math.max(0, this.setupMass[p][fromIdx] - movedMass);
              this.setupMass[p][toIdx] += movedMass;
            }
            if (this.jokerSuspectScore[p][fromIdx] > 0) {
              this.jokerSuspectScore[p][toIdx] = Math.max(
                this.jokerSuspectScore[p][toIdx],
                this.jokerSuspectScore[p][fromIdx] * 0.9
              );
            }
            this.stationaryBackRowTurns[p][fromIdx] = 0;
          }
        }
        for (let i = 0; i < 49; i++) {
          if (this.prevCounts[p][i] >= 2 && curCounts[i] === 1 && this.jokerSuspectScore[p][i] >= 3) {
            this.jokerSuspectScore[p][i] = Math.min(12, this.jokerSuspectScore[p][i] + 4.5);
          }
        }
        for (let i = 0; i < 49; i++) {
          if (curCounts[i] === 0) {
            this.canBeAceCount[p][i] = 0;
            this.setupMass[p][i] = 0;
            this.stationaryBackRowTurns[p][i] = 0;
            this.jokerSuspectScore[p][i] = 0;
          } else {
            this.canBeAceCount[p][i] = Math.min(this.canBeAceCount[p][i], curCounts[i]);
            if (curCounts[i] === this.prevCounts[p][i] && state.turn > this.lastTurn) {
              this.stationaryBackRowTurns[p][i]++;
            }
            const y = i % 7;
            const depth = p === 0 ? y : 6 - y;
            if (curCounts[i] >= 3 && depth >= 2) {
              this.jokerSuspectScore[p][i] = Math.max(this.jokerSuspectScore[p][i], 7);
            }
          }
          this.prevCounts[p][i] = curCounts[i];
        }
      }
    }
    this.prevDraw = [state.draw[0], state.draw[1]];
    this.lastTurn = state.turn;
  }
  getDeadCards(faction) {
    return this.deadCards[faction] || [];
  }
  canSquareHoldSetupAce(faction, sqIdx) {
    return this.canBeAceCount[faction][sqIdx] > 0 || this.setupMass[faction][sqIdx] > 0.02;
  }
  getSetupMass(faction, sqIdx) {
    return this.setupMass[faction][sqIdx];
  }
  getStationaryTurns(faction, sqIdx) {
    return this.stationaryBackRowTurns[faction][sqIdx];
  }
  getJokerSuspectScore(faction, sqIdx) {
    return this.jokerSuspectScore[faction][sqIdx];
  }
  getAceBodyguardScore(faction, sqIdx) {
    return this.aceBodyguardScore[faction][sqIdx];
  }
  getAceVanguardDiscount(faction, sqIdx) {
    return this.aceVanguardDiscount[faction][sqIdx];
  }
  getMissedKillAceDiscount(faction, sqIdx) {
    const d = this.missedKillAceDiscount[faction][sqIdx];
    return d > 0 ? d : 1;
  }
};
var globalBeliefTracker = new PersistentBeliefTracker();
function computeBelief(board, drawPiles, faction) {
  const fullDeck = {
    A: 2,
    Jkr: 1,
    K: 2,
    Q: 2,
    J: 2,
    "10": 2,
    "9": 2
  };
  const subtractCardName = (name, rank) => {
    const r = parseCardRank(name, rank);
    if (r === 1) fullDeck.A = Math.max(0, fullDeck.A - 1);
    else if (r === 0) fullDeck.Jkr = Math.max(0, fullDeck.Jkr - 1);
    else if (r === 13) fullDeck.K = Math.max(0, fullDeck.K - 1);
    else if (r === 12) fullDeck.Q = Math.max(0, fullDeck.Q - 1);
    else if (r === 11) fullDeck.J = Math.max(0, fullDeck.J - 1);
    else if (r === 10) fullDeck["10"] = Math.max(0, fullDeck["10"] - 1);
    else if (r === 9) fullDeck["9"] = Math.max(0, fullDeck["9"] - 1);
  };
  for (const deadName of globalBeliefTracker.getDeadCards(faction)) {
    subtractCardName(deadName);
  }
  let visibleHiddenCardsOnBoard = 0;
  const suspectedJokerTiles = [];
  const suspectedAceTiles = [];
  const discreditedAceTiles = [];
  const tileAceProb = new Float32Array(49);
  const tileJokerProb = new Float32Array(49);
  const rawAceWeights = new Float32Array(49);
  const rawJokerWeights = new Float32Array(49);
  let totalAceWeight = 0;
  let totalJokerWeight = 0;
  for (let x = 0; x < 7; x++) {
    for (let y = 0; y < 7; y++) {
      const idx = x * 7 + y;
      const tile = board[idx] || [];
      const cards = tile.filter((c) => c.owner === faction);
      if (cards.length === 0) continue;
      const depth = faction === 0 ? y : 6 - y;
      let unrevealedOnTile = 0;
      for (const card of cards) {
        const r = parseCardRank(card.name, card.rank);
        if (card.revealed || r !== -1) {
          subtractCardName(card.name, card.rank);
          if (r === 1) {
            tileAceProb[idx] = 1;
            suspectedAceTiles.push([x, y]);
          }
          if (r === 0) {
            tileJokerProb[idx] = 1;
            suspectedJokerTiles.push([x, y]);
          }
        } else {
          visibleHiddenCardsOnBoard++;
          unrevealedOnTile++;
        }
      }
      if (unrevealedOnTile > 0) {
        const canBeAce = globalBeliefTracker.canSquareHoldSetupAce(faction, idx);
        const setupMass = Math.max(canBeAce ? 0.5 : 0, globalBeliefTracker.getSetupMass(faction, idx));
        const statTurns = globalBeliefTracker.getStationaryTurns(faction, idx);
        const trackedJokerSuspect = globalBeliefTracker.getJokerSuspectScore(faction, idx);
        const bodyguardBonus = globalBeliefTracker.getAceBodyguardScore(faction, idx);
        const vanguardDisc = globalBeliefTracker.getAceVanguardDiscount(faction, idx);
        const missedKillDisc = globalBeliefTracker.getMissedKillAceDiscount(faction, idx);
        const discMult = (vanguardDisc > 0 && statTurns <= 1 ? vanguardDisc : 1) * missedKillDisc;
        if (!canBeAce || tileAceProb[idx] === 1) {
          if (!canBeAce) discreditedAceTiles.push([x, y]);
          rawAceWeights[idx] = 0;
        } else if (tileJokerProb[idx] === 1) {
          if (cards.length >= 3 && setupMass >= 1.45) {
            rawAceWeights[idx] = 7.5 * Math.max(0.65, setupMass);
            suspectedAceTiles.push([x, y]);
          } else if (depth <= 1) {
            rawAceWeights[idx] = 3.2 * Math.max(0.5, setupMass);
            suspectedAceTiles.push([x, y]);
          } else {
            rawAceWeights[idx] = 0.85 * Math.max(0.4, setupMass);
          }
        } else if (depth === 0) {
          const armorMult = (cards.length >= 2 ? 1.85 : 1) + bodyguardBonus * 0.45;
          rawAceWeights[idx] = (5.8 + Math.min(8, statTurns) * 1.45) * armorMult * Math.max(0.65, setupMass);
          suspectedAceTiles.push([x, y]);
        } else if (depth === 1) {
          const armorMult = (cards.length >= 2 ? 1.55 : 1) + bodyguardBonus * 0.35;
          rawAceWeights[idx] = (2 + Math.min(8, statTurns) * 0.95) * armorMult * Math.max(0.5, setupMass);
        } else if (depth === 2) {
          const armorMult = (cards.length >= 2 ? 1.35 : 1) + bodyguardBonus * 0.3;
          rawAceWeights[idx] = (0.75 + Math.min(8, statTurns) * 0.85 + bodyguardBonus * 0.6) * armorMult * Math.max(0.4, setupMass) * discMult;
        } else {
          const isHunterAceStalker = cards.length === 1 && statTurns >= 2;
          const deepInfiltratorDisc = cards.length === 1 ? isHunterAceStalker ? 1.15 : depth >= 4 ? 0.18 : 0.45 : 1;
          rawAceWeights[idx] = (0.95 + Math.min(8, statTurns) * 1.25 + bodyguardBonus * 0.6) * Math.max(0.45, setupMass) * discMult * deepInfiltratorDisc;
          if (isHunterAceStalker) {
            suspectedAceTiles.push([x, y]);
          }
        }
        totalAceWeight += rawAceWeights[idx];
        let nearOurMultiStack = false;
        let adjacentToOurMultiStack = false;
        let nearOurRevealedJoker = false;
        if (depth >= 2) {
          for (let dx = -2; dx <= 2; dx++) {
            const nx = x + dx;
            if (nx < 0 || nx >= 7) continue;
            for (let dy = -2; dy <= 2; dy++) {
              const ny = y + dy;
              if (ny < 0 || ny >= 7) continue;
              const cheb = Math.max(Math.abs(dx), Math.abs(dy));
              if (cheb === 0) continue;
              const nt = board[nx * 7 + ny] || [];
              let myCnt = 0;
              let myHasRevJoker = false;
              for (let k = 0; k < nt.length; k++) {
                if (nt[k].owner !== faction) {
                  myCnt++;
                  if (parseCardRank(nt[k].name, nt[k].rank) === 0 && nt[k].revealed) {
                    myHasRevJoker = true;
                  }
                }
              }
              if (cards.length === 1 && myCnt >= 2) {
                nearOurMultiStack = true;
                if (cheb === 1) adjacentToOurMultiStack = true;
              }
              if (myHasRevJoker && cheb <= 2) {
                nearOurRevealedJoker = true;
              }
            }
          }
        }
        if (cards.length === 1 && adjacentToOurMultiStack && !nearOurRevealedJoker && statTurns <= 1 && rawAceWeights[idx] > 0) {
          totalAceWeight -= rawAceWeights[idx];
          rawAceWeights[idx] *= 0.42;
          totalAceWeight += rawAceWeights[idx];
        } else if (cards.length === 1 && nearOurMultiStack && statTurns >= 2 && rawAceWeights[idx] > 0) {
          totalAceWeight -= rawAceWeights[idx];
          rawAceWeights[idx] *= 1.65;
          totalAceWeight += rawAceWeights[idx];
        } else if (nearOurRevealedJoker && rawAceWeights[idx] > 0) {
          totalAceWeight -= rawAceWeights[idx];
          rawAceWeights[idx] *= cards.length >= 2 && setupMass >= 0.95 ? 2.35 : 1.45;
          totalAceWeight += rawAceWeights[idx];
        }
        let jw = trackedJokerSuspect;
        if (cards.length >= 3 && depth >= 2) {
          jw = Math.max(jw, 6);
          suspectedJokerTiles.push([x, y]);
        } else if (depth >= 2 && cards.length === 2) {
          jw = Math.max(jw, 3.2);
          suspectedJokerTiles.push([x, y]);
        } else if (depth >= 2 && cards.length === 1) {
          jw = Math.max(
            jw,
            depth >= 4 ? 6.8 : x === 3 && depth === 3 ? 6.6 : adjacentToOurMultiStack ? 6.2 : nearOurMultiStack ? 4.8 : x >= 2 && x <= 4 ? 3.8 : 1.8
          );
          if (jw >= 3.5) suspectedJokerTiles.push([x, y]);
        } else {
          jw = Math.max(jw, 0.5);
        }
        rawJokerWeights[idx] = jw;
        totalJokerWeight += jw;
      }
    }
  }
  const unseenCourtList = [];
  for (let k = 0; k < fullDeck.K; k++) unseenCourtList.push(13);
  for (let k = 0; k < fullDeck.Q; k++) unseenCourtList.push(12);
  for (let k = 0; k < fullDeck.J; k++) unseenCourtList.push(11);
  for (let k = 0; k < fullDeck["10"]; k++) unseenCourtList.push(10);
  for (let k = 0; k < fullDeck["9"]; k++) unseenCourtList.push(9);
  const maxUnseenCourt = unseenCourtList[0] ?? 9;
  const secondMaxUnseenCourt = unseenCourtList[1] ?? maxUnseenCourt;
  const expectedUnseenCourt = unseenCourtList.length > 0 ? unseenCourtList.reduce((acc, v) => acc + v, 0) / unseenCourtList.length : 10.5;
  const drawRemaining = drawPiles[faction] ?? 0;
  const setupCourtPoolLen = Math.max(1, unseenCourtList.length - drawRemaining);
  const setupCourtSlice = unseenCourtList.slice(0, setupCourtPoolLen);
  const expectedSetupCourt = setupCourtSlice.length > 0 ? setupCourtSlice.reduce((acc, v) => acc + v, 0) / setupCourtSlice.length : expectedUnseenCourt;
  const reserveCourtSlice = drawRemaining > 0 ? unseenCourtList.slice(Math.max(0, unseenCourtList.length - drawRemaining)) : unseenCourtList;
  const expectedReserveCourt = reserveCourtSlice.length > 0 ? reserveCourtSlice.reduce((acc, v) => acc + v, 0) / reserveCourtSlice.length : expectedUnseenCourt;
  const totalHiddenSlots = visibleHiddenCardsOnBoard + drawRemaining;
  const jokerDrawPileProb = fullDeck.Jkr > 0 && totalHiddenSlots > 0 ? drawRemaining * 0.45 / totalHiddenSlots : 0;
  if (fullDeck.A > 0 && totalAceWeight > 0) {
    for (let i = 0; i < 49; i++) {
      if (rawAceWeights[i] > 0 && tileAceProb[i] === 0) {
        const baseP = rawAceWeights[i] / totalAceWeight * fullDeck.A;
        tileAceProb[i] = Math.min(0.95, baseP);
      }
    }
  }
  if (fullDeck.Jkr > 0 && totalJokerWeight > 0) {
    const boardJokerMass = 1 - jokerDrawPileProb * 0.5;
    for (let i = 0; i < 49; i++) {
      if (rawJokerWeights[i] > 0 && tileJokerProb[i] === 0) {
        const p = rawJokerWeights[i] / totalJokerWeight * boardJokerMass;
        const trackedSuspect = globalBeliefTracker.getJokerSuspectScore(faction, i);
        const boost = trackedSuspect >= 8.5 ? 0.58 : 0;
        tileJokerProb[i] = Math.min(0.92, Math.max(p, boost));
      }
    }
  }
  return {
    unseenAces: fullDeck.A,
    unseenJoker: fullDeck.Jkr > 0,
    unseenHighCards: {
      K: fullDeck.K,
      Q: fullDeck.Q,
      J: fullDeck.J,
      "10": fullDeck["10"],
      "9": fullDeck["9"]
    },
    maxUnseenCourt,
    secondMaxUnseenCourt,
    expectedUnseenCourt,
    expectedSetupCourt,
    expectedReserveCourt,
    drawPileRemaining: drawRemaining,
    setupRemainingHidden: visibleHiddenCardsOnBoard,
    jokerDrawPileProb,
    suspectedJokerTiles,
    suspectedAceTiles,
    discreditedAceTiles,
    tileAceProb,
    tileJokerProb
  };
}
function cloneSimBoard(board) {
  const out = new Array(49);
  for (let i = 0; i < 49; i++) {
    const t = board[i];
    const len = t ? t.length : 0;
    if (len === 0) {
      out[i] = [];
    } else {
      const copy = new Array(len);
      for (let j = 0; j < len; j++) {
        const c = t[j];
        copy[j] = {
          owner: c.owner,
          name: c.name,
          rank: c.rank,
          revealed: c.revealed,
          locked: c.locked
        };
      }
      out[i] = copy;
    }
  }
  return out;
}
function createInitialSimBoard(state) {
  const out = new Array(49);
  for (let i = 0; i < 49; i++) {
    const t = state.board[i] || [];
    let hasEnemy = false;
    for (let j = 0; j < t.length; j++) {
      if (t[j].owner !== state.mover) {
        hasEnemy = true;
        break;
      }
    }
    out[i] = t.map((c) => ({
      owner: c.owner,
      name: c.name || "",
      rank: parseCardRank(c.name, c.rank),
      revealed: Boolean(c.revealed),
      locked: c.owner === state.mover && hasEnemy
    }));
  }
  return out;
}
function applyLegalActionToSim(board, action, mover, nextSpawnRank = 11) {
  const next = cloneSimBoard(board);
  const toX = Array.isArray(action.to) ? action.to[0] : action.to.x;
  const toY = Array.isArray(action.to) ? action.to[1] : action.to.y;
  const toIdx = toX * 7 + toY;
  if (action.spawn) {
    next[toIdx].push({
      owner: mover,
      name: nextSpawnRank === 13 ? "K?" : nextSpawnRank === 12 ? "Q?" : nextSpawnRank === 11 ? "J?" : `${nextSpawnRank}?`,
      rank: nextSpawnRank,
      revealed: false,
      locked: true
    });
    return next;
  }
  const fromX = action.from ? Array.isArray(action.from) ? action.from[0] : action.from.x : 0;
  const fromY = action.from ? Array.isArray(action.from) ? action.from[1] : action.from.y : 0;
  const fromIdx = fromX * 7 + fromY;
  const src = next[fromIdx];
  const cardName = action.card || action.name || "";
  let removeIdx = -1;
  if (typeof action.ord === "number") {
    let moverOrd = 0;
    for (let i = 0; i < src.length; i++) {
      if (src[i].owner === mover) {
        if (moverOrd === action.ord) {
          removeIdx = i;
          break;
        }
        moverOrd++;
      }
    }
  }
  if (removeIdx === -1 && cardName) {
    for (let i = 0; i < src.length; i++) {
      if (src[i].owner === mover && src[i].name === cardName && !src[i].locked) {
        removeIdx = i;
        break;
      }
    }
  }
  if (removeIdx === -1) {
    for (let i = 0; i < src.length; i++) {
      if (src[i].owner === mover && !src[i].locked) {
        removeIdx = i;
        break;
      }
    }
  }
  if (removeIdx !== -1) {
    const [moved] = src.splice(removeIdx, 1);
    const dst = next[toIdx];
    for (let i = 0; i < dst.length; i++) {
      if (dst[i].owner !== mover) {
        moved.locked = true;
        break;
      }
    }
    dst.push(moved);
  }
  return next;
}
function generateSimMicroMoves(board, mover) {
  const moves = [];
  for (let x = 0; x < 7; x++) {
    for (let y = 0; y < 7; y++) {
      const fromIdx = x * 7 + y;
      const tile = board[fromIdx];
      const tLen = tile.length;
      if (tLen === 0) continue;
      let hasEnemyOnFrom = false;
      for (let i = 0; i < tLen; i++) {
        if (tile[i].owner !== mover) {
          hasEnemyOnFrom = true;
          break;
        }
      }
      if (hasEnemyOnFrom) continue;
      let seenRanksMask = 0;
      for (let i = 0; i < tLen; i++) {
        const c = tile[i];
        if (c.owner !== mover || c.locked) continue;
        const rBit = 1 << c.rank + 2;
        if (seenRanksMask & rBit) continue;
        seenRanksMask |= rBit;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx;
          if (nx < 0 || nx >= 7) continue;
          for (let dy = -1; dy <= 1; dy++) {
            if (dx === 0 && dy === 0) continue;
            const ny = y + dy;
            if (ny < 0 || ny >= 7) continue;
            const toIdx = nx * 7 + ny;
            const dst = board[toIdx];
            let myCountOnDst = 0;
            let dstHasMyAce = false;
            let dstHasEnemy = false;
            for (let k = 0; k < dst.length; k++) {
              if (dst[k].owner === mover) {
                myCountOnDst++;
                if (dst[k].rank === 1) dstHasMyAce = true;
              } else {
                dstHasEnemy = true;
              }
            }
            if (c.rank === 1 && dstHasMyAce && !dstHasEnemy) continue;
            if (myCountOnDst < 4) {
              moves.push({ fromIdx, toIdx, cardPosInTile: i, rank: c.rank });
            }
          }
        }
      }
    }
  }
  return moves;
}
function applySimMicroMove(board, mv, mover) {
  const next = board.slice();
  const src = board[mv.fromIdx];
  if (mv.cardPosInTile >= 0 && mv.cardPosInTile < src.length) {
    const newSrc = src.slice();
    const [origMoved] = newSrc.splice(mv.cardPosInTile, 1);
    next[mv.fromIdx] = newSrc;
    const dst = board[mv.toIdx];
    let locked = origMoved.locked;
    for (let i = 0; i < dst.length; i++) {
      if (dst[i].owner !== mover) {
        locked = true;
        break;
      }
    }
    const newDst = dst.slice();
    newDst.push({
      owner: origMoved.owner,
      name: origMoved.name,
      rank: origMoved.rank,
      revealed: origMoved.revealed,
      locked
    });
    next[mv.toIdx] = newDst;
  }
  return next;
}
function revealAndUnlockSimCards(cards) {
  const out = new Array(cards.length);
  for (let j = 0; j < cards.length; j++) {
    const c = cards[j];
    out[j] = {
      owner: c.owner,
      name: c.name,
      rank: c.rank,
      revealed: true,
      locked: false
    };
  }
  return out;
}
var ZOBRIST_SIM_LO = new Uint32Array(49 * 32);
var ZOBRIST_SIM_HI = new Uint32Array(49 * 32);
(() => {
  let s0 = 1779033703 >>> 0;
  let s1 = 3144134277 >>> 0;
  const nextRand32 = () => {
    let x = s0;
    const y = s1;
    s0 = y;
    x ^= x << 23 >>> 0;
    s1 = (x ^ y ^ x >>> 17 ^ y >>> 26) >>> 0;
    return s1 + y >>> 0;
  };
  for (let i = 0; i < 49 * 32; i++) {
    ZOBRIST_SIM_LO[i] = nextRand32();
    ZOBRIST_SIM_HI[i] = nextRand32();
  }
})();
function hashSimBoard(board) {
  let bLo = 0;
  let bHi = 0;
  for (let i = 0; i < 49; i++) {
    const t = board[i];
    const len = t.length;
    if (len === 0) continue;
    let sLo = 0;
    let sHi = 0;
    const base = i << 5;
    for (let j = 0; j < len; j++) {
      const c = t[j];
      const key = base | (c.owner & 1) << 4 | c.rank + 2 & 15;
      sLo = sLo + ZOBRIST_SIM_LO[key] | 0;
      sHi = sHi + ZOBRIST_SIM_HI[key] | 0;
    }
    sLo = Math.imul(sLo ^ sLo >>> 16, 2246822507);
    sHi = Math.imul(sHi ^ sHi >>> 15, 3266489909);
    bLo ^= sLo;
    bHi ^= sHi;
  }
  return (bHi & 2097151) * 4294967296 + (bLo >>> 0);
}
function hashMyBoard(board, myFaction) {
  let bLo = 0;
  let bHi = 0;
  for (let i = 0; i < 49; i++) {
    const t = board[i];
    const len = t.length;
    if (len === 0) continue;
    let sLo = 0;
    let sHi = 0;
    let cnt = 0;
    const base = i << 5;
    for (let j = 0; j < len; j++) {
      const c = t[j];
      if (c.owner === myFaction) {
        cnt++;
        const key = base | (myFaction & 1) << 4 | c.rank + 2 & 15;
        sLo = sLo + ZOBRIST_SIM_LO[key] | 0;
        sHi = sHi + ZOBRIST_SIM_HI[key] | 0;
      }
    }
    if (cnt === 0) continue;
    sLo = Math.imul(sLo ^ sLo >>> 16, 2246822507);
    sHi = Math.imul(sHi ^ sHi >>> 15, 3266489909);
    bLo ^= sLo;
    bHi ^= sHi;
  }
  return (bHi & 2097151) * 4294967296 + (bLo >>> 0);
}
function hashMyNonAceBoard(board, myFaction) {
  let bLo = 0;
  let bHi = 0;
  for (let i = 0; i < 49; i++) {
    const t = board[i];
    const len = t.length;
    if (len === 0) continue;
    let sLo = 0;
    let sHi = 0;
    let cnt = 0;
    const base = i << 5;
    for (let j = 0; j < len; j++) {
      const c = t[j];
      if (c.owner === myFaction && c.rank !== 1) {
        cnt++;
        const key = base | (myFaction & 1) << 4 | c.rank + 2 & 15;
        sLo = sLo + ZOBRIST_SIM_LO[key] | 0;
        sHi = sHi + ZOBRIST_SIM_HI[key] | 0;
      }
    }
    if (cnt === 0) continue;
    sLo = Math.imul(sLo ^ sLo >>> 16, 2246822507);
    sHi = Math.imul(sHi ^ sHi >>> 15, 3266489909);
    bLo ^= sLo;
    bHi ^= sHi;
  }
  return (bHi & 2097151) * 4294967296 + (bLo >>> 0);
}
var bfsQueue = new Int32Array(64);
var SQ_NEIGHBORS_8 = Array.from({ length: 49 }, (_, sq) => {
  const cx = sq / 7 | 0;
  const cy = sq % 7;
  const arr = [];
  for (let dx = -1; dx <= 1; dx++) {
    const nx = cx + dx;
    if (nx < 0 || nx >= 7) continue;
    for (let dy = -1; dy <= 1; dy++) {
      if (dx === 0 && dy === 0) continue;
      const ny = cy + dy;
      if (ny < 0 || ny >= 7) continue;
      arr.push(nx * 7 + ny);
    }
  }
  return new Int32Array(arr);
});
var SQ_RING_1_2 = Array.from({ length: 49 }, (_, sq) => {
  const cx = sq / 7 | 0;
  const cy = sq % 7;
  const arr = [];
  for (let t = 0; t < 49; t++) {
    if (t === sq) continue;
    const d = Math.max(Math.abs((t / 7 | 0) - cx), Math.abs(t % 7 - cy));
    if (d <= 2) arr.push(t);
  }
  return new Int32Array(arr);
});
var PRECOMPUTED_CHEB_DIST = Array.from({ length: 49 }, (_, sq) => {
  const cx = sq / 7 | 0;
  const cy = sq % 7;
  const out = new Int8Array(49);
  for (let t = 0; t < 49; t++) {
    if (t === sq) {
      out[t] = 0;
      continue;
    }
    const d = Math.max(Math.abs((t / 7 | 0) - cx), Math.abs(t % 7 - cy));
    out[t] = d <= 3 ? d : 99;
  }
  return out;
});
function computeStepDistancesFast(board, attackerFaction, fromIdx, outDist) {
  const r12 = SQ_RING_1_2[fromIdx];
  let needBfs = false;
  for (let k = 0; k < r12.length; k++) {
    const t = board[r12[k]];
    const len = t.length;
    if (len === 0) continue;
    let fCnt = 0;
    for (let i = 0; i < len; i++) {
      if (t[i].owner !== attackerFaction) {
        needBfs = true;
        break;
      }
      fCnt++;
    }
    if (needBfs || fCnt >= 4) {
      needBfs = true;
      break;
    }
  }
  if (!needBfs) {
    outDist.set(PRECOMPUTED_CHEB_DIST[fromIdx]);
    for (let tIdx = 0; tIdx < 49; tIdx++) {
      if (outDist[tIdx] === 3 && board[tIdx].length >= 4) {
        let fCnt = 0;
        const tile = board[tIdx];
        for (let i = 0; i < tile.length; i++) {
          if (tile[i].owner === attackerFaction) fCnt++;
        }
        if (fCnt >= 4) outDist[tIdx] = 99;
      }
    }
    return;
  }
  outDist.fill(99);
  outDist[fromIdx] = 0;
  bfsQueue[0] = fromIdx;
  let head = 0;
  let tail = 1;
  while (head < tail) {
    const cur = bfsQueue[head++];
    const d = outDist[cur];
    if (d >= 3) continue;
    if (cur !== fromIdx) {
      const curTile = board[cur];
      let hasDef = false;
      for (let i = 0; i < curTile.length; i++) {
        if (curTile[i].owner !== attackerFaction) {
          hasDef = true;
          break;
        }
      }
      if (hasDef) continue;
    }
    const nbrs = SQ_NEIGHBORS_8[cur];
    for (let k = 0; k < nbrs.length; k++) {
      const nIdx = nbrs[k];
      if (outDist[nIdx] <= d + 1) continue;
      const nTile = board[nIdx];
      if (nTile.length >= 4) {
        let friendlyCount = 0;
        for (let i = 0; i < nTile.length; i++) {
          if (nTile[i].owner === attackerFaction) friendlyCount++;
        }
        if (friendlyCount >= 4) continue;
      }
      outDist[nIdx] = d + 1;
      bfsQueue[tail++] = nIdx;
    }
  }
}
var OP_DIST_MAP_POOL = Array.from({ length: 32 }, () => new Int8Array(49));
var MY_DIST_MAP_POOL = Array.from({ length: 32 }, () => new Int8Array(49));
function evaluateTurnEndState(preCombatBoard, myFaction, opBelief, myDrawAfter, turnNumber, wasSpawn, isIntermediateStep = false) {
  const opFaction = 1 - myFaction;
  const postBoard = preCombatBoard.slice();
  let combatScore = 0;
  let killedEnemyAces = 0;
  let killedUnrevealedEnemyAces = 0;
  let killedEnemyJokers = 0;
  let lostMyAces = 0;
  let winningCombatsCount = 0;
  const rule1KillSq = new Uint8Array(49);
  const capturedLowBaitOnSq = new Uint8Array(49);
  let totalMyAcesBefore = 0;
  const myAceSquaresBefore = [];
  for (let i = 0; i < 49; i++) {
    const t = postBoard[i];
    for (let j = 0; j < t.length; j++) {
      if (t[j].owner === myFaction && t[j].rank === 1) {
        totalMyAcesBefore++;
        myAceSquaresBefore.push(i);
      }
    }
  }
  const computeEnemyRevealInformationValue = (sq, numUnrev, pAce, pJoker, pCourt, myAttackerCards, attTotalPts, totalWinProb) => {
    if (numUnrev <= 0) return 0;
    const isLowCardScoutProbe = myAttackerCards.length === 1 && myAttackerCards[0].rank !== 0 && myAttackerCards[0].rank !== 1 && attTotalPts <= 10;
    if (!isLowCardScoutProbe && totalWinProb < 0.62) {
      return Math.round(numUnrev * 350 * totalWinProb);
    }
    let entropy = 0;
    if (pAce > 1e-3) entropy -= pAce * Math.log2(pAce);
    if (pJoker > 1e-3) entropy -= pJoker * Math.log2(pJoker);
    if (pCourt > 1e-3) entropy -= pCourt * Math.log2(pCourt);
    const baseDiscovery = numUnrev * 650 + Math.round(entropy * 550);
    let cascadeBonus = 0;
    const isSetupCandidate = pAce >= 0.15 || globalBeliefTracker.canSquareHoldSetupAce(opFaction, sq);
    if (opBelief.unseenAces > 0 && isSetupCandidate) {
      const remSetupAfter = Math.max(1, opBelief.setupRemainingHidden - 1);
      const concentrationGain = Math.min(1, opBelief.unseenAces / remSetupAfter);
      cascadeBonus += Math.round(concentrationGain * 950);
      if (remSetupAfter <= opBelief.unseenAces) {
        cascadeBonus += 1600;
      }
    }
    if (opBelief.unseenJoker && pJoker >= 0.15) {
      cascadeBonus += Math.round(pJoker * 2200);
    }
    const sx = sq / 7 | 0;
    const sy = sq % 7;
    let hasFollowUpStackWithin2 = false;
    for (let oSq = 0; oSq < 49; oSq++) {
      if (oSq === sq) continue;
      const oTile = postBoard[oSq];
      if (oTile.length === 0) continue;
      let myCntOnOther = 0;
      let myAceOnOther = false;
      for (let k = 0; k < oTile.length; k++) {
        if (oTile[k].owner === myFaction) {
          myCntOnOther++;
          if (oTile[k].rank === 1) myAceOnOther = true;
        }
      }
      if (myCntOnOther === 0) continue;
      const ox = oSq / 7 | 0;
      const oy = oSq % 7;
      const d = Math.max(Math.abs(sx - ox), Math.abs(sy - oy));
      if (d <= 2 && (myCntOnOther >= 2 || myAceOnOther)) {
        hasFollowUpStackWithin2 = true;
        break;
      }
    }
    const followUpBonus = hasFollowUpStackWithin2 ? isLowCardScoutProbe ? 2200 : 850 : 0;
    let perimeterUnmaskBonus = 0;
    if (isLowCardScoutProbe || totalWinProb >= 0.72) {
      for (let a = 0; a < myAceSquaresBefore.length; a++) {
        const aSq = myAceSquaresBefore[a];
        const ax = aSq / 7 | 0;
        const ay = aSq % 7;
        const dToAce = Math.max(Math.abs(sx - ax), Math.abs(sy - ay));
        if (dToAce <= 3) {
          perimeterUnmaskBonus = Math.max(perimeterUnmaskBonus, 1800);
        }
      }
    }
    const rawVoI = baseDiscovery + cascadeBonus + followUpBonus + perimeterUnmaskBonus;
    return isLowCardScoutProbe ? Math.min(4800, rawVoI) : Math.min(2400, rawVoI);
  };
  const maxUnseenCourt = opBelief.unseenHighCards.K > 0 ? 13 : opBelief.unseenHighCards.Q > 0 ? 12 : opBelief.unseenHighCards.J > 0 ? 11 : opBelief.unseenHighCards["10"] > 0 ? 10 : 9;
  for (let i = 0; i < 49; i++) {
    const tile = postBoard[i];
    if (tile.length < 2) continue;
    const myCards = [];
    const opCards = [];
    for (let j = 0; j < tile.length; j++) {
      if (tile[j].owner === myFaction) myCards.push(tile[j]);
      else opCards.push(tile[j]);
    }
    if (myCards.length === 0 || opCards.length === 0) continue;
    let attAces = 0;
    let attJokers = 0;
    let attTotal = 0;
    let attTotalWithoutJoker = 0;
    for (let j = 0; j < myCards.length; j++) {
      const r = myCards[j].rank;
      if (r === 1) attAces++;
      else if (r === 0) attJokers++;
      const pts = rankPoints(r);
      attTotal += pts;
      if (r !== 0) attTotalWithoutJoker += pts;
    }
    let allOpRevealed = true;
    let revealedOpJokers = 0;
    let revealedOpAces = 0;
    for (let j = 0; j < opCards.length; j++) {
      const c = opCards[j];
      if (!c.revealed && c.rank === -1) allOpRevealed = false;
      if (c.rank === 0) revealedOpJokers++;
      else if (c.rank === 1) revealedOpAces++;
    }
    const tileJokerProb = revealedOpJokers > 0 ? 1 : opBelief.tileJokerProb[i];
    const tileAceProb = revealedOpAces > 0 ? 1 : opBelief.tileAceProb[i];
    let defWorstCaseTotal = 0;
    for (let j = 0; j < opCards.length; j++) {
      const c = opCards[j];
      if (c.rank !== -1) {
        defWorstCaseTotal += rankPoints(c.rank);
      } else {
        defWorstCaseTotal += maxUnseenCourt;
      }
    }
    if (isIntermediateStep) {
      const alreadyWinsRevealed = allOpRevealed && resolveCombat(myCards, opCards).defenderDies && !resolveCombat(myCards, opCards).attackerDies;
      const maxArmoredAceTotal = 1 + (opCards.length >= 2 ? maxUnseenCourt : 0);
      const alreadyWinsUnrevealed = !allOpRevealed && revealedOpJokers === 0 && (attAces >= 2 || attAces === 1 && tileJokerProb < 0.12 || attTotal > defWorstCaseTotal && tileJokerProb < 0.3 || tileAceProb >= 0.45 && attTotal > maxArmoredAceTotal && tileJokerProb < 0.25);
      if (!alreadyWinsRevealed && !alreadyWinsUnrevealed) {
        combatScore += 2200;
        continue;
      }
    }
    if (attAces === 1 && attJokers >= 1) {
      combatScore -= 95e3;
    } else if (attAces >= 2 && attJokers >= 1 && revealedOpJokers === 0 && tileJokerProb < 0.22) {
      combatScore -= 65e3;
    }
    const attTotalWithoutAce = attTotal - attAces;
    if (attAces >= 1 && myCards.length > attAces && revealedOpJokers === 0 && tileJokerProb < 0.15 && attTotalWithoutAce > defWorstCaseTotal) {
      combatScore -= 75e3;
    }
    const combatDepth = myFaction === 0 ? i % 7 : 6 - i % 7;
    const revealsHiddenMyAce = myCards.some((c) => c.owner === myFaction && c.rank === 1 && !c.revealed);
    if (attAces === 1 && revealedOpAces === 0 && tileAceProb < 0.58) {
      const ix0 = i / 7 | 0;
      const iy0 = i % 7;
      let hasEnemyBackupWithin3 = false;
      let isThreatToMyAce = false;
      for (let oSq = 0; oSq < 49; oSq++) {
        if (oSq === i) continue;
        const ox = oSq / 7 | 0;
        const oy = oSq % 7;
        if (Math.max(Math.abs(ix0 - ox), Math.abs(iy0 - oy)) <= 3) {
          if (postBoard[oSq].some((c) => c.owner === opFaction)) {
            hasEnemyBackupWithin3 = true;
          }
        }
      }
      for (let a = 0; a < myAceSquaresBefore.length; a++) {
        const aSq = myAceSquaresBefore[a];
        const ax = aSq / 7 | 0;
        const ay = aSq % 7;
        if (Math.max(Math.abs(ix0 - ax), Math.abs(iy0 - ay)) <= 3) {
          isThreatToMyAce = true;
          break;
        }
      }
      if (myCards.length === 1) {
        if (totalMyAcesBefore <= 1) {
          combatScore -= 165e3;
        } else if (hasEnemyBackupWithin3) {
          combatScore -= opBelief.unseenJoker ? 85e3 : 52e3;
        } else if (opCards.length === 1 && !isThreatToMyAce && tileAceProb < 0.35) {
          combatScore -= opBelief.unseenJoker ? 48e3 : 32e3;
        } else if (revealsHiddenMyAce && tileJokerProb < 0.22) {
          combatScore -= 7500;
        }
      } else if (opCards.length === 1 && combatDepth >= 2 && tileAceProb < 0.35) {
        combatScore -= totalMyAcesBefore <= 1 ? 85e3 : 38e3;
      } else if (opCards.length >= 2 && tileJokerProb < 0.22) {
        combatScore -= totalMyAcesBefore <= 1 ? 52e3 : revealsHiddenMyAce ? 11500 : 4500;
      } else if (revealsHiddenMyAce && revealedOpJokers === 0 && tileJokerProb < 0.25) {
        combatScore -= totalMyAcesBefore <= 1 ? 68e3 : 32e3;
      }
    }
    if (allOpRevealed) {
      const res = resolveCombat(myCards, opCards);
      if (res.defenderDies && !res.attackerDies) {
        winningCombatsCount++;
        killedEnemyAces += res.defenderLostAces;
        if (revealedOpJokers > 0) {
          killedEnemyJokers += revealedOpJokers;
          if (attAces >= 2) {
            rule1KillSq[i] = 1;
            combatScore += 28e3 + (attJokers >= 1 ? 12e3 : 0);
          }
        }
        let opRankSum = 0;
        for (let j = 0; j < opCards.length; j++) {
          opRankSum += opCards[j].rank === 0 ? 9500 : rankPoints(opCards[j].rank) * 160;
        }
        combatScore += res.defenderLostAces * 165e3 + opCards.length * 4600 + opRankSum;
        if (attJokers >= 1 && attAces === 0 && attTotal > defWorstCaseTotal) {
          combatScore += 9500;
        }
        if (opCards.length === 1 && res.defenderLostAces === 0 && revealedOpJokers === 0) {
          capturedLowBaitOnSq[i] = 1;
        }
        postBoard[i] = revealAndUnlockSimCards(myCards);
      } else if (res.defenderDies && res.attackerDies) {
        killedEnemyAces += res.defenderLostAces;
        lostMyAces += res.attackerLostAces;
        if (attJokers >= 1 && attAces === 0 && res.defenderLostAces >= 1) {
          combatScore += 92e3;
        } else if (res.attackerLostAces > 0) {
          if (totalMyAcesBefore - lostMyAces <= 0) {
            combatScore -= 75e4;
          } else if (res.defenderLostAces >= 1) {
            combatScore += revealedOpJokers > 0 ? 135e3 : 45e3;
          } else {
            combatScore -= 55e4;
          }
        } else {
          let opVal = 0;
          for (let j = 0; j < opCards.length; j++) {
            opVal += opCards[j].rank === 0 ? 9e3 : rankPoints(opCards[j].rank) * 140;
          }
          let myVal = 0;
          for (let j = 0; j < myCards.length; j++) {
            myVal += myCards[j].rank === 0 ? 14e3 : rankPoints(myCards[j].rank) * 165;
          }
          let wasEnemyAceGuard = false;
          const ix = i / 7 | 0;
          const iy = i % 7;
          for (let dx = -2; dx <= 2 && !wasEnemyAceGuard; dx++) {
            const nx = ix + dx;
            if (nx < 0 || nx >= 7) continue;
            for (let dy = -2; dy <= 2 && !wasEnemyAceGuard; dy++) {
              if (dx === 0 && dy === 0) continue;
              const ny = iy + dy;
              if (ny < 0 || ny >= 7) continue;
              const nIdx = nx * 7 + ny;
              if (opBelief.tileAceProb[nIdx] >= 0.45) {
                wasEnemyAceGuard = true;
              }
            }
          }
          const guardLiquidationBonus = wasEnemyAceGuard ? 7500 : 0;
          const simplificationBonus = totalMyAcesBefore >= 2 && opBelief.unseenAces <= 1 ? 5200 : 0;
          combatScore += res.defenderLostAces * 155e3 + opVal - myVal - 800 + guardLiquidationBonus + simplificationBonus;
        }
        postBoard[i] = [];
      } else {
        lostMyAces += res.attackerLostAces;
        let myRankSum = 0;
        for (let j = 0; j < myCards.length; j++) {
          myRankSum += myCards[j].rank === 0 ? 14e3 : rankPoints(myCards[j].rank) * 190;
        }
        combatScore -= res.attackerLostAces * 55e4 + myCards.length * 5200 + myRankSum;
        postBoard[i] = opCards;
      }
    } else {
      if (attAces >= 2) {
        rule1KillSq[i] = 1;
        if (tileJokerProb >= 0.25) killedEnemyJokers++;
        if (revealedOpAces > 0) {
          killedEnemyAces += revealedOpAces;
        } else if (opBelief.unseenAces > 0 && tileAceProb >= 0.65) {
          killedEnemyAces += 1;
          killedUnrevealedEnemyAces += 1;
        }
        combatScore += (revealedOpAces > 0 ? revealedOpAces * 165e3 : tileAceProb * 88e3) + tileJokerProb * 32e3 + (attJokers >= 1 && tileJokerProb >= 0.25 ? 12e3 : 0) + opCards.length * 4400;
        postBoard[i] = revealAndUnlockSimCards(myCards);
      } else if (attAces === 1) {
        if (revealedOpJokers === 0 && (!opBelief.unseenJoker || tileJokerProb <= 0.03)) {
          if (revealedOpAces > 0) {
            killedEnemyAces += revealedOpAces;
          } else if (opBelief.unseenAces > 0 && tileAceProb >= 0.65) {
            killedEnemyAces += 1;
            killedUnrevealedEnemyAces += 1;
          }
          combatScore += (revealedOpAces > 0 ? revealedOpAces * 165e3 : tileAceProb * 9e4) + opCards.length * 4800 + (opCards.length >= 2 ? 3200 : 0);
          postBoard[i] = revealAndUnlockSimCards(myCards);
        } else if (totalMyAcesBefore >= 2 && revealedOpJokers >= 1 && opCards.length >= 2 && (revealedOpAces >= 1 || opCards.length >= 3 && tileAceProb >= 0.68)) {
          lostMyAces += 1;
          if (revealedOpAces > 0) {
            killedEnemyAces += revealedOpAces;
          } else {
            killedEnemyAces += 1;
            killedUnrevealedEnemyAces += 1;
          }
          combatScore += 42e3 + (revealedOpAces > 0 ? revealedOpAces * 95e3 : tileAceProb * 65e3);
          postBoard[i] = [];
        } else if (revealedOpJokers >= 1) {
          lostMyAces += 1;
          combatScore -= totalMyAcesBefore <= 1 ? 75e4 : 245e3;
          postBoard[i] = [];
        } else {
          const isGameWinningLastAceStrike = revealedOpAces > 0 && opBelief.unseenAces === 0 && tileJokerProb < 0.22;
          if (!isGameWinningLastAceStrike && totalMyAcesBefore <= 1 || tileJokerProb >= 0.14 && tileAceProb < 0.55) {
            combatScore -= 16e4;
            postBoard[i] = [];
          } else {
            if (revealedOpAces > 0 && tileJokerProb < 0.25) {
              killedEnemyAces += revealedOpAces;
            }
            combatScore += (revealedOpAces > 0 ? revealedOpAces * 155e3 : tileAceProb * 88e3) + (1 - tileJokerProb) * (opCards.length * 4200) - tileJokerProb * 95e3;
            postBoard[i] = revealAndUnlockSimCards(myCards);
          }
        }
      } else if (attJokers >= 1 && myCards.length === 1) {
        const y = i % 7;
        const opDepth = opFaction === 0 ? y : 6 - y;
        if (opCards.length === 1 && opDepth <= 1 && (tileAceProb >= 0.78 || tileAceProb >= 0.65 && opBelief.unseenAces === 1) && opBelief.unseenAces >= 1) {
          combatScore += tileAceProb * 82e3 - (1 - tileAceProb) * 28e3;
          postBoard[i] = [];
        } else {
          combatScore -= 65e3;
          postBoard[i] = opCards;
        }
      } else {
        const canSingleCardSnipeArmoredAce = opCards.length === 2 && (revealedOpAces >= 1 && attTotal >= 11 || opBelief.unseenAces > 0 && opBelief.tileAceProb[i] >= 0.45 && attTotal >= 12);
        if (revealedOpJokers >= 1) {
          combatScore -= 12e4;
          postBoard[i] = opCards;
        } else if (opCards.length >= 2 && myCards.length === 1 && attJokers === 0 && !canSingleCardSnipeArmoredAce) {
          combatScore -= 45e3;
          postBoard[i] = opCards;
        } else if (opCards.length >= 3 && myCards.length <= 2 && attAces === 0) {
          combatScore -= 58e3;
          postBoard[i] = opCards;
        } else {
          let knownDefPts = 0;
          let numUnrev = 0;
          for (let j = 0; j < opCards.length; j++) {
            if (opCards[j].rank !== -1) knownDefPts += rankPoints(opCards[j].rank);
            else numUnrev++;
          }
          const secondCourt = opBelief.secondMaxUnseenCourt || maxUnseenCourt;
          const avgCourt = opBelief.expectedUnseenCourt || 11;
          const maxDefIfAce = knownDefPts + 1 + (numUnrev <= 1 ? 0 : numUnrev === 2 ? maxUnseenCourt : maxUnseenCourt + secondCourt + (numUnrev - 3) * 11);
          const avgDefIfAce = knownDefPts + 1 + Math.max(0, numUnrev - 1) * avgCourt;
          let winGivenAce = 0;
          let tieGivenAce = 0;
          if (attTotal > maxDefIfAce) {
            winGivenAce = 1;
          } else if (attTotal === maxDefIfAce) {
            winGivenAce = numUnrev >= 2 ? 0.78 : 0;
            tieGivenAce = numUnrev >= 2 ? 0.22 : 1;
          } else if (attTotal > avgDefIfAce) {
            winGivenAce = 0.55;
            tieGivenAce = 0.15;
          }
          const pJoker = opBelief.unseenJoker ? tileJokerProb : 0;
          const pAce = revealedOpAces > 0 || opBelief.unseenAces <= 0 ? 0 : Math.min(1 - pJoker, opBelief.tileAceProb[i]);
          const pCourt = Math.max(0, 1 - pAce - pJoker);
          let winGivenCourt = 0;
          let tieGivenCourt = 0;
          const hc = opBelief.unseenHighCards;
          let reserveFilter = Math.round((opBelief.drawPileRemaining || 0) * 0.88);
          const filterLow = (cnt) => {
            if (cnt <= 0 || reserveFilter <= 0) return cnt;
            const rem = Math.min(cnt, reserveFilter);
            reserveFilter -= rem;
            return Math.max(cnt * 0.12, cnt - rem);
          };
          const eff9 = filterLow(hc["9"]);
          const eff10 = filterLow(hc["10"]);
          const effJ = filterLow(hc.J);
          const effQ = hc.Q;
          const effK = hc.K;
          const totC = effK + effQ + effJ + eff10 + eff9;
          if (numUnrev === 1) {
            if (totC > 0) {
              const opDepthForSingle = opFaction === 0 ? i % 7 : 6 - i % 7;
              const kMult = opDepthForSingle >= 3 ? 2.4 : 1;
              const qMult = opDepthForSingle >= 3 ? 1.8 : 1;
              const lowMult = opDepthForSingle >= 3 ? 0.55 : 1;
              const ranks = [
                [13, effK * kMult],
                [12, effQ * qMult],
                [11, effJ],
                [10, eff10 * lowMult],
                [9, eff9 * lowMult]
              ];
              let wTotC = 0;
              for (let rIdx = 0; rIdx < ranks.length; rIdx++) wTotC += ranks[rIdx][1];
              for (const [rk, count] of ranks) {
                if (count <= 0 || wTotC <= 0) continue;
                const defTot = knownDefPts + rk;
                if (attTotal > defTot) winGivenCourt += count / wTotC;
                else if (attTotal === defTot) tieGivenCourt += count / wTotC;
              }
            } else {
              winGivenCourt = attTotal > knownDefPts + 12 ? 1 : 0;
            }
          } else if (numUnrev === 2 && totC > 0.5) {
            const opDepthForStack = opFaction === 0 ? i % 7 : 6 - i % 7;
            const spearMult = opDepthForStack >= 2 ? 1.45 : 1.15;
            const ranks = [
              [13, effK * spearMult],
              [12, effQ * spearMult],
              [11, effJ],
              [10, eff10 * 0.75],
              [9, eff9 * 0.65]
            ];
            let pairWeightSum = 0;
            let winWeight = 0;
            let tieWeight = 0;
            for (let a = 0; a < ranks.length; a++) {
              const [r1, c1] = ranks[a];
              if (c1 <= 0) continue;
              for (let b = a; b < ranks.length; b++) {
                const [r2, c2] = ranks[b];
                if (c2 <= 0) continue;
                const w = a === b ? c1 * Math.max(0, c1 - 0.85) * 0.5 : c1 * c2;
                if (w <= 0) continue;
                pairWeightSum += w;
                const defTot = knownDefPts + r1 + r2;
                if (attTotal > defTot) winWeight += w;
                else if (attTotal === defTot) tieWeight += w;
              }
            }
            if (pairWeightSum > 0) {
              winGivenCourt = winWeight / pairWeightSum;
              tieGivenCourt = tieWeight / pairWeightSum;
            }
          } else {
            const opDepthForStack = opFaction === 0 ? i % 7 : 6 - i % 7;
            const stackBiasPerCard = opDepthForStack >= 2 ? 1.15 : 0;
            const maxDefCourt = knownDefPts + (numUnrev === 2 ? maxUnseenCourt + secondCourt : maxUnseenCourt + secondCourt + (numUnrev - 2) * 11);
            const avgDefCourt = knownDefPts + numUnrev * Math.min(12.6, avgCourt + stackBiasPerCard);
            const minDefCourt = knownDefPts + numUnrev * (opDepthForStack >= 2 ? 10.5 : 9);
            if (attTotal > maxDefCourt) {
              winGivenCourt = 1;
            } else if (attTotal === maxDefCourt) {
              winGivenCourt = 0.82;
              tieGivenCourt = 0.18;
            } else if (attTotal >= maxDefCourt - 1) {
              winGivenCourt = 0.58;
              tieGivenCourt = 0.22;
            } else if (attTotal > avgDefCourt) {
              winGivenCourt = 0.35;
              tieGivenCourt = 0.15;
            } else if (attTotal >= minDefCourt) {
              winGivenCourt = 0.12;
              tieGivenCourt = 0.08;
            }
          }
          const totalWinProb = pAce * winGivenAce + pCourt * winGivenCourt;
          const totalTieProb = pAce * tieGivenAce + pCourt * tieGivenCourt;
          const totalLossProb = Math.max(0, 1 - totalWinProb - totalTieProb);
          const opDepthOnSq = opFaction === 0 ? i % 7 : 6 - i % 7;
          const ix = i / 7 | 0;
          const iy = i % 7;
          let threatensMyAce = false;
          for (let a = 0; a < myAceSquaresBefore.length; a++) {
            const aSq = myAceSquaresBefore[a];
            const ax = aSq / 7 | 0;
            const ay = aSq % 7;
            const dToAce = Math.max(Math.abs(ix - ax), Math.abs(iy - ay));
            const aceRev = postBoard[aSq].some((c) => c.owner === myFaction && c.rank === 1 && c.revealed);
            if (dToAce <= 2 || dToAce === 3 && (aceRev || totalMyAcesBefore <= 1 || opDepthOnSq >= 4)) {
              threatensMyAce = true;
              break;
            }
          }
          const isHighProbJokerTrap = opBelief.unseenJoker && !threatensMyAce && opDepthOnSq <= 3 && attAces === 0 && (opCards.length === 1 && myCards.length >= 2 && pJoker >= (attJokers > 0 ? 0.2 : 0.36) && pAce < 0.35 || opCards.length === 2 && myCards.length >= 3 && pJoker >= 0.38 && pAce < 0.3);
          if (attJokers > 0 && (!threatensMyAce || opCards.length === 1) && (totalWinProb < 0.58 || pJoker >= 0.2 && pAce < 0.35)) {
            combatScore -= 68e3;
            postBoard[i] = opCards;
          } else if (isHighProbJokerTrap && pAce < 0.45) {
            combatScore -= 38e3;
            postBoard[i] = opCards;
          } else {
            const myMaterialAtRisk = myCards.length * 6400 + attTotal * 195 + (attJokers > 0 ? 18e3 : 0);
            const opExpectedMaterial = opCards.length * 4800 + Math.round(opCards.length * avgCourt * 150);
            const infoRevealValue = computeEnemyRevealInformationValue(
              i,
              numUnrev,
              pAce,
              pJoker,
              pCourt,
              myCards,
              attTotal,
              totalWinProb
            );
            let overcommitPenalty = 0;
            if (opCards.length === 1 && opBelief.unseenJoker && attAces === 0) {
              if (myCards.length >= 3) {
                overcommitPenalty = (myCards.length - 2) * 6500;
              }
              if (myCards.length >= 2 && pJoker >= 0.18 && pAce < 0.35) {
                overcommitPenalty += Math.round(pJoker * myMaterialAtRisk * (attJokers > 0 ? 1.35 : 0.85)) + (myCards.length - 1) * 6200;
              }
            }
            const safeInterceptorOnSingle = opCards.length >= 2 || myCards.length === 1 && attJokers === 0 || !opBelief.unseenJoker || pJoker < 0.18;
            const preEmptiveStackCrushBonus = (opCards.length >= 2 && totalWinProb >= 0.64 ? 9500 : 0) + ((threatensMyAce || opDepthOnSq >= 4) && safeInterceptorOnSingle && (totalWinProb >= 0.72 || opCards.length === 1 && myCards.length === 1 && totalWinProb + totalTieProb >= 0.65) ? 11500 : 0);
            const isLoneCourtAttacker = myCards.length === 1 && attAces === 0 && attJokers === 0;
            const backRowHunterBonus = opDepthOnSq <= 1 && (isLoneCourtAttacker ? pAce >= 0.58 && totalWinProb >= 0.72 : pAce >= 0.35 && totalWinProb >= 0.62) ? 11500 : 0;
            const effectiveAceProb = pAce >= 0.35 ? pAce : pAce * pAce * 1.6;
            const aceBountyScale = isLoneCourtAttacker && pAce < 0.62 ? Math.round(26e3 * totalWinProb) : totalWinProb >= 0.58 ? opBelief.unseenAces <= 1 ? 185e3 : 125e3 : 36e3;
            const unrevAceKillReward = effectiveAceProb * (winGivenAce + tieGivenAce * 0.85) * aceBountyScale;
            const revAceBountyScale = opBelief.unseenAces === 0 ? 22e4 : 155e3;
            const revAceKillReward = revealedOpAces * (totalWinProb + totalTieProb * 0.92) * revAceBountyScale;
            const expectedAceKillReward = revAceKillReward + unrevAceKillReward;
            const expectedCaptureReward = totalWinProb * opExpectedMaterial + totalTieProb * (opExpectedMaterial - myMaterialAtRisk - 1800);
            const expectedLossPenalty = totalLossProb * myMaterialAtRisk + overcommitPenalty;
            const jokerLockBonus = attJokers > 0 && totalWinProb >= 0.78 ? 8500 : 0;
            combatScore += expectedAceKillReward + expectedCaptureReward + infoRevealValue + jokerLockBonus + preEmptiveStackCrushBonus + backRowHunterBonus - expectedLossPenalty;
            if (totalWinProb >= 0.54 && totalWinProb >= totalLossProb + totalTieProb * 0.45) {
              if (totalWinProb >= 0.64) winningCombatsCount++;
              if (revealedOpAces > 0 && totalWinProb + totalTieProb >= 0.72) {
                killedEnemyAces += revealedOpAces;
              } else if (revealedOpAces === 0 && pAce >= 0.75 && winGivenAce + tieGivenAce >= 0.9) {
                killedEnemyAces += 1;
                killedUnrevealedEnemyAces += 1;
              }
              if (opCards.length === 1 && pAce < 0.42 && revealedOpAces === 0) {
                capturedLowBaitOnSq[i] = 1;
              }
              if (totalWinProb < 0.78) {
                combatScore -= Math.round((0.8 - totalWinProb) * myMaterialAtRisk * 0.32);
              }
              postBoard[i] = revealAndUnlockSimCards(myCards);
            } else if (totalWinProb + totalTieProb >= 0.58 && totalWinProb + totalTieProb > totalLossProb) {
              if (revealedOpAces > 0 && totalWinProb + totalTieProb >= 0.72) {
                killedEnemyAces += revealedOpAces;
              }
              if (totalWinProb >= 0.32) {
                if (opCards.length === 1 && pAce < 0.42 && revealedOpAces === 0) {
                  capturedLowBaitOnSq[i] = 1;
                }
                combatScore -= Math.round((1 - totalWinProb) * myMaterialAtRisk * 0.45);
                postBoard[i] = revealAndUnlockSimCards(myCards);
              } else {
                postBoard[i] = [];
              }
            } else {
              const revealedSurvivors = [];
              const survCourtRank = globalBeliefTracker.getSetupMass(opFaction, i) >= 0.35 ? Math.max(12, Math.round(opBelief.expectedSetupCourt || 12)) : Math.max(9, Math.min(13, Math.round(avgCourt)));
              for (let j = 0; j < opCards.length; j++) {
                const oc = opCards[j];
                revealedSurvivors.push({
                  owner: oc.owner,
                  name: oc.name,
                  rank: oc.rank !== -1 ? oc.rank : survCourtRank,
                  revealed: true,
                  locked: false
                });
              }
              postBoard[i] = revealedSurvivors;
            }
          }
        }
      }
    }
  }
  if (winningCombatsCount >= 2) {
    combatScore += (winningCombatsCount - 1) * 12500;
  }
  const remainingMyAces = [];
  let remainingOpRevealedAces = 0;
  let remainingOpUnrevealedCards = 0;
  for (let i = 0; i < 49; i++) {
    const t = postBoard[i];
    for (let j = 0; j < t.length; j++) {
      const c = t[j];
      if (c.owner === myFaction && c.rank === 1) {
        remainingMyAces.push(i);
      } else if (c.owner === opFaction) {
        if (c.rank === 1) remainingOpRevealedAces++;
        else if (c.rank === -1) remainingOpUnrevealedCards++;
      }
    }
  }
  if (remainingMyAces.length === 0) {
    return -1e6;
  }
  const totalOpAcesRemaining = remainingOpRevealedAces + Math.min(
    remainingOpUnrevealedCards,
    Math.max(0, opBelief.unseenAces - killedUnrevealedEnemyAces)
  );
  if (totalOpAcesRemaining === 0 && killedEnemyAces > 0) {
    return 1e6 + combatScore;
  }
  let threatPenalty = 0;
  const condemnedSq = new Uint8Array(49);
  const opMaxReachCards = new Uint8Array(49);
  const opMaxReachPts = new Int32Array(49);
  const opAceReachProb = new Float32Array(49);
  const opTwoTurnCards = new Uint8Array(49);
  const opTwoTurnPts = new Int32Array(49);
  const sqToDistMapIdx = new Int32Array(49).fill(-1);
  if (!isIntermediateStep) {
    const opUnitSq = [];
    const opUnitRank = [];
    const opUnitCanJoker = [];
    const opUnitCanAce = [];
    let numOpDistMaps = 0;
    for (let i = 0; i < 49; i++) {
      const t = postBoard[i];
      let hasOp = false;
      for (let j = 0; j < t.length; j++) {
        if (t[j].owner === opFaction) {
          hasOp = true;
          break;
        }
      }
      if (!hasOp) continue;
      const mapIdx = numOpDistMaps++;
      const dMap = OP_DIST_MAP_POOL[mapIdx] || new Int8Array(49);
      computeStepDistancesFast(postBoard, opFaction, i, dMap);
      sqToDistMapIdx[i] = mapIdx;
      const hasRevOpAceOnI = t.some((c) => c.owner === opFaction && c.rank === 1);
      const hasRevOpJkrOnI = t.some((c) => c.owner === opFaction && c.rank === 0);
      for (let j = 0; j < t.length; j++) {
        const c = t[j];
        if (c.owner !== opFaction) continue;
        const isUnrev = c.rank === -1 && !c.revealed;
        opUnitSq.push(i);
        opUnitRank.push(c.rank);
        opUnitCanJoker.push(
          c.rank === 0 || isUnrev && !hasRevOpJkrOnI && opBelief.tileJokerProb[i] > 0.2
        );
        opUnitCanAce.push(
          c.rank === 1 || isUnrev && !hasRevOpAceOnI && opBelief.unseenAces > 0 && (opBelief.tileAceProb[i] >= 0.08 || globalBeliefTracker.canSquareHoldSetupAce(opFaction, i))
        );
      }
    }
    const numOpUnits = opUnitSq.length;
    const expectedUnrevCourt = Math.round(opBelief.expectedUnseenCourt || 11);
    const secondUnrevCourtGlobal = opBelief.secondMaxUnseenCourt || expectedUnrevCourt;
    for (let sq = 0; sq < 49; sq++) {
      let c1 = 0;
      let c2 = 0;
      let c3 = 0;
      let c4 = 0;
      let t1_0 = 0;
      let t1_1 = 0;
      let t1_2 = 0;
      let t2_0 = 0;
      let t2_1 = 0;
      let t2_2 = 0;
      let t3_0 = 0;
      let t3_1 = 0;
      let t4_0 = 0;
      let maxPAce = 0;
      let noAceReachProb = 1;
      for (let u = 0; u < numOpUnits; u++) {
        const uSq = opUnitSq[u];
        const d = OP_DIST_MAP_POOL[sqToDistMapIdx[uSq]][sq];
        if (d < 1 || d > 4) continue;
        const r = opUnitRank[u];
        const pts = r !== -1 ? rankPoints(r) : d === 1 && t1_0 === 0 ? maxUnseenCourt : d <= 2 ? secondUnrevCourtGlobal : expectedUnrevCourt;
        if (d <= 3) {
          if (r === 1) {
            maxPAce = 1;
            noAceReachProb = 0;
          } else if (opUnitCanAce[u]) {
            const pA = opBelief.tileAceProb[uSq];
            const wA = d === 1 ? pA : d === 2 ? pA * 0.85 : pA * 0.6;
            if (wA > maxPAce) maxPAce = wA;
            noAceReachProb *= 1 - Math.min(0.9, wA * 0.65);
          }
        }
        if (d === 1) {
          c1++;
          if (pts >= t1_0) {
            t1_2 = t1_1;
            t1_1 = t1_0;
            t1_0 = pts;
          } else if (pts >= t1_1) {
            t1_2 = t1_1;
            t1_1 = pts;
          } else if (pts > t1_2) {
            t1_2 = pts;
          }
        } else if (d === 2) {
          c2++;
          if (pts >= t2_0) {
            t2_2 = t2_1;
            t2_1 = t2_0;
            t2_0 = pts;
          } else if (pts >= t2_1) {
            t2_2 = t2_1;
            t2_1 = pts;
          } else if (pts > t2_2) {
            t2_2 = pts;
          }
        } else if (d === 3) {
          c3++;
          if (pts >= t3_0) {
            t3_1 = t3_0;
            t3_0 = pts;
          } else if (pts > t3_1) {
            t3_1 = pts;
          }
        } else {
          c4++;
          if (pts > t4_0) t4_0 = pts;
        }
      }
      const maxCards = c1 >= 3 ? 3 : c1 >= 2 || c1 >= 1 && c2 >= 1 ? 2 : c1 + c2 + c3 >= 1 ? 1 : 0;
      const m1 = Math.max(t1_0, t2_0, t3_0);
      const m2 = t1_0 > 0 ? t1_0 + Math.max(t1_1, t2_0) : 0;
      const m3 = t1_0 > 0 && t1_1 > 0 && t1_2 > 0 ? t1_0 + t1_1 + t1_2 : 0;
      const oneTurnPts = Math.max(m1, m2, m3);
      opMaxReachCards[sq] = maxCards;
      opMaxReachPts[sq] = oneTurnPts;
      opAceReachProb[sq] = Math.max(maxPAce, 1 - noAceReachProb);
      let d12_0 = 0;
      let d12_1 = 0;
      let d12_2 = 0;
      const d12Arr = [t1_0, t1_1, t1_2, t2_0, t2_1, t2_2];
      for (let k = 0; k < 6; k++) {
        const v = d12Arr[k];
        if (v <= 0) continue;
        if (v >= d12_0) {
          d12_2 = d12_1;
          d12_1 = d12_0;
          d12_0 = v;
        } else if (v >= d12_1) {
          d12_2 = d12_1;
          d12_1 = v;
        } else if (v > d12_2) {
          d12_2 = v;
        }
      }
      const two1 = Math.max(oneTurnPts, t4_0);
      const two2 = Math.max(
        d12_0 + d12_1,
        d12_0 > 0 && t3_0 > 0 ? d12_0 + t3_0 : 0,
        t3_0 > 0 && t3_1 > 0 ? t3_0 + t3_1 : 0,
        t1_0 > 0 && t4_0 > 0 ? t1_0 + t4_0 : 0
      );
      const two3 = Math.max(
        d12_0 + d12_1 + d12_2,
        t1_0 > 0 && t1_1 > 0 ? t1_0 + t1_1 + Math.max(t3_0, t4_0) : 0,
        t1_0 > 0 && t2_0 > 0 && t3_0 > 0 ? t1_0 + t2_0 + t3_0 : 0
      );
      const two4 = Math.max(
        t1_0 > 0 && t1_1 > 0 && t1_2 > 0 && Math.max(t2_0, t3_0) > 0 ? t1_0 + t1_1 + t1_2 + Math.max(t2_0, t3_0) : 0,
        t1_0 > 0 && t1_1 > 0 && t2_0 > 0 && t2_1 > 0 ? t1_0 + t1_1 + t2_0 + t2_1 : 0
      );
      opTwoTurnPts[sq] = Math.max(two1, two2, two3, two4);
      opTwoTurnCards[sq] = two4 > 0 ? 4 : two3 > 0 || c1 + c2 >= 3 ? 3 : two2 > 0 || c1 + c2 + c3 >= 2 ? 2 : c1 + c2 + c3 + c4 >= 1 ? 1 : 0;
    }
    let aceAndJokerThreatPenalty = 0;
    let firstThreatenedMyAceDist = 99;
    const nonAceStackThreats = [];
    for (let sq = 0; sq < 49; sq++) {
      const t = postBoard[sq];
      let myLen = 0;
      let myAcesOnSq = 0;
      let myJokersOnSq = 0;
      let myRevealedJoker = false;
      let myDefTotal = 0;
      for (let j = 0; j < t.length; j++) {
        const c = t[j];
        if (c.owner === myFaction) {
          myLen++;
          if (c.rank === 1) myAcesOnSq++;
          else if (c.rank === 0) {
            myJokersOnSq++;
            if (c.revealed) myRevealedJoker = true;
          }
          myDefTotal += rankPoints(c.rank);
        }
      }
      if (myLen === 0) continue;
      let top1_0 = 0;
      let top1_1 = 0;
      let top1_2 = 0;
      let top2_0 = 0;
      let top2_1 = 0;
      let top3_0 = 0;
      let allCounterCardsRevealed = true;
      let opHasJokerAtD1 = false;
      const reachAceCands = [];
      let canKillOurStack = false;
      let killedByEnemyAce = false;
      let opponentSurvivesCounter = false;
      let canKillWithGuaranteedCard = false;
      let unrevealedAceThreatWeight = 0;
      let unrevealedAceNoHitProb = 1;
      let minUnrevAceDist = 99;
      let minKillDist = 99;
      const seenAceCandCountOnSq = new Int32Array(49);
      const seenUnrevAceThreatOrigin = new Uint8Array(49);
      for (let u = 0; u < numOpUnits; u++) {
        const d = OP_DIST_MAP_POOL[sqToDistMapIdx[opUnitSq[u]]][sq];
        if (d < 1 || d > 3) continue;
        const r = opUnitRank[u];
        const secondUnrevCourt = opBelief.secondMaxUnseenCourt || expectedUnrevCourt;
        const uSetupMass = globalBeliefTracker.getSetupMass(opFaction, opUnitSq[u]);
        const isPureReserveSpawn = uSetupMass < 0.25 && myAcesOnSq === 0;
        const reserveMaxPts = Math.min(11, maxUnseenCourt);
        const reserveExpectedPts = Math.min(
          11,
          Math.max(9, Math.round(opBelief.expectedReserveCourt || 10))
        );
        const pts = r !== -1 ? rankPoints(r) : myAcesOnSq > 0 ? maxUnseenCourt : isPureReserveSpawn ? d === 1 && top1_0 === 0 ? reserveMaxPts : reserveExpectedPts : d === 1 && top1_0 === 0 ? maxUnseenCourt : d <= 2 ? secondUnrevCourt : expectedUnrevCourt;
        if (d === 1 && (r === 0 || opUnitCanJoker[u])) {
          opHasJokerAtD1 = true;
        }
        const uSq = opUnitSq[u];
        const uDepth = opFaction === 0 ? uSq % 7 : 6 - uSq % 7;
        const maxAcesFromUSq = uSetupMass >= 1.35 || myJokersOnSq > 0 && postBoard[uSq].length >= 2 && uSetupMass >= 0.9 ? 2 : 1;
        if (r === 1 || opUnitCanAce[u] && (opBelief.tileAceProb[uSq] >= (myJokersOnSq > 0 ? 0.18 : 0.34) || uDepth <= 1 && opBelief.tileAceProb[uSq] >= 0.2) && seenAceCandCountOnSq[uSq] < maxAcesFromUSq) {
          seenAceCandCountOnSq[uSq]++;
          reachAceCands.push({
            d,
            pAce: r === 1 ? 1 : Math.max(opBelief.tileAceProb[uSq], myJokersOnSq > 0 && uSetupMass >= 0.95 ? 0.38 : 0)
          });
        }
        if (r === 1) {
          if (myJokersOnSq === 0) {
            canKillOurStack = true;
            killedByEnemyAce = true;
            opponentSurvivesCounter = true;
            canKillWithGuaranteedCard = true;
            if (d < minKillDist) minKillDist = d;
          } else if (myAcesOnSq > 0) {
            canKillOurStack = true;
            killedByEnemyAce = true;
            opponentSurvivesCounter = false;
            canKillWithGuaranteedCard = true;
            if (d < minKillDist) minKillDist = d;
          }
        } else if (opUnitCanAce[u]) {
          const pAce = opBelief.tileAceProb[opUnitSq[u]];
          if (pAce >= 0.16) {
            const distFactor = d === 1 ? 1 : d === 2 ? 0.76 : 0.45;
            const w = Math.min(0.92, distFactor * pAce);
            if (!seenUnrevAceThreatOrigin[opUnitSq[u]]) {
              seenUnrevAceThreatOrigin[opUnitSq[u]] = 1;
              unrevealedAceNoHitProb *= 1 - w;
              unrevealedAceThreatWeight = Math.max(unrevealedAceThreatWeight, 1 - unrevealedAceNoHitProb);
            } else {
              unrevealedAceThreatWeight = Math.max(unrevealedAceThreatWeight, w);
            }
            if (d < minUnrevAceDist) minUnrevAceDist = d;
          }
        }
        if (myJokersOnSq === 0) {
          if (myDefTotal === 1 && (r === 0 || opUnitCanJoker[u])) {
            canKillOurStack = true;
            if (r === 0) canKillWithGuaranteedCard = true;
            if (d < minKillDist) minKillDist = d;
          }
        }
        if (r === -1) allCounterCardsRevealed = false;
        if (d === 1) {
          if (pts >= top1_0) {
            top1_2 = top1_1;
            top1_1 = top1_0;
            top1_0 = pts;
          } else if (pts >= top1_1) {
            top1_2 = top1_1;
            top1_1 = pts;
          } else if (pts > top1_2) {
            top1_2 = pts;
          }
        } else if (d === 2) {
          if (pts >= top2_0) {
            top2_1 = top2_0;
            top2_0 = pts;
          } else if (pts > top2_1) {
            top2_1 = pts;
          }
        } else if (d === 3) {
          if (pts > top3_0) top3_0 = pts;
        }
      }
      let twoAceOverwhelmCred = 0;
      if (myJokersOnSq > 0 && totalOpAcesRemaining >= 2 && reachAceCands.length >= 2) {
        reachAceCands.sort((a, b) => a.d - b.d || b.pAce - a.pAce);
        if (reachAceCands[0].d + reachAceCands[1].d <= 3) {
          canKillOurStack = true;
          opponentSurvivesCounter = true;
          twoAceOverwhelmCred = Math.min(
            1,
            Math.sqrt(reachAceCands[0].pAce * reachAceCands[1].pAce) * 1.35
          );
          if (remainingOpRevealedAces >= 2) {
            canKillWithGuaranteedCard = true;
            twoAceOverwhelmCred = 1;
          }
        }
      }
      const max1 = Math.max(top1_0, top2_0, top3_0);
      const max2 = top1_0 > 0 ? top1_0 + Math.max(top1_1, top2_0) : 0;
      const max3 = top1_0 > 0 && top1_1 > 0 && top1_2 > 0 ? top1_0 + top1_1 + top1_2 : 0;
      const maxReachableOppPts = Math.max(max1, max2, max3);
      if (myJokersOnSq === 0 && maxReachableOppPts >= myDefTotal) {
        canKillOurStack = true;
        if (top1_0 >= myDefTotal || max2 >= myDefTotal || max3 >= myDefTotal) {
          minKillDist = Math.min(minKillDist, 1);
        } else if (top2_0 >= myDefTotal) {
          minKillDist = Math.min(minKillDist, 2);
        } else {
          minKillDist = Math.min(minKillDist, 3);
        }
        if (maxReachableOppPts > myDefTotal) {
          opponentSurvivesCounter = true;
        }
        const guaranteedByCardCountDominance = myDefTotal <= 17 && opMaxReachCards[sq] >= 2 && !opHasJokerAtD1 || myLen === 2 && myDefTotal <= 26 && opMaxReachCards[sq] >= 3 && !opHasJokerAtD1;
        if (allCounterCardsRevealed || guaranteedByCardCountDominance) {
          canKillWithGuaranteedCard = true;
        }
      }
      const myStackMaterial = myLen * 6400 + myDefTotal * 195;
      const sx = sq / 7 | 0;
      const sy = sq % 7;
      let fTop1_0 = 0;
      let fTop1_1 = 0;
      let fTop1_2 = 0;
      let fTop2_0 = 0;
      let fTop2_1 = 0;
      let fTop3_0 = 0;
      let adjFriendlyAces = 0;
      let fAceDist0 = 99;
      let fAceDist1 = 99;
      let fJokerDist = 99;
      let hasAvengerWithin3 = false;
      for (let oSq = 0; oSq < 49; oSq++) {
        if (oSq === sq) continue;
        const nt = postBoard[oSq];
        if (nt.length === 0) continue;
        const nx = oSq / 7 | 0;
        const ny = oSq % 7;
        const dToSq = Math.max(Math.abs(sx - nx), Math.abs(sy - ny));
        if (dToSq > 3) continue;
        const oHasMyAce = nt.some((c) => c.owner === myFaction && c.rank === 1);
        const oMyCnt = nt.filter((c) => c.owner === myFaction).length;
        const oAceThreatened = oHasMyAce && (opAceReachProb[oSq] >= 0.22 || opMaxReachCards[oSq] >= 1);
        for (let k = 0; k < nt.length; k++) {
          const fc = nt[k];
          if (fc.owner !== myFaction) continue;
          hasAvengerWithin3 = true;
          if (fc.rank === 1) {
            if (dToSq === 1) adjFriendlyAces++;
            if (dToSq <= fAceDist0) {
              fAceDist1 = fAceDist0;
              fAceDist0 = dToSq;
            } else if (dToSq < fAceDist1) {
              fAceDist1 = dToSq;
            }
          } else if (fc.rank === 0) {
            if (dToSq < fJokerDist) fJokerDist = dToSq;
          } else {
            if (oAceThreatened && oMyCnt <= 2) continue;
            const pts = rankPoints(fc.rank);
            if (dToSq === 1) {
              if (pts >= fTop1_0) {
                fTop1_2 = fTop1_1;
                fTop1_1 = fTop1_0;
                fTop1_0 = pts;
              } else if (pts >= fTop1_1) {
                fTop1_2 = fTop1_1;
                fTop1_1 = pts;
              } else if (pts > fTop1_2) {
                fTop1_2 = pts;
              }
            } else if (dToSq === 2) {
              if (pts >= fTop2_0) {
                fTop2_1 = fTop2_0;
                fTop2_0 = pts;
              } else if (pts > fTop2_1) {
                fTop2_1 = pts;
              }
            } else if (dToSq === 3) {
              if (pts > fTop3_0) fTop3_0 = pts;
            }
          }
        }
      }
      const avMax1 = Math.max(fTop1_0, fTop2_0, fTop3_0);
      const avMax2 = fTop1_0 > 0 ? fTop1_0 + Math.max(fTop1_1, fTop2_0) : 0;
      const avMax3 = fTop1_0 > 0 && fTop1_1 > 0 && fTop1_2 > 0 ? fTop1_0 + fTop1_1 + fTop1_2 : 0;
      const avMaxReachPts = Math.max(avMax1, avMax2, avMax3);
      const reinforceCap = Math.max(0, 4 - myLen);
      const myReinforcePts = reinforceCap === 0 ? 0 : reinforceCap === 1 ? avMax1 : reinforceCap === 2 ? Math.max(avMax1, avMax2) : avMaxReachPts;
      const enemyCapturesWithMultiStack = max2 >= myDefTotal && max1 < myDefTotal;
      const minEnemyCommitPts = max1 >= myDefTotal ? max1 : max2 >= myDefTotal ? max2 : Math.max(myDefTotal, max3);
      const hasSpareAceAvenger = !opHasJokerAtD1 && fAceDist0 <= 3 && remainingMyAces.length > myAcesOnSq;
      const hasCrossfireAvenger = adjFriendlyAces >= 1 || fAceDist0 + fAceDist1 <= 3 || hasSpareAceAvenger || !opHasJokerAtD1 && avMaxReachPts >= minEnemyCommitPts && avMaxReachPts >= 12;
      if (canKillOurStack) {
        if (myAcesOnSq > 0) {
          const isLastAce = remainingMyAces.length <= myAcesOnSq;
          const aceIsRevealed = t.some((c) => c.owner === myFaction && c.rank === 1 && c.revealed);
          const aceDepth = myFaction === 0 ? sy : 6 - sy;
          const tieOnlyDiscount = !isLastAce && !opponentSurvivesCounter && !killedByEnemyAce && myLen >= 2 ? 0.56 : 1;
          const armorDefenseCredit = !isLastAce && !killedByEnemyAce && myJokersOnSq === 0 && myLen >= 2 ? Math.min(20, myDefTotal - 1) * 3600 : 0;
          let rawAcePen = 0;
          if (minKillDist === 1) {
            condemnedSq[sq] = 1;
            rawAcePen = Math.round(
              ((isLastAce ? 65e4 : 145e3 * myAcesOnSq) + 85e3 + (opHasJokerAtD1 ? 45e3 : 0)) * tieOnlyDiscount
            ) - armorDefenseCredit;
          } else if (minKillDist === 2) {
            condemnedSq[sq] = 1;
            if (aceIsRevealed || canKillWithGuaranteedCard) {
              rawAcePen = Math.round(
                ((isLastAce ? 58e4 : 128e3 * myAcesOnSq) + 35e3) * tieOnlyDiscount
              ) - armorDefenseCredit;
            } else {
              rawAcePen = Math.round((isLastAce ? 155e3 : 52e3 * myAcesOnSq) * tieOnlyDiscount) - (hasCrossfireAvenger && !isLastAce ? 12e3 : 0) - armorDefenseCredit;
            }
          } else {
            if (aceIsRevealed || canKillWithGuaranteedCard) {
              condemnedSq[sq] = 1;
              rawAcePen = Math.round((isLastAce ? 54e4 : 115e3 * myAcesOnSq) * tieOnlyDiscount) - armorDefenseCredit;
            } else if (myLen === 1) {
              if (aceDepth >= 1) {
                condemnedSq[sq] = 1;
                rawAcePen = isLastAce ? 32e4 : 95e3;
              } else {
                rawAcePen = isLastAce ? 48e3 : killedByEnemyAce ? 18e3 : hasCrossfireAvenger ? 2200 : 6500;
              }
            } else {
              rawAcePen = Math.round((isLastAce ? 95e3 : 38e3 * myAcesOnSq) * tieOnlyDiscount) - Math.round(armorDefenseCredit * 0.45);
            }
          }
          if (unrevealedAceThreatWeight > 0 && (minUnrevAceDist <= 3 || aceIsRevealed || myJokersOnSq > 0)) {
            if (minUnrevAceDist <= 2 && unrevealedAceThreatWeight >= 0.22 || minUnrevAceDist === 3 && (unrevealedAceThreatWeight >= 0.3 || myLen >= 2 || isLastAce)) {
              condemnedSq[sq] = 1;
            }
            const jokerOnAceMult = myJokersOnSq > 0 ? 1.45 : myLen >= 2 ? 1.25 : 1;
            const distScale = minUnrevAceDist <= 2 ? 1 : aceIsRevealed || myLen >= 2 ? 0.85 : 0.45;
            const law3UnrevAcePen = Math.round(
              (isLastAce ? 195e3 : 92e3 * myAcesOnSq) * unrevealedAceThreatWeight * jokerOnAceMult * distScale
            );
            if (law3UnrevAcePen > rawAcePen) {
              rawAcePen = law3UnrevAcePen;
            }
          }
          if (rawAcePen > 0) {
            if (isLastAce || firstThreatenedMyAceDist === 99) {
              firstThreatenedMyAceDist = minKillDist;
              aceAndJokerThreatPenalty += Math.max(4e3, rawAcePen);
            } else if (firstThreatenedMyAceDist + minKillDist <= 3) {
              aceAndJokerThreatPenalty += Math.max(4e3, rawAcePen);
            } else {
              aceAndJokerThreatPenalty += Math.round(Math.max(4e3, rawAcePen) * 0.25);
            }
          }
        } else if (myJokersOnSq > 0) {
          if (canKillWithGuaranteedCard || twoAceOverwhelmCred >= 0.34) {
            condemnedSq[sq] = 1;
            const jokerStackVal = myStackMaterial + 18e3;
            aceAndJokerThreatPenalty += Math.round(
              jokerStackVal * (canKillWithGuaranteedCard ? 1 : Math.max(0.62, twoAceOverwhelmCred))
            );
          } else {
            aceAndJokerThreatPenalty += 2200;
          }
        } else if (opponentSurvivesCounter) {
          const overwhelmedByThreeAtD1 = top1_0 > 0 && top1_1 > 0 && top1_2 > 0 && top1_0 + top1_1 + top1_2 > myDefTotal;
          const multiCardConvergenceAtD1 = top1_0 > 0 && top1_1 > 0 && top1_0 + top1_1 > myDefTotal;
          if (canKillWithGuaranteedCard || myLen === 1 || overwhelmedByThreeAtD1 || multiCardConvergenceAtD1) {
            condemnedSq[sq] = 1;
          }
          let pen = canKillWithGuaranteedCard || overwhelmedByThreeAtD1 ? Math.round(
            myStackMaterial * (overwhelmedByThreeAtD1 && !canKillWithGuaranteedCard ? 0.92 : 1)
          ) : multiCardConvergenceAtD1 ? Math.round(myStackMaterial * 0.78) : myLen >= 2 && myDefTotal >= 25 ? Math.round(myStackMaterial * 0.56) : myLen >= 2 && myDefTotal === 24 ? Math.round(myStackMaterial * 0.72) : Math.round(myStackMaterial * 0.88);
          if (hasCrossfireAvenger) {
            pen = Math.round(pen * 0.68);
          }
          if (capturedLowBaitOnSq[sq] === 1) {
            if (myLen >= 2 && myDefTotal >= 20) {
              pen += 14500;
              condemnedSq[sq] = 1;
            } else if (myLen === 1 && myDefTotal >= 11) {
              pen += opMaxReachCards[sq] >= 2 ? 15500 : 6800;
              condemnedSq[sq] = 1;
            }
          } else if (myLen === 1 && myDefTotal >= 12 && opMaxReachCards[sq] >= 2) {
            pen += 6400;
            condemnedSq[sq] = 1;
          }
          if (condemnedSq[sq] === 1) {
            for (let a = 0; a < remainingMyAces.length; a++) {
              const aSq = remainingMyAces[a];
              if (aSq === sq) continue;
              const ax = aSq / 7 | 0;
              const ay = aSq % 7;
              const dSqToAce = Math.max(Math.abs(sx - ax), Math.abs(sy - ay));
              const aTile = postBoard[aSq];
              const myCntOnAce = aTile.filter((c) => c.owner === myFaction).length;
              if (myCntOnAce === 1 && dSqToAce <= 3 || myCntOnAce >= 2 && dSqToAce <= 1 && (opAceReachProb[sq] >= 0.35 || opMaxReachPts[sq] >= 14)) {
                pen += remainingMyAces.length === 1 ? 48e3 : 22e3;
                break;
              }
            }
          }
          if (myLen >= 2 && myJokersOnSq === 0 && minUnrevAceDist <= 2 && unrevealedAceThreatWeight > 0) {
            const stackIsRevealed = t.every((c) => c.owner !== myFaction || c.revealed);
            const baitMult = capturedLowBaitOnSq[sq] === 1 ? 1.75 : stackIsRevealed ? 1.3 : hasAvengerWithin3 ? 0.82 : 1;
            const baseScale = minUnrevAceDist === 1 ? 0.85 : 0.62;
            const unrevAcePen = Math.round(
              myStackMaterial * baseScale * baitMult * unrevealedAceThreatWeight + (capturedLowBaitOnSq[sq] === 1 ? 14500 * unrevealedAceThreatWeight : 0)
            );
            if (minUnrevAceDist === 1 && unrevealedAceThreatWeight >= 0.3 || minUnrevAceDist <= 2 && unrevealedAceThreatWeight >= 0.38 && !hasAvengerWithin3 || minUnrevAceDist <= 2 && unrevealedAceThreatWeight >= 0.48 || capturedLowBaitOnSq[sq] === 1 && unrevealedAceThreatWeight >= 0.25) {
              condemnedSq[sq] = 1;
            }
            if (unrevAcePen > pen) pen = unrevAcePen;
          }
          nonAceStackThreats.push(pen);
        } else {
          const minOppCardsToTie = max1 >= myDefTotal ? 1 : max2 >= myDefTotal ? 2 : 3;
          const oppSacrificeVal = minOppCardsToTie * 4400 + myDefTotal * 140;
          let pen = Math.max(800, myStackMaterial - oppSacrificeVal + 800);
          if (myLen >= 2 && myJokersOnSq === 0 && minUnrevAceDist <= 2 && unrevealedAceThreatWeight > 0) {
            const stackIsRevealed = t.every((c) => c.owner !== myFaction || c.revealed);
            const baitMult = capturedLowBaitOnSq[sq] === 1 ? 1.75 : stackIsRevealed ? 1.3 : hasAvengerWithin3 ? 0.82 : 1;
            const baseScale = minUnrevAceDist === 1 ? 0.85 : 0.62;
            const unrevAcePen = Math.round(
              myStackMaterial * baseScale * baitMult * unrevealedAceThreatWeight + (capturedLowBaitOnSq[sq] === 1 ? 14500 * unrevealedAceThreatWeight : 0)
            );
            if (minUnrevAceDist === 1 && unrevealedAceThreatWeight >= 0.3 || minUnrevAceDist <= 2 && unrevealedAceThreatWeight >= 0.38 && !hasAvengerWithin3 || minUnrevAceDist <= 2 && unrevealedAceThreatWeight >= 0.48 || capturedLowBaitOnSq[sq] === 1 && unrevealedAceThreatWeight >= 0.25) {
              condemnedSq[sq] = 1;
            }
            if (unrevAcePen > pen) pen = unrevAcePen;
          }
          nonAceStackThreats.push(pen);
        }
      } else if (unrevealedAceThreatWeight > 0) {
        if (myAcesOnSq > 0) {
          const isLastAce = remainingMyAces.length <= myAcesOnSq;
          const aceIsRevealed = t.some((c) => c.owner === myFaction && c.rank === 1 && c.revealed);
          if (minUnrevAceDist <= 3 || aceIsRevealed || myJokersOnSq > 0) {
            if (minUnrevAceDist <= 2 && unrevealedAceThreatWeight >= 0.22 || minUnrevAceDist === 3 && unrevealedAceThreatWeight >= 0.32) {
              condemnedSq[sq] = 1;
            }
            const jokerOnAceMult = myJokersOnSq > 0 ? 1.45 : 1;
            const distScale = minUnrevAceDist <= 2 ? 1 : aceIsRevealed ? 0.85 : 0.55;
            aceAndJokerThreatPenalty += Math.round(
              (isLastAce ? 195e3 : 88e3 * myAcesOnSq) * unrevealedAceThreatWeight * jokerOnAceMult * distScale
            );
          }
        } else if (myJokersOnSq > 0 && myLen === 1) {
          aceAndJokerThreatPenalty += Math.round(24e3 * unrevealedAceThreatWeight);
        } else if (myJokersOnSq > 0 && myLen >= 2 && totalOpAcesRemaining >= 2 && minUnrevAceDist <= 2) {
          aceAndJokerThreatPenalty += Math.round(
            (remainingMyAces.length <= 1 ? 14500 : 8500) * unrevealedAceThreatWeight
          );
        } else if (myLen === 1 && myJokersOnSq === 0) {
          nonAceStackThreats.push(Math.round(myStackMaterial * 0.85 * unrevealedAceThreatWeight));
        } else if (myLen >= 2 && myJokersOnSq === 0 && minUnrevAceDist <= 2) {
          const stackIsRevealed = t.every((c) => c.owner !== myFaction || c.revealed);
          const baitMult = capturedLowBaitOnSq[sq] === 1 ? 1.75 : stackIsRevealed ? 1.3 : hasAvengerWithin3 ? 0.82 : 1;
          const baseScale = minUnrevAceDist === 1 ? 0.88 : 0.65;
          if (minUnrevAceDist === 1 && unrevealedAceThreatWeight >= 0.3 || minUnrevAceDist <= 2 && unrevealedAceThreatWeight >= 0.38 && !hasAvengerWithin3 || minUnrevAceDist <= 2 && unrevealedAceThreatWeight >= 0.48 || capturedLowBaitOnSq[sq] === 1 && unrevealedAceThreatWeight >= 0.25) {
            condemnedSq[sq] = 1;
          }
          nonAceStackThreats.push(
            Math.round(
              myStackMaterial * baseScale * baitMult * unrevealedAceThreatWeight + (capturedLowBaitOnSq[sq] === 1 ? 14500 * unrevealedAceThreatWeight : 0)
            )
          );
        }
      } else if (myAcesOnSq > 0 && myJokersOnSq === 0 && (top2_0 > 0 && top2_1 > 0 && top2_0 + top2_1 >= myDefTotal || opTwoTurnPts[sq] >= myDefTotal)) {
        const isLastAce = remainingMyAces.length <= myAcesOnSq;
        const unreinforceableTwoTurnSiege = opTwoTurnPts[sq] >= myDefTotal + myReinforcePts && fJokerDist > 2;
        if (unreinforceableTwoTurnSiege) {
          aceAndJokerThreatPenalty += isLastAce ? 46e3 : 26e3;
        } else {
          aceAndJokerThreatPenalty += isLastAce ? 24e3 : 13500;
        }
      } else if (myLen >= 2 && myAcesOnSq === 0 && myJokersOnSq === 0 && opTwoTurnPts[sq] > myDefTotal + myReinforcePts && opTwoTurnCards[sq] >= myLen + 1 && fAceDist0 > 3 && fJokerDist > 2) {
        nonAceStackThreats.push(Math.round(myStackMaterial * 0.22));
      }
    }
    if (nonAceStackThreats.length > 1) {
      nonAceStackThreats.sort((a, b) => b - a);
    }
    threatPenalty = aceAndJokerThreatPenalty + (nonAceStackThreats[0] || 0) + Math.round((nonAceStackThreats[1] || 0) * 0.85) + Math.round((nonAceStackThreats[2] || 0) * 0.65);
  } else {
    for (let a = 0; a < remainingMyAces.length; a++) {
      const aSq = remainingMyAces[a];
      const ax = aSq / 7 | 0;
      const ay = aSq % 7;
      const aTile = postBoard[aSq];
      const aDepth = myFaction === 0 ? ay : 6 - ay;
      let myDefPts = 0;
      let myCntOnAce = 0;
      let myHasJoker = false;
      let aceIsRev = false;
      for (let k = 0; k < aTile.length; k++) {
        if (aTile[k].owner === myFaction) {
          myCntOnAce++;
          if (aTile[k].rank === 0) myHasJoker = true;
          if (aTile[k].rank === 1 && aTile[k].revealed) aceIsRev = true;
          myDefPts += rankPoints(aTile[k].rank);
        }
      }
      const isCamouflagedHomeAce = !aceIsRev && aDepth === 0 && myCntOnAce === 1 && remainingMyAces.length >= 2;
      let canEnemyReachAndKillAce = false;
      let d1EnemyPts = 0;
      let d2BestEnemyPts = 0;
      for (let eSq = 0; eSq < 49; eSq++) {
        const eTile = postBoard[eSq];
        if (eTile.length === 0) continue;
        const ex = eSq / 7 | 0;
        const ey = eSq % 7;
        const dCheb = Math.max(Math.abs(ax - ex), Math.abs(ay - ey));
        if (dCheb < 1 || dCheb > 3) continue;
        let d = 99;
        if (dCheb === 1) {
          d = 1;
        } else if (dCheb === 2) {
          for (let dx1 = -1; dx1 <= 1 && d > 2; dx1++) {
            const mx1 = ex + dx1;
            if (mx1 < 0 || mx1 >= 7 || Math.abs(mx1 - ax) > 1) continue;
            for (let dy1 = -1; dy1 <= 1; dy1++) {
              if (dx1 === 0 && dy1 === 0) continue;
              const my1 = ey + dy1;
              if (my1 < 0 || my1 >= 7 || Math.abs(my1 - ay) > 1) continue;
              if (!postBoard[mx1 * 7 + my1].some((c) => c.owner === myFaction)) {
                d = 2;
                break;
              }
            }
          }
        } else {
          for (let dx1 = -1; dx1 <= 1 && d > 3; dx1++) {
            const mx1 = ex + dx1;
            if (mx1 < 0 || mx1 >= 7 || Math.abs(mx1 - ax) > 2) continue;
            for (let dy1 = -1; dy1 <= 1 && d > 3; dy1++) {
              if (dx1 === 0 && dy1 === 0) continue;
              const my1 = ey + dy1;
              if (my1 < 0 || my1 >= 7 || Math.abs(my1 - ay) > 2) continue;
              if (postBoard[mx1 * 7 + my1].some((c) => c.owner === myFaction)) continue;
              for (let dx2 = -1; dx2 <= 1; dx2++) {
                const mx2 = mx1 + dx2;
                if (mx2 < 0 || mx2 >= 7 || Math.abs(mx2 - ax) > 1) continue;
                for (let dy2 = -1; dy2 <= 1; dy2++) {
                  if (dx2 === 0 && dy2 === 0) continue;
                  const my2 = my1 + dy2;
                  if (my2 < 0 || my2 >= 7 || Math.abs(my2 - ay) > 1) continue;
                  if (!postBoard[mx2 * 7 + my2].some((c) => c.owner === myFaction)) {
                    d = 3;
                    break;
                  }
                }
              }
            }
          }
        }
        if (d > 3) continue;
        for (let k = 0; k < eTile.length; k++) {
          const ec = eTile[k];
          if (ec.owner !== opFaction) continue;
          const er = ec.rank;
          const ePts = er !== -1 ? rankPoints(er) : maxUnseenCourt;
          if (er === 1 || er === -1 && opBelief.tileAceProb[eSq] >= 0.35) {
            canEnemyReachAndKillAce = true;
          } else if (!myHasJoker && (!isCamouflagedHomeAce || d <= 2)) {
            if (ePts >= myDefPts) canEnemyReachAndKillAce = true;
            if (d === 1) d1EnemyPts += ePts;
            else if (d === 2 && ePts > d2BestEnemyPts) d2BestEnemyPts = ePts;
          }
        }
      }
      if (!myHasJoker && d1EnemyPts > 0 && d1EnemyPts + d2BestEnemyPts >= myDefPts) {
        canEnemyReachAndKillAce = true;
      }
      let isActiveAssassinationMarch = false;
      let threatBeingCounterKilled = false;
      if (canEnemyReachAndKillAce) {
        for (let eSq = 0; eSq < 49; eSq++) {
          const eTile = postBoard[eSq];
          if (eTile.length === 0) continue;
          const ex = eSq / 7 | 0;
          const ey = eSq % 7;
          const d = Math.max(Math.abs(ax - ex), Math.abs(ay - ey));
          if (d >= 1 && d <= 3 && eTile.some((c) => c.owner === opFaction)) {
            const eHasRevJoker = eTile.some((c) => c.owner === opFaction && c.rank === 0);
            const eHasAce = eTile.some((c) => c.owner === opFaction && c.rank === 1) || opBelief.tileAceProb[eSq] >= 0.35;
            const eOpCnt = eTile.filter((c) => c.owner === opFaction).length;
            if (myDefPts === 1 && d <= 2 && (remainingMyAces.length >= 2 && eOpCnt >= 2 && !eHasRevJoker || eHasAce)) {
              isActiveAssassinationMarch = true;
              break;
            }
            let eDefPts = 0;
            for (let k = 0; k < eTile.length; k++) {
              if (eTile[k].owner === opFaction) {
                eDefPts += eTile[k].rank !== -1 ? rankPoints(eTile[k].rank) : maxUnseenCourt;
              }
            }
            for (let dx = -1; dx <= 1; dx++) {
              const nx = ex + dx;
              if (nx < 0 || nx >= 7) continue;
              for (let dy = -1; dy <= 1; dy++) {
                if (dx === 0 && dy === 0) continue;
                const ny = ey + dy;
                if (ny < 0 || ny >= 7) continue;
                const mTile = postBoard[nx * 7 + ny];
                for (let k = 0; k < mTile.length; k++) {
                  const mc = mTile[k];
                  if (mc.owner === myFaction && !mc.locked && !eHasRevJoker && (mc.rank === 1 || rankPoints(mc.rank) > eDefPts)) {
                    threatBeingCounterKilled = true;
                    break;
                  }
                }
              }
            }
          }
        }
      }
      if (canEnemyReachAndKillAce && !isActiveAssassinationMarch) {
        if (threatBeingCounterKilled) {
          threatPenalty += remainingMyAces.length === 1 ? 35e3 : 18e3;
        } else {
          threatPenalty += remainingMyAces.length === 1 ? 24e4 : 85e3;
        }
      }
    }
  }
  let nextTurnStrikeBonus = 0;
  if (!isIntermediateStep) {
    const mySurvSq = [];
    const mySurvRank = [];
    let numMyDistMaps = 0;
    const mySqToMapIdx = new Int32Array(49).fill(-1);
    for (let i = 0; i < 49; i++) {
      if (condemnedSq[i]) continue;
      const t = postBoard[i];
      let hasMine = false;
      for (let j = 0; j < t.length; j++) {
        if (t[j].owner === myFaction) {
          hasMine = true;
          break;
        }
      }
      if (!hasMine) continue;
      const mIdx = numMyDistMaps++;
      const dMap = MY_DIST_MAP_POOL[mIdx] || new Int8Array(49);
      computeStepDistancesFast(postBoard, myFaction, i, dMap);
      mySqToMapIdx[i] = mIdx;
      for (let j = 0; j < t.length; j++) {
        const c = t[j];
        if (c.owner === myFaction) {
          mySurvSq.push(i);
          mySurvRank.push(c.rank);
        }
      }
    }
    const numMySurv = mySurvSq.length;
    const expCourtS25 = Math.round(opBelief.expectedUnseenCourt || 11);
    const secondCourtS25 = Math.min(12, Math.round(opBelief.secondMaxUnseenCourt || expCourtS25));
    for (let eSq = 0; eSq < 49; eSq++) {
      const t = postBoard[eSq];
      let opLen = 0;
      let opKnownPts = 0;
      let opUnrevCnt = 0;
      let opHasJoker = false;
      let opHasAce = false;
      for (let j = 0; j < t.length; j++) {
        const c = t[j];
        if (c.owner === opFaction) {
          opLen++;
          if (c.rank === 0) opHasJoker = true;
          else if (c.rank === 1) opHasAce = true;
          if (c.rank !== -1) opKnownPts += rankPoints(c.rank);
          else opUnrevCnt++;
        }
      }
      if (opLen === 0) continue;
      const pAce = opHasAce ? 1 : opBelief.tileAceProb[eSq];
      const opDefPtsGivenAce = opKnownPts + (opUnrevCnt > 0 ? (opHasAce ? expCourtS25 : 1) + (opUnrevCnt >= 2 ? maxUnseenCourt : 0) + Math.max(0, opUnrevCnt - 2) * 10 : 0);
      const opDefPtsGivenNoAce = opKnownPts + (opUnrevCnt > 0 ? expCourtS25 + (opUnrevCnt >= 2 ? secondCourtS25 : 0) + Math.max(0, opUnrevCnt - 2) * 10 : 0);
      const opDefPts = !opHasAce && pAce >= 0.35 && opUnrevCnt > 0 ? Math.round(pAce * opDefPtsGivenAce + (1 - pAce) * opDefPtsGivenNoAce) : opDefPtsGivenNoAce;
      let mTop1_0 = 0;
      let mTop1_1 = 0;
      let mTop1_2 = 0;
      let mTop2_0 = 0;
      let mTop2_1 = 0;
      let mTop2_2 = 0;
      let mTop3_0 = 0;
      let mTop3_1 = 0;
      let mTop4_0 = 0;
      let mReachAces = 0;
      let mTwoTurnAces = 0;
      let mAceD0 = 99;
      let mAceD1 = 99;
      let mReachJoker = 0;
      for (let u = 0; u < numMySurv; u++) {
        const d = MY_DIST_MAP_POOL[mySqToMapIdx[mySurvSq[u]]][eSq];
        if (d < 1 || d > 4) continue;
        const r = mySurvRank[u];
        const pts = rankPoints(r);
        if (r === 1) {
          if (d <= 3 && (d <= 2 || pAce < 0.35)) mReachAces++;
          if (d <= 4) {
            mTwoTurnAces++;
            if (d <= mAceD0) {
              mAceD1 = mAceD0;
              mAceD0 = d;
            } else if (d < mAceD1) {
              mAceD1 = d;
            }
          }
        } else if (r === 0) {
          if (d <= 3) mReachJoker++;
        }
        if (d === 1) {
          if (pts >= mTop1_0) {
            mTop1_2 = mTop1_1;
            mTop1_1 = mTop1_0;
            mTop1_0 = pts;
          } else if (pts >= mTop1_1) {
            mTop1_2 = mTop1_1;
            mTop1_1 = pts;
          } else if (pts > mTop1_2) {
            mTop1_2 = pts;
          }
        } else if (d === 2) {
          if (pts >= mTop2_0) {
            mTop2_2 = mTop2_1;
            mTop2_1 = mTop2_0;
            mTop2_0 = pts;
          } else if (pts >= mTop2_1) {
            mTop2_2 = mTop2_1;
            mTop2_1 = pts;
          } else if (pts > mTop2_2) {
            mTop2_2 = pts;
          }
        } else if (d === 3) {
          if (pts >= mTop3_0) {
            mTop3_1 = mTop3_0;
            mTop3_0 = pts;
          } else if (pts > mTop3_1) {
            mTop3_1 = pts;
          }
        } else if (d === 4) {
          if (pts > mTop4_0) mTop4_0 = pts;
        }
      }
      const mMax1 = Math.max(mTop1_0, mTop2_0, mTop3_0);
      const mMax2 = mTop1_0 > 0 ? mTop1_0 + Math.max(mTop1_1, mTop2_0) : 0;
      const mMax3 = mTop1_0 > 0 && mTop1_1 > 0 && mTop1_2 > 0 ? mTop1_0 + mTop1_1 + mTop1_2 : 0;
      const mReachPts = Math.max(mMax1, mMax2, mMax3);
      let md12_0 = 0;
      let md12_1 = 0;
      let md12_2 = 0;
      const md12Arr = [mTop1_0, mTop1_1, mTop1_2, mTop2_0, mTop2_1, mTop2_2];
      for (let k = 0; k < 6; k++) {
        const v = md12Arr[k];
        if (v <= 0) continue;
        if (v >= md12_0) {
          md12_2 = md12_1;
          md12_1 = md12_0;
          md12_0 = v;
        } else if (v >= md12_1) {
          md12_2 = md12_1;
          md12_1 = v;
        } else if (v > md12_2) {
          md12_2 = v;
        }
      }
      const mTwo2 = Math.max(
        md12_0 + md12_1,
        md12_0 > 0 && mTop3_0 > 0 ? md12_0 + mTop3_0 : 0,
        mTop3_0 > 0 && mTop3_1 > 0 ? mTop3_0 + mTop3_1 : 0,
        mTop1_0 > 0 && mTop4_0 > 0 ? mTop1_0 + mTop4_0 : 0
      );
      const mTwo3 = Math.max(
        md12_0 + md12_1 + md12_2,
        mTop1_0 > 0 && mTop1_1 > 0 ? mTop1_0 + mTop1_1 + Math.max(mTop3_0, mTop4_0) : 0,
        mTop1_0 > 0 && mTop2_0 > 0 && mTop3_0 > 0 ? mTop1_0 + mTop2_0 + mTop3_0 : 0
      );
      const mTwo4 = Math.max(
        mTop1_0 > 0 && mTop1_1 > 0 && mTop1_2 > 0 && Math.max(mTop2_0, mTop3_0) > 0 ? mTop1_0 + mTop1_1 + mTop1_2 + Math.max(mTop2_0, mTop3_0) : 0,
        mTop1_0 > 0 && mTop1_1 > 0 && mTop2_0 > 0 && mTop2_1 > 0 ? mTop1_0 + mTop1_1 + mTop2_0 + mTop2_1 : 0
      );
      const mTwoTurnReachPts = Math.max(mReachPts, mTop4_0, mTwo2, mTwo3, mTwo4);
      const maxEnemyReinforceCards = Math.min(4 - opLen, opMaxReachCards[eSq]);
      const opReinforcePtsOnESq = maxEnemyReinforceCards <= 0 ? 0 : Math.min(opMaxReachPts[eSq], maxEnemyReinforceCards * maxUnseenCourt);
      const canKillNextTurn = !opHasJoker && mReachPts > opDefPts || !opHasJoker && pAce >= 0.38 && mReachPts > opDefPtsGivenAce || !opHasJoker && mReachAces >= 1 && pAce >= 0.55 || opHasJoker && mReachAces >= 2 && pAce >= 0.55 || !opHasJoker && opDefPts === 1 && mReachJoker >= 1 && pAce >= 0.55;
      if (canKillNextTurn) {
        const unstoppableEvenIfReinforced = !opHasJoker && mReachPts > opDefPts + opReinforcePtsOnESq || !opHasJoker && mReachAces >= 1 && pAce >= 0.55 || opHasJoker && mReachAces >= 2;
        const wave2OverwhelmsReinforcement = !opHasJoker && mTwoTurnReachPts > opDefPts + opReinforcePtsOnESq;
        if (pAce >= 0.35) {
          nextTurnStrikeBonus += 15500 * pAce;
          if (maxEnemyReinforceCards === 0) {
            nextTurnStrikeBonus += 3200 * pAce;
          }
          if (unstoppableEvenIfReinforced) {
            nextTurnStrikeBonus += 4600 * pAce;
          } else if (wave2OverwhelmsReinforcement) {
            nextTurnStrikeBonus += 2800 * pAce;
          }
          if (mTop1_0 > 0 && mTop1_1 > 0 && mTop1_0 + mTop1_1 > opDefPtsGivenAce) {
            nextTurnStrikeBonus += 6500 * pAce;
          }
        } else {
          nextTurnStrikeBonus += opLen * 1400 + (maxEnemyReinforceCards === 0 ? 450 : 0) + (unstoppableEvenIfReinforced && opLen >= 2 ? 1100 : wave2OverwhelmsReinforcement && opLen >= 2 ? 650 : 0);
        }
      } else {
        const canKillInTwoTurns = !opHasJoker && mTwoTurnReachPts > opDefPts || !opHasJoker && mTwoTurnAces >= 1 && pAce >= 0.48 || opHasJoker && mAceD0 + mAceD1 <= 5 && pAce >= 0.35;
        if (canKillInTwoTurns) {
          const beatsEnemyReinforcement = !opHasJoker && mTwoTurnReachPts > opDefPts + Math.round(opReinforcePtsOnESq * 0.65) || opHasJoker && mAceD0 + mAceD1 <= 5;
          const safeD2CitadelSiege = mTop2_0 > 0 && mTop2_1 > 0 && mTop2_0 + mTop2_1 > opDefPts;
          if (pAce >= 0.32) {
            nextTurnStrikeBonus += Math.round(
              (6400 + (safeD2CitadelSiege ? 3600 : 0) + (beatsEnemyReinforcement ? 3200 : 0)) * pAce
            );
          } else if (opLen >= 2) {
            nextTurnStrikeBonus += 1650 + (safeD2CitadelSiege ? 850 : 0) + (beatsEnemyReinforcement ? 950 : 0);
          }
        }
      }
    }
  }
  let positionalScore = 0;
  const enemyTargetIdx = [];
  const enemyTargetWeight = [];
  const enemyTargetLone = [];
  const enemyTargetCards = [];
  const enemyTargetDefPts = [];
  const enemyTargetHasJoker = [];
  const allEnemySquares = [];
  const expCourtForTarget = Math.round(opBelief.expectedUnseenCourt || 11);
  const secondCourtForTarget = Math.min(12, Math.round(opBelief.secondMaxUnseenCourt || expCourtForTarget));
  for (let i = 0; i < 49; i++) {
    const t = postBoard[i];
    let opLen = 0;
    let opKnownPts = 0;
    let opUnrevCnt = 0;
    let hasRevAce = false;
    let hasRevJoker = false;
    let revOpCourtOnSq = 0;
    for (let j = 0; j < t.length; j++) {
      const c = t[j];
      if (c.owner === opFaction) {
        opLen++;
        if (c.rank === 1) hasRevAce = true;
        else if (c.rank === 0) hasRevJoker = true;
        if (c.rank !== -1) opKnownPts += rankPoints(c.rank);
        else opUnrevCnt++;
        if (c.revealed || c.rank !== -1) {
          if (c.rank === 1) {
            positionalScore += 4800;
          } else if (c.rank === 0) {
            positionalScore += 4200;
          } else {
            revOpCourtOnSq++;
            positionalScore += 950;
          }
        }
      }
    }
    const rawTileAceProb = hasRevAce ? 1 : opBelief.tileAceProb[i];
    let opDefPts = opKnownPts;
    if (opUnrevCnt > 0) {
      if (!hasRevAce && rawTileAceProb >= 0.38) {
        const ptsAce = 1 + (opUnrevCnt >= 2 ? maxUnseenCourt : 0) + Math.max(0, opUnrevCnt - 2) * 10;
        const ptsNoAce = expCourtForTarget + (opUnrevCnt >= 2 ? secondCourtForTarget : 0) + Math.max(0, opUnrevCnt - 2) * 10;
        opDefPts += Math.round(rawTileAceProb * ptsAce + (1 - rawTileAceProb) * ptsNoAce);
      } else {
        opDefPts += expCourtForTarget + (opUnrevCnt >= 2 ? secondCourtForTarget : 0) + Math.max(0, opUnrevCnt - 2) * 10;
      }
    }
    if (hasRevAce && revOpCourtOnSq > 0) {
      positionalScore += revOpCourtOnSq * 550;
    }
    if (opLen === 0) continue;
    allEnemySquares.push(i);
    const ey = i % 7;
    const opDepth = opFaction === 0 ? ey : 6 - ey;
    let pAce = hasRevAce ? 2.15 : opBelief.tileAceProb[i];
    if (opDepth <= 1 && globalBeliefTracker.canSquareHoldSetupAce(opFaction, i)) {
      pAce = Math.max(pAce * 1.32, opLen >= 2 ? 0.68 : 0.56);
    } else if (globalBeliefTracker.canSquareHoldSetupAce(opFaction, i)) {
      pAce = Math.max(pAce, 0.24);
    } else {
      pAce = Math.max(pAce, 0.14);
    }
    enemyTargetIdx.push(i);
    enemyTargetWeight.push(pAce);
    enemyTargetLone.push(opLen === 1);
    enemyTargetCards.push(opLen);
    enemyTargetDefPts.push(opDefPts);
    enemyTargetHasJoker.push(hasRevJoker);
  }
  if (remainingMyAces.length === 2) {
    const a0 = remainingMyAces[0];
    const a1 = remainingMyAces[1];
    if (a0 === a1) {
      const shieldedByFriendlyJoker = postBoard[a0].some((c) => c.owner === myFaction && c.rank === 0) && !condemnedSq[a0];
      if (rule1KillSq[a0] === 1 && !condemnedSq[a0] || shieldedByFriendlyJoker) {
        positionalScore -= 16e3;
      } else {
        positionalScore -= 45e4;
      }
    } else {
      const ax0 = a0 / 7 | 0;
      const ay0 = a0 % 7;
      const ax1 = a1 / 7 | 0;
      const ay1 = a1 % 7;
      const aceDist = Math.max(Math.abs(ax0 - ax1), Math.abs(ay0 - ay1));
      if (aceDist >= 2) positionalScore += 3200;
    }
  }
  const myNonAceSingleSquares = [];
  let occupiedBackRowSquares = 0;
  let totalMyBoardCards = 0;
  let myUnrevealedBackAces = 0;
  let myUnrevealedBackNonAceDecoys = 0;
  let myNonAceTwoCardStacks = 0;
  for (let sq = 0; sq < 49; sq++) {
    const t = postBoard[sq];
    if (t.length === 0) continue;
    const sy = sq % 7;
    const sDepth = myFaction === 0 ? sy : 6 - sy;
    let mLen = 0;
    let mHasAce = false;
    let mAllUnrev = true;
    for (let k = 0; k < t.length; k++) {
      if (t[k].owner === myFaction) {
        mLen++;
        if (t[k].rank === 1) mHasAce = true;
        if (t[k].revealed) mAllUnrev = false;
      }
    }
    if (mLen === 1 && mAllUnrev && sDepth <= 1) {
      if (mHasAce) myUnrevealedBackAces++;
      else myUnrevealedBackNonAceDecoys++;
    } else if (mLen >= 2 && !mHasAce) {
      myNonAceTwoCardStacks++;
    }
  }
  if (!isIntermediateStep && myUnrevealedBackAces >= 1 && myUnrevealedBackNonAceDecoys >= 1) {
    positionalScore += Math.min(2, myUnrevealedBackNonAceDecoys) * 2800;
  }
  for (let x = 0; x < 7; x++) {
    for (let y = 0; y < 7; y++) {
      const idx = x * 7 + y;
      const t = postBoard[idx];
      if (t.length === 0) continue;
      let myLen = 0;
      let hasAce = false;
      let hasUnrevealedAce = false;
      let hasJoker = false;
      let hasUnrevealedJoker = false;
      let defTotal = 0;
      let nonAceCount = 0;
      for (let j = 0; j < t.length; j++) {
        const c = t[j];
        if (c.owner === myFaction) {
          myLen++;
          if (c.rank === 1) {
            hasAce = true;
            if (!c.revealed) hasUnrevealedAce = true;
          } else {
            nonAceCount++;
            if (c.rank === 0) {
              hasJoker = true;
              if (!c.revealed) hasUnrevealedJoker = true;
            }
          }
          defTotal += rankPoints(c.rank);
        }
      }
      if (myLen === 0) continue;
      totalMyBoardCards += myLen;
      const depth = myFaction === 0 ? y : 6 - y;
      if (depth === 0) occupiedBackRowSquares++;
      const survScale = condemnedSq[idx] ? 0.2 : 1;
      positionalScore += Math.round((myLen * 2800 + defTotal * 90) * survScale);
      if (hasUnrevealedAce) positionalScore += 4200;
      if (hasUnrevealedJoker) positionalScore += 3600;
      let adjFriendlyNonAceCards = 0;
      let adjFriendlyMaxRank = 0;
      let adjFriendlyJokerOnScreen = false;
      let adjFriendlyJokerDisguised = false;
      for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx;
        if (nx < 0 || nx >= 7) continue;
        for (let dy = -1; dy <= 1; dy++) {
          if (dx === 0 && dy === 0) continue;
          const ny = y + dy;
          if (ny < 0 || ny >= 7) continue;
          const nt = postBoard[nx * 7 + ny];
          let ntMyLen = 0;
          let ntHasJoker = false;
          let ntJokerRevealed = false;
          for (let k = 0; k < nt.length; k++) {
            if (nt[k].owner === myFaction) {
              ntMyLen++;
              if (nt[k].rank !== 1) {
                adjFriendlyNonAceCards++;
                if (nt[k].rank === 0) {
                  ntHasJoker = true;
                  if (nt[k].revealed) ntJokerRevealed = true;
                }
                const rPts = rankPoints(nt[k].rank);
                if (rPts > adjFriendlyMaxRank) adjFriendlyMaxRank = rPts;
              }
            }
          }
          if (ntHasJoker) {
            adjFriendlyJokerOnScreen = true;
            if (ntMyLen >= 2 || ntJokerRevealed) {
              adjFriendlyJokerDisguised = true;
            }
          }
        }
      }
      if (hasAce) {
        if (depth === 0) positionalScore += 2200;
        else if (depth === 1) positionalScore += hasUnrevealedAce ? 1600 : 600;
        else positionalScore -= (depth - 1) * 4200;
        if (hasJoker && totalOpAcesRemaining >= 1 && rule1KillSq[idx] === 0) {
          positionalScore -= remainingMyAces.length === 1 || !hasUnrevealedAce ? 165e3 : 95e3;
        }
        if (!isIntermediateStep) {
          let safeStep1 = 0;
          let safeStep2Voronoi = 0;
          const step1SafeList = [];
          for (let dx = -1; dx <= 1; dx++) {
            const nx = x + dx;
            if (nx < 0 || nx >= 7) continue;
            for (let dy = -1; dy <= 1; dy++) {
              if (dx === 0 && dy === 0) continue;
              const ny = y + dy;
              if (ny < 0 || ny >= 7) continue;
              const escSq = nx * 7 + ny;
              const escTile = postBoard[escSq];
              let myCntEsc = 0;
              let opPtsEsc = 0;
              for (let k = 0; k < escTile.length; k++) {
                if (escTile[k].owner === myFaction) myCntEsc++;
                else opPtsEsc += escTile[k].rank !== -1 ? rankPoints(escTile[k].rank) : maxUnseenCourt;
              }
              if (myCntEsc >= 4 || opPtsEsc > 0) continue;
              let dangerAtEsc = opAceReachProb[escSq] >= 0.35 || opMaxReachPts[escSq] >= defTotal || myLen === 1 && opMaxReachCards[escSq] >= 1;
              if (!dangerAtEsc) {
                for (let e = 0; e < allEnemySquares.length; e++) {
                  const eSq = allEnemySquares[e];
                  const ex = eSq / 7 | 0;
                  const ey = eSq % 7;
                  if (Math.max(Math.abs(nx - ex), Math.abs(ny - ey)) <= 1) {
                    const eTile = postBoard[eSq];
                    let eSum = 0;
                    let eHasAce = false;
                    for (let k = 0; k < eTile.length; k++) {
                      const ec = eTile[k];
                      if (ec.owner === opFaction) {
                        if (ec.rank === 1 || ec.rank === -1 && opBelief.tileAceProb[eSq] >= 0.35) {
                          eHasAce = true;
                        }
                        eSum += ec.rank !== -1 ? rankPoints(ec.rank) : maxUnseenCourt;
                      }
                    }
                    if (eHasAce || eSum >= defTotal) {
                      dangerAtEsc = true;
                      break;
                    }
                  }
                }
              }
              if (!dangerAtEsc) {
                safeStep1++;
                step1SafeList.push(escSq);
              }
            }
          }
          const seenVoronoi = new Uint8Array(49);
          seenVoronoi[idx] = 1;
          for (let s = 0; s < step1SafeList.length; s++) {
            seenVoronoi[step1SafeList[s]] = 1;
            safeStep2Voronoi++;
          }
          for (let s = 0; s < step1SafeList.length; s++) {
            const s1Sq = step1SafeList[s];
            const s1x = s1Sq / 7 | 0;
            const s1y = s1Sq % 7;
            for (let dx = -1; dx <= 1; dx++) {
              const nx = s1x + dx;
              if (nx < 0 || nx >= 7) continue;
              for (let dy = -1; dy <= 1; dy++) {
                const ny = s1y + dy;
                if (ny < 0 || ny >= 7) continue;
                const s2Sq = nx * 7 + ny;
                if (seenVoronoi[s2Sq]) continue;
                const s2Tile = postBoard[s2Sq];
                if (s2Tile.some((c) => c.owner === opFaction)) continue;
                seenVoronoi[s2Sq] = 1;
                safeStep2Voronoi++;
              }
            }
          }
          if (safeStep1 === 0) {
            positionalScore -= remainingMyAces.length === 1 ? 38e3 : 18e3;
          } else if (safeStep2Voronoi <= 2) {
            positionalScore -= (3 - safeStep2Voronoi) * 7500;
          }
        }
        let minEnemyDistToAce = 99;
        let enemyAceWithin3 = false;
        let shadowScreenBonus = 0;
        for (let e = 0; e < allEnemySquares.length; e++) {
          const eSq = allEnemySquares[e];
          const ex = eSq / 7 | 0;
          const ey = eSq % 7;
          const dCheb = Math.max(Math.abs(x - ex), Math.abs(y - ey));
          const dBfs = !isIntermediateStep && sqToDistMapIdx[eSq] >= 0 ? OP_DIST_MAP_POOL[sqToDistMapIdx[eSq]][idx] : dCheb;
          const dEff = dBfs <= 3 ? dBfs : Math.max(4, dCheb);
          if (dEff < minEnemyDistToAce) minEnemyDistToAce = dEff;
          const eTile = postBoard[eSq];
          let eIsAceThreat = false;
          for (let k = 0; k < eTile.length; k++) {
            if (eTile[k].owner === opFaction && (eTile[k].rank === 1 || eTile[k].rank === -1 && opBelief.tileAceProb[eSq] >= 0.25)) {
              eIsAceThreat = true;
            }
          }
          if (dEff <= 3 && eIsAceThreat) {
            enemyAceWithin3 = true;
          }
          if (!isIntermediateStep && dCheb <= 3 && dBfs > dCheb && (dCheb <= 2 || !hasUnrevealedAce || remainingMyAces.length === 1 || eIsAceThreat)) {
            let hasCondemnedBlockerAdjToE = false;
            for (let dxB = -1; dxB <= 1 && !hasCondemnedBlockerAdjToE; dxB++) {
              const bx = ex + dxB;
              if (bx < 0 || bx >= 7) continue;
              for (let dyB = -1; dyB <= 1; dyB++) {
                if (dxB === 0 && dyB === 0) continue;
                const by = ey + dyB;
                if (by < 0 || by >= 7) continue;
                if (condemnedSq[bx * 7 + by]) {
                  hasCondemnedBlockerAdjToE = true;
                  break;
                }
              }
            }
            if (!hasCondemnedBlockerAdjToE) {
              if (dBfs > 3) {
                shadowScreenBonus += eIsAceThreat ? 4200 : 1800;
              } else {
                shadowScreenBonus += eIsAceThreat ? 2400 : 1100;
              }
            }
          }
        }
        if (shadowScreenBonus > 0) {
          positionalScore += Math.min(9600, shadowScreenBonus);
        }
        if (!hasJoker && adjFriendlyJokerOnScreen) {
          if (adjFriendlyJokerDisguised || minEnemyDistToAce <= 3 || !hasUnrevealedAce) {
            positionalScore += 6800;
          }
        }
        const isIntermediateHunterAce = isIntermediateStep && myLen === 1 && minEnemyDistToAce <= 2 && (remainingMyAces.length >= 2 || enemyAceWithin3);
        if (!hasUnrevealedAce && myLen === 1 && !isIntermediateHunterAce) {
          positionalScore -= 42e3;
        }
        if (myLen === 1) {
          if (minEnemyDistToAce <= 2 && !isIntermediateHunterAce) {
            positionalScore -= 24e3;
          } else {
            positionalScore += (hasUnrevealedAce ? 4600 : 3200) + (adjFriendlyNonAceCards >= 1 ? 1800 : 0);
          }
          if (!hasUnrevealedAce) {
            let minGuardDist = 99;
            let bestGuardRank = 0;
            for (let gSq = 0; gSq < 49; gSq++) {
              if (gSq === idx) continue;
              const gt = postBoard[gSq];
              for (let k = 0; k < gt.length; k++) {
                if (gt[k].owner === myFaction && gt[k].rank >= 9) {
                  const gx = gSq / 7 | 0;
                  const gy = gSq % 7;
                  const gd = Math.max(Math.abs(x - gx), Math.abs(y - gy));
                  if (gd < minGuardDist || gd === minGuardDist && gt[k].rank > bestGuardRank) {
                    minGuardDist = gd;
                    bestGuardRank = gt[k].rank;
                  }
                }
              }
            }
            if (minGuardDist <= 5) {
              positionalScore += (6 - minGuardDist) * 2600 + bestGuardRank * 140;
            }
          }
        } else if (myLen === 2) {
          if (hasJoker) {
            if (totalOpAcesRemaining === 0) {
              positionalScore += 4800;
            }
          } else if (minEnemyDistToAce <= (hasUnrevealedAce && depth === 0 && remainingMyAces.length >= 2 && !enemyAceWithin3 ? 2 : 3) || !hasUnrevealedAce || remainingMyAces.length === 1 || myNonAceTwoCardStacks >= 2) {
            positionalScore += defTotal >= 13 ? 5200 : 3800;
            if (defTotal >= 14 && opMaxReachCards[idx] <= 1 && opAceReachProb[idx] < 0.25) {
              positionalScore += 3400;
            }
          } else {
            positionalScore -= 3200;
          }
        } else if (myLen >= 3) {
          positionalScore -= (myLen - 1) * 5800;
        }
        const isCamouflagedHomeAce = hasUnrevealedAce && depth === 0 && myLen === 1 && remainingMyAces.length >= 2 && !enemyAceWithin3;
        if (minEnemyDistToAce <= (isCamouflagedHomeAce ? 2 : 3) && !isIntermediateHunterAce) {
          positionalScore -= (4 - minEnemyDistToAce) * 4800;
        }
      } else {
        if (myLen === 1 && !condemnedSq[idx]) {
          myNonAceSingleSquares.push(idx);
          if (isIntermediateStep && adjFriendlyMaxRank >= 10 && defTotal + adjFriendlyMaxRank >= 22) {
            positionalScore += 3400;
          }
        }
        if (depth >= 1 && adjFriendlyNonAceCards > 0 && !condemnedSq[idx]) {
          positionalScore += Math.min(3, adjFriendlyNonAceCards) * 520;
        }
        if (nonAceCount >= 2 && !condemnedSq[idx]) {
          if (defTotal >= 24) {
            positionalScore += 5200 + (defTotal - 24) * 400;
          } else if (defTotal >= 22) {
            positionalScore += 3800 + (defTotal - 22) * 350;
          } else if (defTotal >= 20) {
            positionalScore += 2400 + (defTotal - 20) * 300;
          } else if (defTotal >= 18) {
            positionalScore += 1500;
          }
          if (hasJoker && myLen <= 3 && defTotal >= 22) {
            positionalScore += 7500;
          } else if (hasJoker && myLen === 2 && defTotal >= 14) {
            positionalScore += 6600;
          } else if (hasJoker && myLen === 2 && defTotal === 13) {
            positionalScore += 5200;
          } else if (hasJoker && myLen <= 3) {
            positionalScore += 2800;
          }
          if (hasUnrevealedJoker && myLen === 2) {
            positionalScore += 5400;
          }
          if (myLen >= 4) {
            positionalScore -= (myLen - 3) * 18e3;
          } else if (myLen === 3 && !hasJoker) {
            positionalScore -= 5800;
          }
        }
        const isOffensiveForce = !condemnedSq[idx] && (nonAceCount >= 2 && defTotal >= 20 || hasJoker && myLen >= 2 && defTotal >= 13 || myDrawAfter === 0 && nonAceCount >= 2 && defTotal >= 18 || myDrawAfter === 0 && defTotal >= 12 && adjFriendlyNonAceCards >= 1);
        if (isOffensiveForce && enemyTargetIdx.length > 0) {
          let bestTargetBonus = -99999;
          let checksDelivered = 0;
          let forkedEnemyTargets = 0;
          let forkedEnemyCardSum = 0;
          const myCenterDist = Math.max(Math.abs(x - 3), Math.abs(y - 3));
          for (let k = 0; k < enemyTargetIdx.length; k++) {
            const tIdx = enemyTargetIdx[k];
            const tx = tIdx / 7 | 0;
            const ty = tIdx % 7;
            const chebDist = Math.max(Math.abs(x - tx), Math.abs(y - ty));
            const manhDist = Math.abs(x - tx) + Math.abs(y - ty);
            const targetOpDepth = opFaction === 0 ? ty : 6 - ty;
            const effTargetWeight = targetOpDepth >= 4 && depth <= 3 && chebDist <= 3 ? Math.max(enemyTargetWeight[k], 0.74) : enemyTargetWeight[k];
            const b = (14 - chebDist * 2.4 - manhDist * 0.6) * 450 * (0.45 + effTargetWeight);
            if (b > bestTargetBonus) bestTargetBonus = b;
            const tCards = enemyTargetCards[k];
            const tDefPts = enemyTargetDefPts[k];
            const tHasJoker = enemyTargetHasJoker[k];
            const tAceProb = opBelief.tileAceProb[tIdx];
            if (chebDist === 1 && myLen <= 3 && !tHasJoker && defTotal > tDefPts && (hasJoker || tAceProb < 0.45 || myLen >= 2)) {
              forkedEnemyTargets++;
              forkedEnemyCardSum += tCards;
            }
            if (myLen === 2 && !hasJoker && tCards >= 2) {
              if (chebDist === 2 && opMaxReachCards[idx] <= 1) {
                positionalScore += defTotal <= tDefPts ? 2600 : 1400;
              } else if (!isIntermediateStep && chebDist === 1 && defTotal <= tDefPts && adjFriendlyNonAceCards === 0) {
                positionalScore -= 3800;
              }
            }
            if (tAceProb >= 0.35 && chebDist <= 2) {
              const onXEdge = tx === 0 || tx === 6;
              const onYEdge = ty === 0 || ty === 6;
              if (onXEdge || onYEdge) {
                const targetCenterDist = Math.max(Math.abs(tx - 3), Math.abs(ty - 3));
                if (myCenterDist <= targetCenterDist) {
                  const isCorner = onXEdge && onYEdge;
                  positionalScore += Math.round((isCorner ? 3200 : 1900) * tAceProb);
                }
              }
            }
            if (tAceProb >= 0.3) {
              if (chebDist === 1 && (hasJoker && defTotal >= 13 || defTotal >= 22 || myLen >= 2 && defTotal >= 18 && tCards <= 2 && defTotal > tDefPts)) {
                checksDelivered++;
                positionalScore += 6800 * tAceProb;
              } else if (hasJoker && chebDist === 2 && defTotal >= 13) {
                positionalScore += 2800 * tAceProb;
              }
            }
          }
          if (checksDelivered >= 2) {
            positionalScore += 5500;
          }
          if (forkedEnemyTargets >= 2) {
            if (forkedEnemyCardSum >= 4) {
              positionalScore += 8800;
            } else if (forkedEnemyCardSum === 3) {
              positionalScore += 5400;
            } else {
              positionalScore += 3200;
            }
          }
          const houndMult = totalOpAcesRemaining === 1 ? 1.55 : 1;
          positionalScore += Math.round((bestTargetBonus + depth * 380) * houndMult);
        } else if (isIntermediateStep && !condemnedSq[idx]) {
          for (let k = 0; k < enemyTargetIdx.length; k++) {
            if (enemyTargetWeight[k] >= 0.35) {
              const tIdx = enemyTargetIdx[k];
              const tx = tIdx / 7 | 0;
              const ty = tIdx % 7;
              const chebDist = Math.max(Math.abs(x - tx), Math.abs(y - ty));
              if (chebDist === 1) {
                positionalScore += Math.round(7500 * enemyTargetWeight[k]);
              } else if (chebDist === 2) {
                positionalScore += Math.round(3600 * enemyTargetWeight[k]);
              }
            }
          }
        } else if (!isIntermediateStep && !hasJoker && myLen === 1 && depth >= 3) {
          positionalScore -= adjFriendlyNonAceCards === 0 ? 11500 : 4200;
        } else if (!isIntermediateStep && hasJoker && myLen === 1 && (depth >= 2 || opMaxReachCards[idx] >= 1) && totalOpAcesRemaining >= 1) {
          positionalScore -= totalOpAcesRemaining >= 2 && (depth >= 3 || opMaxReachCards[idx] >= 2) ? 34e3 : 22e3;
        } else if (!isIntermediateStep && hasUnrevealedJoker && myLen === 1) {
          positionalScore -= 7500;
        }
        if (hasJoker && !condemnedSq[idx]) {
          if ((myLen >= 2 || !hasUnrevealedJoker) && depth >= 2 && depth <= 4 && x >= 2 && x <= 4) {
            positionalScore += 1400;
          }
          for (let k = 0; k < enemyTargetIdx.length; k++) {
            if (enemyTargetLone[k] && enemyTargetWeight[k] >= 0.45) {
              const tIdx = enemyTargetIdx[k];
              const tx = tIdx / 7 | 0;
              const ty = tIdx % 7;
              const chebDist = Math.max(Math.abs(x - tx), Math.abs(y - ty));
              if (chebDist <= 3) {
                positionalScore += 2600 * enemyTargetWeight[k];
              } else {
                positionalScore += (10 - chebDist) * 280 * enemyTargetWeight[k];
              }
            }
          }
        }
      }
    }
  }
  if (!isIntermediateStep) {
    const myOffensiveStacks = [];
    for (let sq = 0; sq < 49; sq++) {
      if (condemnedSq[sq]) continue;
      const t = postBoard[sq];
      let cnt = 0;
      let pts = 0;
      let hasAce = false;
      let hasJoker = false;
      for (let k = 0; k < t.length; k++) {
        if (t[k].owner === myFaction) {
          cnt++;
          pts += rankPoints(t[k].rank);
          if (t[k].rank === 1) hasAce = true;
          else if (t[k].rank === 0) hasJoker = true;
        }
      }
      if (!hasAce && cnt >= 2 && (pts >= 20 || hasJoker && pts >= 13)) {
        const sx = sq / 7 | 0;
        const sy = sq % 7;
        const sDepth = myFaction === 0 ? sy : 6 - sy;
        myOffensiveStacks.push({ x: sx, y: sy, depth: sDepth });
      }
    }
    if (myOffensiveStacks.length >= 2) {
      for (let a = 0; a < myOffensiveStacks.length; a++) {
        for (let b = a + 1; b < myOffensiveStacks.length; b++) {
          const stA = myOffensiveStacks[a];
          const stB = myOffensiveStacks[b];
          const d = Math.max(Math.abs(stA.x - stB.x), Math.abs(stA.y - stB.y));
          if (d >= 1 && d <= 3) {
            positionalScore += d === 2 ? 3200 : 2200;
            if (stA.depth >= 2 && stB.depth >= 2 && Math.abs(stA.depth - stB.depth) <= 1) {
              positionalScore += 2400;
            }
          }
        }
      }
    }
  }
  if (myNonAceSingleSquares.length >= 2) {
    for (let a = 0; a < myNonAceSingleSquares.length; a++) {
      const sqA = myNonAceSingleSquares[a];
      const ax = sqA / 7 | 0;
      const ay = sqA % 7;
      let minCheb = 99;
      for (let b = 0; b < myNonAceSingleSquares.length; b++) {
        if (a === b) continue;
        const sqB = myNonAceSingleSquares[b];
        const bx = sqB / 7 | 0;
        const by = sqB % 7;
        const d = Math.max(Math.abs(ax - bx), Math.abs(ay - by));
        if (d < minCheb) minCheb = d;
      }
      if (minCheb <= 3) {
        positionalScore += (4 - minCheb) * 550;
      }
    }
  }
  let unmergedBackSingles = 0;
  for (let a = 0; a < myNonAceSingleSquares.length; a++) {
    const sqA = myNonAceSingleSquares[a];
    const ay = sqA % 7;
    const dA = myFaction === 0 ? ay : 6 - ay;
    if (dA <= 1 && postBoard[sqA][0]?.rank !== 0) {
      unmergedBackSingles++;
    }
  }
  if (myDrawAfter > 0 && occupiedBackRowSquares >= 5) {
    positionalScore -= (occupiedBackRowSquares - 4) * 1800;
  }
  if (wasSpawn) {
    const preSpawnUnmergedBackSingles = Math.max(0, unmergedBackSingles - 1);
    if (turnNumber <= 2 || preSpawnUnmergedBackSingles >= 2 || threatPenalty >= 22e3) {
      positionalScore -= 9500;
    } else {
      const reserveDeficit = Math.max(0, myDrawAfter + 1 - opBelief.drawPileRemaining);
      const lowArmyUrgency = totalMyBoardCards <= 6 ? 4800 : totalMyBoardCards <= 7 ? 2800 : 1400;
      const partnerBonus = preSpawnUnmergedBackSingles === 1 ? 2400 : 0;
      positionalScore += lowArmyUrgency + partnerBonus + reserveDeficit * 2100;
      const homeY = myFaction === 0 ? 0 : 6;
      for (let sx = 0; sx < 7; sx++) {
        const sIdx = sx * 7 + homeY;
        const sTile = postBoard[sIdx];
        if (sTile.length === 1 && sTile[0].owner === myFaction && sTile[0].locked && sTile[0].rank !== 1) {
          if (sx >= 1 && sx <= 5) positionalScore += 450;
          if (sx >= 2 && sx <= 4) positionalScore += 350;
          for (let oSq = 0; oSq < 49; oSq++) {
            if (oSq === sIdx) continue;
            const oTile = postBoard[oSq];
            if (oTile.length !== 1 || oTile[0].owner !== myFaction) continue;
            const ox = oSq / 7 | 0;
            const oy = oSq % 7;
            const dToOther = Math.max(Math.abs(sx - ox), Math.abs(homeY - oy));
            if (dToOther <= 2) {
              positionalScore += (3 - dToOther) * 650;
            }
          }
          break;
        }
      }
    }
  }
  if (engineBookConfig.enableOpeningBook && turnNumber <= 7) {
    positionalScore += evaluateOpeningBookRules(
      postBoard,
      myFaction,
      opBelief,
      myDrawAfter,
      opBelief.drawPileRemaining,
      turnNumber,
      wasSpawn,
      isIntermediateStep,
      condemnedSq
    );
  }
  if (engineBookConfig.enableEndgameBook) {
    positionalScore += evaluateEndgameBookRules(
      postBoard,
      myFaction,
      opBelief,
      myDrawAfter,
      opBelief.drawPileRemaining,
      turnNumber,
      remainingMyAces,
      totalOpAcesRemaining,
      isIntermediateStep,
      condemnedSq
    );
  }
  if (!isIntermediateStep) {
    const myHash = hashMyBoard(postBoard, myFaction);
    const myNonAceHash = hashMyNonAceBoard(postBoard, myFaction);
    if (globalBeliefTracker.startOfTurnMyHash && myHash === globalBeliefTracker.startOfTurnMyHash) {
      positionalScore -= 25e4;
    } else if (globalBeliefTracker.recentBoardHashes.length > 0) {
      let repHits = 0;
      for (let k = 0; k < globalBeliefTracker.recentBoardHashes.length; k++) {
        const rh = globalBeliefTracker.recentBoardHashes[k];
        if (rh === myHash || rh === myNonAceHash) {
          repHits++;
        }
      }
      if (repHits > 0) {
        positionalScore -= repHits >= 2 ? 22e4 : 95e3;
      }
    }
  }
  return combatScore - threatPenalty + nextTurnStrikeBonus + positionalScore;
}
var ZERO_UNSEEN_BELIEF = {
  unseenAces: 0,
  unseenJoker: false,
  unseenHighCards: { K: 0, Q: 0, J: 0, "10": 0, "9": 0 },
  maxUnseenCourt: 9,
  secondMaxUnseenCourt: 9,
  expectedUnseenCourt: 9,
  drawPileRemaining: 0,
  setupRemainingHidden: 0,
  jokerDrawPileProb: 0,
  suspectedJokerTiles: [],
  suspectedAceTiles: [],
  discreditedAceTiles: [],
  tileAceProb: new Float32Array(49),
  tileJokerProb: new Float32Array(49)
};
function findBestOpponentReplyScore(endBoardAfterMyMoves, myFaction, opBelief, myDraw, opDraw, nextTurn, pvsTimeBudgetMs = 20, myDrawRanks, opDrawRanks) {
  const opFaction = 1 - myFaction;
  const postMyBoard = cloneSimBoard(endBoardAfterMyMoves);
  let initMyAces = 0;
  let initOpRevealedAces = 0;
  let initOpUnrevCards = 0;
  for (let sq = 0; sq < 49; sq++) {
    const t = endBoardAfterMyMoves[sq];
    for (let k = 0; k < t.length; k++) {
      const c = t[k];
      if (c.owner === myFaction) {
        if (c.rank === 1) initMyAces++;
      } else {
        if (c.rank === 1) initOpRevealedAces++;
        else if (c.rank === -1) initOpUnrevCards++;
      }
    }
  }
  const initOpAces = initOpRevealedAces + Math.min(initOpUnrevCards, opBelief.unseenAces);
  const initAceDiffForOp = initOpAces - initMyAces;
  const myAceSqs = [];
  const myStackSqs = [];
  for (let sq = 0; sq < 49; sq++) {
    const t = endBoardAfterMyMoves[sq];
    let myCnt = 0;
    let hasMyAce = false;
    for (let k = 0; k < t.length; k++) {
      if (t[k].owner === myFaction) {
        myCnt++;
        if (t[k].rank === 1) hasMyAce = true;
      }
    }
    if (hasMyAce) myAceSqs.push(sq);
    else if (myCnt >= 2) myStackSqs.push(sq);
  }
  const unrevOpSlots = [];
  for (let i = 0; i < 49; i++) {
    const t = postMyBoard[i];
    if (t.length === 0) continue;
    const x = i / 7 | 0;
    const y = i % 7;
    const opDepth = opFaction === 0 ? y : 6 - y;
    const hasMyCard = t.some((c) => c.owner === myFaction);
    const hasRevOpAceOnSq = t.some((c) => c.owner === opFaction && c.rank === 1);
    const hasRevOpJkrOnSq = t.some((c) => c.owner === opFaction && c.rank === 0);
    const unrevAceProbOnSq = hasRevOpAceOnSq ? 0 : opBelief.tileAceProb[i];
    const unrevJkrProbOnSq = hasRevOpJkrOnSq ? 0 : opBelief.tileJokerProb[i];
    const canBeAce = !hasRevOpAceOnSq && (unrevAceProbOnSq >= 0.05 || globalBeliefTracker.canSquareHoldSetupAce(opFaction, i));
    let assassinThreatScore = unrevAceProbOnSq;
    if (!hasMyCard && unrevAceProbOnSq >= 0.28) {
      for (const aSq of myAceSqs) {
        const ax = aSq / 7 | 0;
        const ay = aSq % 7;
        const d = Math.max(Math.abs(x - ax), Math.abs(y - ay));
        if (d <= 3) assassinThreatScore += (4 - d) * 0.45;
      }
      for (const sSq of myStackSqs) {
        const sx = sSq / 7 | 0;
        const sy = sSq % 7;
        const d = Math.max(Math.abs(x - sx), Math.abs(y - sy));
        if (d <= 3) assassinThreatScore += (4 - d) * 0.35;
      }
    }
    const opCardsCountOnTile = t.filter((c) => c.owner === opFaction).length;
    for (let j = 0; j < t.length; j++) {
      const c = t[j];
      if (c.owner === opFaction && c.rank === -1) {
        unrevOpSlots.push({
          sq: i,
          idx: j,
          aceProb: unrevAceProbOnSq,
          canBeAce,
          assassinThreatScore,
          jokerProb: unrevJkrProbOnSq,
          priority: opCardsCountOnTile * 10 + opDepth * 2 - Math.abs(x - 3),
          contestedByUs: hasMyCard
        });
      }
    }
  }
  const w1AssignedAceSqs = /* @__PURE__ */ new Set();
  let w1AssignedJokerSq = -1;
  const assignDeterminizedWorld = (targetBoard, worldVariant) => {
    if (unrevOpSlots.length === 0) return;
    const assigned = new Uint8Array(unrevOpSlots.length);
    let jokerAssigned = false;
    if (opBelief.unseenJoker) {
      let bestJk = -1;
      let bestJkScore = worldVariant >= 1 ? 0.14 : 0.2;
      for (let k = 0; k < unrevOpSlots.length; k++) {
        const s = unrevOpSlots[k];
        if (worldVariant === 0 && s.contestedByUs && s.jokerProb < 0.18) continue;
        if (worldVariant === 2 && s.sq === w1AssignedJokerSq && unrevOpSlots.length >= 2) continue;
        const jkScore = worldVariant >= 1 ? s.jokerProb + (s.contestedByUs && s.jokerProb >= 0.28 ? 0.25 : 0) + (s.priority >= 15 && s.jokerProb >= 0.22 ? 0.12 : 0) : s.jokerProb;
        if (jkScore > bestJkScore) {
          bestJkScore = jkScore;
          bestJk = k;
        }
      }
      if (bestJk >= 0) {
        const slot = unrevOpSlots[bestJk];
        targetBoard[slot.sq][slot.idx].rank = 0;
        assigned[bestJk] = 1;
        jokerAssigned = true;
        if (worldVariant === 1) w1AssignedJokerSq = slot.sq;
      }
    }
    let acesToAssign = opBelief.unseenAces;
    if (acesToAssign > 0) {
      const aceOrder = unrevOpSlots.map((s, k) => ({
        k,
        score: s.contestedByUs ? -10 + s.aceProb : worldVariant === 2 ? (w1AssignedAceSqs.has(s.sq) ? -2 : 2) + s.assassinThreatScore * 0.7 + s.aceProb : worldVariant === 1 ? s.assassinThreatScore : s.aceProb
      })).sort((a, b) => b.score - a.score);
      const assignedAceSqCount = new Int32Array(49);
      for (let sq = 0; sq < 49; sq++) {
        if (targetBoard[sq].some((c) => c.owner === opFaction && c.rank === 1)) {
          assignedAceSqCount[sq] = 1;
        }
      }
      for (let pass = 0; pass < aceOrder.length && acesToAssign > 0; pass++) {
        const slotIdx = aceOrder[pass].k;
        if (assigned[slotIdx]) continue;
        const slot = unrevOpSlots[slotIdx];
        if (slot.aceProb < 0.05 && !slot.contestedByUs) continue;
        const maxAcesOnSlotSq = worldVariant >= 1 && globalBeliefTracker.getSetupMass(opFaction, slot.sq) >= 1.35 ? 2 : 1;
        if (assignedAceSqCount[slot.sq] < maxAcesOnSlotSq) {
          if (slot.contestedByUs && slot.aceProb < 0.85) continue;
          targetBoard[slot.sq][slot.idx].rank = 1;
          assigned[slotIdx] = 1;
          assignedAceSqCount[slot.sq]++;
          if (worldVariant === 1) w1AssignedAceSqs.add(slot.sq);
          acesToAssign--;
        }
      }
      if (acesToAssign > 0) {
        for (let pass = 0; pass < aceOrder.length && acesToAssign > 0; pass++) {
          const slotIdx = aceOrder[pass].k;
          if (assigned[slotIdx]) continue;
          const slot = unrevOpSlots[slotIdx];
          if (slot.contestedByUs && slot.aceProb < 0.85) continue;
          if (assignedAceSqCount[slot.sq] < 1) {
            targetBoard[slot.sq][slot.idx].rank = 1;
            assigned[slotIdx] = 1;
            assignedAceSqCount[slot.sq]++;
            acesToAssign--;
          }
        }
      }
    }
    if (opBelief.unseenJoker && !jokerAssigned) {
      let bestJk = -1;
      let bestJkScore = 0.18;
      for (let k = 0; k < unrevOpSlots.length; k++) {
        if (assigned[k]) continue;
        const s = unrevOpSlots[k];
        if (s.jokerProb > bestJkScore) {
          bestJkScore = s.jokerProb;
          bestJk = k;
        }
      }
      if (bestJk >= 0) {
        const slot = unrevOpSlots[bestJk];
        targetBoard[slot.sq][slot.idx].rank = 0;
        assigned[bestJk] = 1;
      }
    }
    const courtPool = [];
    for (let k = 0; k < opBelief.unseenHighCards.K; k++) courtPool.push(13);
    for (let k = 0; k < opBelief.unseenHighCards.Q; k++) courtPool.push(12);
    for (let k = 0; k < opBelief.unseenHighCards.J; k++) courtPool.push(11);
    for (let k = 0; k < opBelief.unseenHighCards["10"]; k++) courtPool.push(10);
    for (let k = 0; k < opBelief.unseenHighCards["9"]; k++) courtPool.push(9);
    while (courtPool.length < unrevOpSlots.length) courtPool.push(11);
    const expectedCourtRank = Math.max(9, Math.min(13, Math.round(opBelief.expectedUnseenCourt || 11)));
    const expectedSetupRank = Math.max(
      11,
      Math.min(13, Math.round(opBelief.expectedSetupCourt || opBelief.expectedUnseenCourt || 12))
    );
    const expectedReserveRank = Math.max(
      9,
      Math.min(12, Math.round(opBelief.expectedReserveCourt || opBelief.expectedUnseenCourt || 10))
    );
    const remOrder = unrevOpSlots.map((s, k) => ({
      k,
      prio: s.priority
    })).filter((x) => !assigned[x.k]).sort((a, b) => b.prio - a.prio);
    const cardsAssignedOnSq = new Int32Array(49);
    const secondCourtRank = Math.max(9, Math.min(13, opBelief.secondMaxUnseenCourt || expectedCourtRank));
    for (let r = 0; r < remOrder.length; r++) {
      const slot = unrevOpSlots[remOrder[r].k];
      const opCntOnSq = targetBoard[slot.sq].filter((c) => c.owner === opFaction).length;
      const ordOnSq = cardsAssignedOnSq[slot.sq]++;
      const sqSetupMass = globalBeliefTracker.getSetupMass(opFaction, slot.sq);
      const isSetupOrigin = sqSetupMass >= 0.35;
      if (slot.contestedByUs) {
        if (opCntOnSq === 1) {
          targetBoard[slot.sq][slot.idx].rank = worldVariant === 0 ? isSetupOrigin ? expectedSetupRank : expectedReserveRank : isSetupOrigin ? courtPool[0] || 13 : Math.min(12, expectedReserveRank + 1);
        } else if (ordOnSq === 0) {
          targetBoard[slot.sq][slot.idx].rank = worldVariant === 0 ? isSetupOrigin ? expectedSetupRank : expectedCourtRank : isSetupOrigin ? courtPool[0] || 13 : secondCourtRank;
        } else if (slot.aceProb >= 0.36) {
          targetBoard[slot.sq][slot.idx].rank = worldVariant === 0 ? 9 : slot.aceProb >= 0.58 ? 9 : expectedReserveRank;
        } else {
          targetBoard[slot.sq][slot.idx].rank = worldVariant === 0 ? sqSetupMass >= 1.45 ? expectedCourtRank : expectedReserveRank : sqSetupMass >= 1.65 ? secondCourtRank : Math.min(11, secondCourtRank);
        }
      } else {
        targetBoard[slot.sq][slot.idx].rank = courtPool[r] || 11;
      }
    }
  };
  const resolveTurn1CombatsOnBoard = (targetBoard) => {
    let myA = 0;
    let opA = 0;
    let myLostNonAcePen = 0;
    for (let i = 0; i < 49; i++) {
      const t = targetBoard[i];
      if (t.length === 0) continue;
      const myCards = [];
      const opCards = [];
      for (let j = 0; j < t.length; j++) {
        const c = t[j];
        c.locked = false;
        if (c.owner === myFaction) myCards.push(c);
        else opCards.push(c);
      }
      if (myCards.length > 0 && opCards.length > 0) {
        for (let j = 0; j < myCards.length; j++) myCards[j].revealed = true;
        for (let j = 0; j < opCards.length; j++) opCards[j].revealed = true;
        const res = resolveCombat(myCards, opCards);
        if (res.defenderDies && !res.attackerDies) {
          targetBoard[i] = myCards;
        } else if (res.defenderDies && res.attackerDies) {
          targetBoard[i] = [];
        } else {
          targetBoard[i] = opCards;
          for (let j = 0; j < myCards.length; j++) {
            if (myCards[j].rank !== 1) {
              myLostNonAcePen += myCards[j].rank === 0 ? 14e3 : 4800 + rankPoints(myCards[j].rank) * 160;
            }
          }
        }
      }
      for (let j = 0; j < targetBoard[i].length; j++) {
        const sc = targetBoard[i][j];
        if (sc.rank === 1) {
          if (sc.owner === myFaction) myA++;
          else opA++;
        }
      }
    }
    return { mySurvAces: myA, opSurvAces: opA, myLostNonAcePen };
  };
  assignDeterminizedWorld(postMyBoard, 0);
  const { mySurvAces, opSurvAces, myLostNonAcePen: w0LostPen } = resolveTurn1CombatsOnBoard(postMyBoard);
  if (mySurvAces === 0) return 1e6;
  if (opSurvAces === 0 && opBelief.unseenAces === 0) return -1e6;
  const isEndgamePVS = engineBookConfig.enableEndgameBook && (myDraw + opDraw <= 2 || mySurvAces <= 1 || opSurvAces <= 1);
  const pvsDepth = isEndgamePVS ? 8 : 6;
  const useMultiWorld = unrevOpSlots.length >= 1;
  const useThreeWorlds = unrevOpSlots.length >= 2 && opBelief.unseenAces >= 1;
  const world0Budget = useMultiWorld ? Math.max(8, pvsTimeBudgetMs * (useThreeWorlds ? 0.44 : 0.56) | 0) : pvsTimeBudgetMs;
  const pvsRes0 = runStockfishPVSOnPostTurnBoard(
    postMyBoard,
    myFaction,
    myDraw,
    opDraw,
    nextTurn,
    world0Budget,
    pvsDepth,
    myDrawRanks,
    opDrawRanks,
    opBelief.tileAceProb,
    opBelief.tileJokerProb
  );
  const normalizePvsOpScore = (rawPvsOp, worldMySurvAces, lostNonAcePen = 0) => {
    if (Math.abs(rawPvsOp) >= 8e5) return rawPvsOp;
    const lostMyAcesOnTurn1 = Math.max(0, initMyAces - worldMySurvAces);
    return rawPvsOp + lostMyAcesOnTurn1 * 187e3 + Math.round(lostNonAcePen * 0.65);
  };
  let pvsCombinedOpScore = normalizePvsOpScore(pvsRes0.opScore, mySurvAces, w0LostPen);
  if (useMultiWorld) {
    const world1Board = cloneSimBoard(endBoardAfterMyMoves);
    assignDeterminizedWorld(world1Board, 1);
    const w1Surv = resolveTurn1CombatsOnBoard(world1Board);
    let worstAdvScore = pvsCombinedOpScore;
    if (w1Surv.mySurvAces === 0) {
      worstAdvScore = Math.max(worstAdvScore, 88e4);
    } else if (w1Surv.opSurvAces > 0) {
      const remBudget = Math.max(8, pvsTimeBudgetMs - world0Budget);
      const world1Budget = useThreeWorlds ? Math.max(6, remBudget * 0.58 | 0) : remBudget;
      const pvsRes1 = runStockfishPVSOnPostTurnBoard(
        world1Board,
        myFaction,
        myDraw,
        opDraw,
        nextTurn,
        world1Budget,
        pvsDepth,
        myDrawRanks,
        opDrawRanks,
        opBelief.tileAceProb,
        opBelief.tileJokerProb
      );
      worstAdvScore = Math.max(
        worstAdvScore,
        normalizePvsOpScore(pvsRes1.opScore, w1Surv.mySurvAces, w1Surv.myLostNonAcePen)
      );
      if (useThreeWorlds && worstAdvScore < 8e5) {
        const world2Board = cloneSimBoard(endBoardAfterMyMoves);
        assignDeterminizedWorld(world2Board, 2);
        const w2Surv = resolveTurn1CombatsOnBoard(world2Board);
        if (w2Surv.mySurvAces === 0) {
          worstAdvScore = Math.max(worstAdvScore, 88e4);
        } else if (w2Surv.opSurvAces > 0) {
          const world2Budget = Math.max(5, remBudget - world1Budget);
          const pvsRes2 = runStockfishPVSOnPostTurnBoard(
            world2Board,
            myFaction,
            myDraw,
            opDraw,
            nextTurn,
            world2Budget,
            pvsDepth,
            myDrawRanks,
            opDrawRanks,
            opBelief.tileAceProb,
            opBelief.tileJokerProb
          );
          worstAdvScore = Math.max(
            worstAdvScore,
            normalizePvsOpScore(pvsRes2.opScore, w2Surv.mySurvAces, w2Surv.myLostNonAcePen)
          );
        }
      }
    }
    const baseScore0 = normalizePvsOpScore(pvsRes0.opScore, mySurvAces, w0LostPen);
    if (worstAdvScore > baseScore0) {
      let maxThreatCredibility = 0.22;
      for (const aSq of w1AssignedAceSqs) {
        if (opBelief.tileAceProb[aSq] > maxThreatCredibility) {
          maxThreatCredibility = opBelief.tileAceProb[aSq];
        }
      }
      if (w1AssignedJokerSq >= 0 && opBelief.tileJokerProb[w1AssignedJokerSq] > maxThreatCredibility) {
        maxThreatCredibility = opBelief.tileJokerProb[w1AssignedJokerSq];
      }
      const advWeight = worstAdvScore >= 8e5 ? Math.min(0.48, Math.max(0.24, maxThreatCredibility * 0.9)) : Math.min(0.38, Math.max(0.16, maxThreatCredibility * 0.75));
      pvsCombinedOpScore = Math.round((1 - advWeight) * baseScore0 + advWeight * worstAdvScore);
    }
  }
  const savedStartHash = globalBeliefTracker.startOfTurnMyHash;
  const savedRecent = globalBeliefTracker.recentBoardHashes;
  globalBeliefTracker.startOfTurnMyHash = hashMyBoard(postMyBoard, opFaction);
  globalBeliefTracker.recentBoardHashes = [];
  let maxOpScore = -Infinity;
  let bestOpEndBoard = postMyBoard;
  const recordOpReply = (b, sc) => {
    if (sc > maxOpScore) {
      maxOpScore = sc;
      bestOpEndBoard = b;
    }
  };
  if (opDraw > 0) {
    const opHomeY = opFaction === 0 ? 0 : 6;
    for (let x = 0; x < 7; x++) {
      const sq = x * 7 + opHomeY;
      if (postMyBoard[sq].length === 0) {
        const spBoard = cloneSimBoard(postMyBoard);
        spBoard[sq].push({
          owner: opFaction,
          name: "Q?",
          rank: 11,
          revealed: true,
          locked: false
        });
        const spSc = evaluateTurnEndState(
          spBoard,
          opFaction,
          ZERO_UNSEEN_BELIEF,
          opDraw - 1,
          nextTurn,
          true,
          false
        );
        recordOpReply(spBoard, spSc);
      }
    }
  }
  let unrevFriendlyBackCandidates = 0;
  let myNonAceTwoCardStacks = 0;
  let disguisedJokerTrapBonusForUs = 0;
  for (let sq = 0; sq < 49; sq++) {
    const t = postMyBoard[sq];
    if (t.length === 0) continue;
    const sx = sq / 7 | 0;
    const sy = sq % 7;
    const myDepth = myFaction === 0 ? sy : 6 - sy;
    let mLen = 0;
    let mAllUnrev = true;
    let mHasAce = false;
    let mHasUnrevJoker = false;
    for (let k = 0; k < t.length; k++) {
      if (t[k].owner === myFaction) {
        mLen++;
        if (t[k].revealed) mAllUnrev = false;
        if (t[k].rank === 1) mHasAce = true;
        else if (t[k].rank === 0 && !t[k].revealed) mHasUnrevJoker = true;
      }
    }
    if (mLen >= 1 && mAllUnrev && myDepth <= 1) {
      unrevFriendlyBackCandidates++;
    }
    if (mLen >= 2 && !mHasAce) {
      myNonAceTwoCardStacks++;
    }
    if (mLen === 2 && mHasUnrevJoker && !mHasAce) {
      for (let eSq = 0; eSq < 49; eSq++) {
        const eTile = postMyBoard[eSq];
        const opCnt = eTile.filter((c) => c.owner === opFaction).length;
        if (opCnt >= 2) {
          const ex = eSq / 7 | 0;
          const ey = eSq % 7;
          if (Math.max(Math.abs(sx - ex), Math.abs(sy - ey)) <= 2) {
            disguisedJokerTrapBonusForUs = 5400;
            break;
          }
        }
      }
    }
  }
  const baseNoCombatOpEval = evaluateTurnEndState(
    postMyBoard,
    opFaction,
    ZERO_UNSEEN_BELIEF,
    opDraw,
    nextTurn,
    false,
    false
  );
  const opScannerDistBySq = /* @__PURE__ */ new Map();
  for (let uSq = 0; uSq < 49; uSq++) {
    if (postMyBoard[uSq].some((c) => c.owner === opFaction && !c.locked)) {
      const dm = new Int8Array(49);
      computeStepDistancesFast(postMyBoard, opFaction, uSq, dm);
      opScannerDistBySq.set(uSq, dm);
    }
  }
  if (opScannerDistBySq.size > 0) {
    for (let targetSq = 0; targetSq < 49; targetSq++) {
      const tTile = postMyBoard[targetSq];
      if (!tTile.some((c) => c.owner === myFaction)) continue;
      const targetHasMyAce = tTile.some((c) => c.owner === myFaction && c.rank === 1);
      const targetAceRevealed = tTile.some((c) => c.owner === myFaction && c.rank === 1 && c.revealed);
      const myCntOnTarget = tTile.filter((c) => c.owner === myFaction).length;
      const blindSnipeCred = !targetHasMyAce || targetAceRevealed || unrevFriendlyBackCandidates <= 1 ? 1 : Math.min(
        0.92,
        Math.max(
          0.58,
          1 / unrevFriendlyBackCandidates + (myCntOnTarget >= 2 && myNonAceTwoCardStacks === 0 ? 0.25 : 0.08)
        )
      );
      const scaleBlindSnipeScore = (rawSc, reachSteps) => {
        if (reachSteps <= 1 || blindSnipeCred >= 0.99 || rawSc <= baseNoCombatOpEval) return rawSc;
        const stepCred = reachSteps === 3 && !targetAceRevealed && myCntOnTarget === 1 && initMyAces >= 2 && unrevFriendlyBackCandidates >= 2 ? Math.min(0.22, blindSnipeCred * 0.35) : blindSnipeCred;
        return Math.round(baseNoCombatOpEval + (rawSc - baseNoCombatOpEval) * stepCred);
      };
      for (const [uSq, dm] of opScannerDistBySq.entries()) {
        if (uSq === targetSq) continue;
        const reachSteps = dm[targetSq];
        if (reachSteps >= 1 && reachSteps <= 3) {
          const uTile = postMyBoard[uSq];
          let testedRanksMask = 0;
          for (let slot = 0; slot < uTile.length; slot++) {
            const oc = uTile[slot];
            if (oc.owner !== opFaction || oc.locked) continue;
            if (oc.rank !== 1 && !targetHasMyAce) continue;
            const rBit = 1 << Math.max(0, oc.rank + 1);
            if ((testedRanksMask & rBit) !== 0) continue;
            testedRanksMask |= rBit;
            const strikeBoard = applySimMicroMove(
              postMyBoard,
              { fromIdx: uSq, toIdx: targetSq, cardPosInTile: slot, rank: oc.rank },
              opFaction
            );
            const sc = scaleBlindSnipeScore(
              evaluateTurnEndState(
                strikeBoard,
                opFaction,
                ZERO_UNSEEN_BELIEF,
                opDraw,
                nextTurn,
                false,
                false
              ),
              reachSteps
            );
            recordOpReply(strikeBoard, sc);
            if (oc.rank === 1 && reachSteps === 1 && strikeBoard[uSq].some((c) => c.owner === opFaction && !c.locked && c.rank >= 9)) {
              const gSlot = strikeBoard[uSq].findIndex(
                (c) => c.owner === opFaction && !c.locked && c.rank >= 9
              );
              const gBoard = applySimMicroMove(
                strikeBoard,
                {
                  fromIdx: uSq,
                  toIdx: targetSq,
                  cardPosInTile: gSlot,
                  rank: strikeBoard[uSq][gSlot].rank
                },
                opFaction
              );
              const gSc = evaluateTurnEndState(
                gBoard,
                opFaction,
                ZERO_UNSEEN_BELIEF,
                opDraw,
                nextTurn,
                false,
                false
              );
              recordOpReply(gBoard, gSc);
            }
          }
        }
      }
      if (targetHasMyAce || myCntOnTarget >= 2) {
        const opAttackersToTarget = [];
        for (const [uSq, dm] of opScannerDistBySq.entries()) {
          if (uSq === targetSq) continue;
          const d = dm[targetSq];
          if (d < 1 || d > 2) continue;
          const uTile = postMyBoard[uSq];
          for (let slot = 0; slot < uTile.length; slot++) {
            const oc = uTile[slot];
            if (oc.owner === opFaction && !oc.locked) {
              opAttackersToTarget.push({ sq: uSq, slot, rank: oc.rank, d });
            }
          }
        }
        if (opAttackersToTarget.length >= 2) {
          for (let a = 0; a < opAttackersToTarget.length; a++) {
            for (let b = a + 1; b < opAttackersToTarget.length; b++) {
              const attA = opAttackersToTarget[a];
              const attB = opAttackersToTarget[b];
              if (attA.d + attB.d > 3) continue;
              const b1 = applySimMicroMove(
                postMyBoard,
                { fromIdx: attA.sq, toIdx: targetSq, cardPosInTile: attA.slot, rank: attA.rank },
                opFaction
              );
              const slotB = b1[attB.sq].findIndex(
                (c) => c.owner === opFaction && !c.locked && c.rank === attB.rank
              );
              if (slotB >= 0) {
                const b2 = applySimMicroMove(
                  b1,
                  { fromIdx: attB.sq, toIdx: targetSq, cardPosInTile: slotB, rank: attB.rank },
                  opFaction
                );
                const sc = scaleBlindSnipeScore(
                  evaluateTurnEndState(
                    b2,
                    opFaction,
                    ZERO_UNSEEN_BELIEF,
                    opDraw,
                    nextTurn,
                    false,
                    false
                  ),
                  Math.max(attA.d, attB.d)
                );
                recordOpReply(b2, sc);
                if (attA.d + attB.d === 2 && opAttackersToTarget.length >= 3) {
                  for (let cIdx = b + 1; cIdx < opAttackersToTarget.length; cIdx++) {
                    const attC = opAttackersToTarget[cIdx];
                    if (attC.d !== 1) continue;
                    const slotC = b2[attC.sq].findIndex(
                      (c) => c.owner === opFaction && !c.locked && c.rank === attC.rank
                    );
                    if (slotC >= 0) {
                      const b3 = applySimMicroMove(
                        b2,
                        { fromIdx: attC.sq, toIdx: targetSq, cardPosInTile: slotC, rank: attC.rank },
                        opFaction
                      );
                      const sc3 = scaleBlindSnipeScore(
                        evaluateTurnEndState(
                          b3,
                          opFaction,
                          ZERO_UNSEEN_BELIEF,
                          opDraw,
                          nextTurn,
                          false,
                          false
                        ),
                        Math.max(attA.d, attB.d, attC.d)
                      );
                      recordOpReply(b3, sc3);
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
    for (let opAceSq = 0; opAceSq < 49; opAceSq++) {
      const oaTile = postMyBoard[opAceSq];
      const aceSlot = oaTile.findIndex((c) => c.owner === opFaction && !c.locked && c.rank === 1);
      if (aceSlot < 0) continue;
      const oax = opAceSq / 7 | 0;
      const oay = opAceSq % 7;
      let threatenedByUs = false;
      for (let mSq = 0; mSq < 49; mSq++) {
        if (postMyBoard[mSq].some((c) => c.owner === myFaction)) {
          const mx = mSq / 7 | 0;
          const my = mSq % 7;
          if (Math.max(Math.abs(oax - mx), Math.abs(oay - my)) <= 2) {
            threatenedByUs = true;
            break;
          }
        }
      }
      if (!threatenedByUs) continue;
      for (let dx = -1; dx <= 1; dx++) {
        const nx = oax + dx;
        if (nx < 0 || nx >= 7) continue;
        for (let dy = -1; dy <= 1; dy++) {
          if (dx === 0 && dy === 0) continue;
          const ny = oay + dy;
          if (ny < 0 || ny >= 7) continue;
          const escSq = nx * 7 + ny;
          if (postMyBoard[escSq].some((c) => c.owner === myFaction)) continue;
          const bEsc1 = applySimMicroMove(
            postMyBoard,
            { fromIdx: opAceSq, toIdx: escSq, cardPosInTile: aceSlot, rank: 1 },
            opFaction
          );
          for (let gdx = -1; gdx <= 1; gdx++) {
            const gx = nx + gdx;
            if (gx < 0 || gx >= 7) continue;
            for (let gdy = -1; gdy <= 1; gdy++) {
              if (gdx === 0 && gdy === 0) continue;
              const gy = ny + gdy;
              if (gy < 0 || gy >= 7) continue;
              const gSq = gx * 7 + gy;
              if (bEsc1[gSq].some((c) => c.owner === myFaction)) continue;
              const gSlot = bEsc1[gSq].findIndex(
                (c) => c.owner === opFaction && !c.locked && c.rank >= 9
              );
              if (gSlot >= 0) {
                const bEsc2 = applySimMicroMove(
                  bEsc1,
                  { fromIdx: gSq, toIdx: escSq, cardPosInTile: gSlot, rank: bEsc1[gSq][gSlot].rank },
                  opFaction
                );
                const scEsc = evaluateTurnEndState(
                  bEsc2,
                  opFaction,
                  ZERO_UNSEEN_BELIEF,
                  opDraw,
                  nextTurn,
                  false,
                  false
                );
                recordOpReply(bEsc2, scEsc);
              }
            }
          }
        }
      }
    }
  }
  const m1List = generateSimMicroMoves(postMyBoard, opFaction);
  if (m1List.length === 0) {
    globalBeliefTracker.startOfTurnMyHash = savedStartHash;
    globalBeliefTracker.recentBoardHashes = savedRecent;
    return maxOpScore === -Infinity ? 0 : maxOpScore;
  }
  const camouflagedHomeAceOnPost = new Uint8Array(49);
  const myAceSquaresOnPost = [];
  for (let sq = 0; sq < 49; sq++) {
    const t = postMyBoard[sq];
    let hasMyAce = false;
    let aceRev = false;
    let myCnt = 0;
    for (let k = 0; k < t.length; k++) {
      if (t[k].owner === myFaction) {
        myCnt++;
        if (t[k].rank === 1) {
          hasMyAce = true;
          if (t[k].revealed) aceRev = true;
        }
      }
    }
    if (hasMyAce) {
      const ay = sq % 7;
      const aDepth = myFaction === 0 ? ay : 6 - ay;
      let minOpDist = 99;
      const ax = sq / 7 | 0;
      for (let eSq = 0; eSq < 49; eSq++) {
        if (postMyBoard[eSq].some((c) => c.owner === opFaction)) {
          const d = Math.max(Math.abs(ax - (eSq / 7 | 0)), Math.abs(ay - eSq % 7));
          if (d < minOpDist) minOpDist = d;
        }
      }
      if (!aceRev && aDepth === 0 && myCnt === 1 && initMyAces >= 2 && unrevFriendlyBackCandidates >= 2 && minOpDist >= 3) {
        camouflagedHomeAceOnPost[sq] = 1;
      } else {
        myAceSquaresOnPost.push(sq);
      }
    }
  }
  const opL1 = [];
  for (let i = 0; i < m1List.length; i++) {
    const m1 = m1List[i];
    const b1 = applySimMicroMove(postMyBoard, m1, opFaction);
    let prio = evaluateTurnEndState(
      b1,
      opFaction,
      ZERO_UNSEEN_BELIEF,
      opDraw,
      nextTurn,
      false,
      true
    );
    if (postMyBoard[m1.fromIdx].length >= 2) {
      prio += postMyBoard[m1.toIdx].some((c) => c.owner === myFaction) ? 18500 : 6500;
    }
    const fx = m1.fromIdx / 7 | 0;
    const fy = m1.fromIdx % 7;
    const tx = m1.toIdx / 7 | 0;
    const ty = m1.toIdx % 7;
    for (let a = 0; a < myAceSquaresOnPost.length; a++) {
      const aSq = myAceSquaresOnPost[a];
      const ax = aSq / 7 | 0;
      const ay = aSq % 7;
      const dBefore = Math.max(Math.abs(fx - ax), Math.abs(fy - ay));
      const dAfter = Math.max(Math.abs(tx - ax), Math.abs(ty - ay));
      if (dAfter < dBefore && dAfter <= 2) {
        prio += (3 - dAfter) * (m1.rank === 1 ? 24e3 : 16e3);
      }
    }
    opL1.push({ board: b1, fromIdx: m1.fromIdx, toIdx: m1.toIdx, prio });
  }
  opL1.sort((a, b) => b.prio - a.prio);
  const opBeam1 = opL1.slice(0, 6);
  const opL2Map = /* @__PURE__ */ new Map();
  const opL2BaseSc = /* @__PURE__ */ new Map();
  for (let bIdx = 0; bIdx < opBeam1.length; bIdx++) {
    const n1 = opBeam1[bIdx];
    const m2List = generateSimMicroMoves(n1.board, opFaction);
    if (m2List.length === 0) {
      const sc = evaluateTurnEndState(
        n1.board,
        opFaction,
        ZERO_UNSEEN_BELIEF,
        opDraw,
        nextTurn,
        false,
        false
      );
      recordOpReply(n1.board, sc);
      continue;
    }
    for (let i = 0; i < m2List.length; i++) {
      const m2 = m2List[i];
      if (m2.fromIdx === n1.toIdx && m2.toIdx === n1.fromIdx) continue;
      const b2 = applySimMicroMove(n1.board, m2, opFaction);
      const h2 = hashSimBoard(b2);
      const dstTile = b2[m2.toIdx];
      let baseSc2 = opL2BaseSc.get(h2);
      if (baseSc2 === void 0) {
        baseSc2 = evaluateTurnEndState(
          b2,
          opFaction,
          ZERO_UNSEEN_BELIEF,
          opDraw,
          nextTurn,
          false,
          true
        );
        opL2BaseSc.set(h2, baseSc2);
      }
      let prio = baseSc2;
      let hasMyCard = false;
      let opCnt = 0;
      for (let k = 0; k < dstTile.length; k++) {
        if (dstTile[k].owner === myFaction) hasMyCard = true;
        else opCnt++;
      }
      if (hasMyCard) prio += 12e3;
      if (opCnt >= 2) prio += 5500 * opCnt;
      if (m2.fromIdx === n1.fromIdx && m2.toIdx === n1.toIdx) prio += 8500;
      const toX = m2.toIdx / 7 | 0;
      const toY = m2.toIdx % 7;
      for (let dx = -1; dx <= 1; dx++) {
        const nx = toX + dx;
        if (nx < 0 || nx >= 7) continue;
        for (let dy = -1; dy <= 1; dy++) {
          if (dx === 0 && dy === 0) continue;
          const ny = toY + dy;
          if (ny < 0 || ny >= 7) continue;
          const adjTile = b2[nx * 7 + ny];
          for (let k = 0; k < adjTile.length; k++) {
            if (adjTile[k].owner === myFaction) {
              prio += 16e3;
              break;
            }
          }
        }
      }
      const prev = opL2Map.get(h2);
      if (!prev || prio > prev.prio) {
        opL2Map.set(h2, { board: b2, fromIdx: m2.fromIdx, toIdx: m2.toIdx, prio });
      }
    }
  }
  const opBeam2 = Array.from(opL2Map.values()).sort((a, b) => b.prio - a.prio).slice(0, 6);
  const evalOpHashes = /* @__PURE__ */ new Set();
  for (let bIdx = 0; bIdx < opBeam2.length; bIdx++) {
    const n2 = opBeam2[bIdx];
    const m3List = generateSimMicroMoves(n2.board, opFaction);
    if (m3List.length === 0) {
      const sc = evaluateTurnEndState(
        n2.board,
        opFaction,
        ZERO_UNSEEN_BELIEF,
        opDraw,
        nextTurn,
        false,
        false
      );
      recordOpReply(n2.board, sc);
      continue;
    }
    for (let i = 0; i < m3List.length; i++) {
      const m3 = m3List[i];
      if (m3.fromIdx === n2.toIdx && m3.toIdx === n2.fromIdx) continue;
      if (camouflagedHomeAceOnPost[m3.toIdx] === 1) continue;
      const dst = n2.board[m3.toIdx];
      if (dst.length === 0 && m3.rank !== 1 && m3.fromIdx !== n2.toIdx && m3.fromIdx !== n2.fromIdx) {
        const fy = m3.fromIdx % 7;
        const ty = m3.toIdx % 7;
        const isForward = opFaction === 0 ? ty > fy : ty < fy;
        if (!isForward || bIdx >= 3 || i > 10) continue;
      }
      const b3 = applySimMicroMove(n2.board, m3, opFaction);
      const h3 = hashSimBoard(b3);
      if (evalOpHashes.has(h3)) continue;
      evalOpHashes.add(h3);
      const sc = evaluateTurnEndState(
        b3,
        opFaction,
        ZERO_UNSEEN_BELIEF,
        opDraw,
        nextTurn,
        false,
        false
      );
      recordOpReply(b3, sc);
    }
  }
  let turn3ForcingBonusForUs = 0;
  if (maxOpScore < 11e4 && bestOpEndBoard) {
    const postTurn2 = cloneSimBoard(bestOpEndBoard);
    let mySurvAcesAfterT2 = 0;
    for (let sq = 0; sq < 49; sq++) {
      const t = postTurn2[sq];
      if (t.length === 0) continue;
      const opC = [];
      const myC = [];
      for (let k = 0; k < t.length; k++) {
        t[k].locked = false;
        if (t[k].owner === opFaction) opC.push(t[k]);
        else myC.push(t[k]);
      }
      if (opC.length > 0 && myC.length > 0) {
        const res = resolveCombat(opC, myC);
        if (res.defenderDies && !res.attackerDies) postTurn2[sq] = opC;
        else if (res.defenderDies && res.attackerDies) postTurn2[sq] = [];
        else postTurn2[sq] = myC;
      }
      for (let k = 0; k < postTurn2[sq].length; k++) {
        if (postTurn2[sq][k].owner === myFaction && postTurn2[sq][k].rank === 1) {
          mySurvAcesAfterT2++;
        }
      }
    }
    if (mySurvAcesAfterT2 > 0) {
      for (let eSq = 0; eSq < 49; eSq++) {
        const eTile = postTurn2[eSq];
        if (!eTile.some((c) => c.owner === opFaction)) continue;
        let opDefPts = 0;
        let opCnt = 0;
        let opHasAce = false;
        let opHasJoker = false;
        for (let k = 0; k < eTile.length; k++) {
          const ec = eTile[k];
          if (ec.owner === opFaction) {
            opCnt++;
            opDefPts += rankPoints(ec.rank);
            if (ec.rank === 1) opHasAce = true;
            else if (ec.rank === 0) opHasJoker = true;
          }
        }
        const pAce = opHasAce ? 1 : opBelief.tileAceProb[eSq];
        if (pAce < 0.35 && opCnt < 2) continue;
        const ex = eSq / 7 | 0;
        const ey = eSq % 7;
        let d1Top0 = 0;
        let d1Top1 = 0;
        let d2Top0 = 0;
        let reachAces = 0;
        for (let mSq = 0; mSq < 49; mSq++) {
          if (mSq === eSq) continue;
          const mTile = postTurn2[mSq];
          if (!mTile.some((c) => c.owner === myFaction)) continue;
          const mx = mSq / 7 | 0;
          const my = mSq % 7;
          const d = Math.max(Math.abs(mx - ex), Math.abs(my - ey));
          if (d < 1 || d > 2) continue;
          for (let k = 0; k < mTile.length; k++) {
            const mc = mTile[k];
            if (mc.owner !== myFaction) continue;
            if (mc.rank === 1 && (mySurvAcesAfterT2 >= 2 || opHasAce)) {
              reachAces++;
            }
            const pts = rankPoints(mc.rank);
            if (d === 1) {
              if (pts >= d1Top0) {
                d1Top1 = d1Top0;
                d1Top0 = pts;
              } else if (pts > d1Top1) {
                d1Top1 = pts;
              }
            } else if (d === 2 && pts > d2Top0) {
              d2Top0 = pts;
            }
          }
        }
        const t3ReachPts = Math.max(d1Top0 + d1Top1, d1Top0 + d2Top0);
        const verifiedT3Kill = !opHasJoker && t3ReachPts > opDefPts || !opHasJoker && reachAces >= 1 && pAce >= 0.45 || opHasJoker && reachAces >= 2;
        if (verifiedT3Kill) {
          if (pAce >= 0.35) {
            turn3ForcingBonusForUs = Math.max(turn3ForcingBonusForUs, Math.round(16500 * pAce));
          } else if (opCnt >= 2) {
            turn3ForcingBonusForUs = Math.max(turn3ForcingBonusForUs, 4200);
          }
        }
      }
    }
  }
  globalBeliefTracker.startOfTurnMyHash = savedStartHash;
  globalBeliefTracker.recentBoardHashes = savedRecent;
  const beamOpScore = (maxOpScore === -Infinity ? 0 : maxOpScore) - turn3ForcingBonusForUs - disguisedJokerTrapBonusForUs;
  const effectivePvsOpScore = opBelief.unseenAces > 0 ? Math.max(pvsCombinedOpScore, beamOpScore - 28e3) : pvsCombinedOpScore;
  let rawReplyScore;
  if (effectivePvsOpScore >= 8e5 || beamOpScore >= 8e5) {
    rawReplyScore = Math.max(effectivePvsOpScore, beamOpScore);
  } else if (effectivePvsOpScore <= -8e5 && opBelief.unseenAces === 0) {
    rawReplyScore = Math.min(effectivePvsOpScore, beamOpScore);
  } else {
    rawReplyScore = Math.round(0.55 * beamOpScore + 0.45 * effectivePvsOpScore);
  }
  return rawReplyScore;
}
function chooseGrandmasterAction(state, skipMinimax = false) {
  if (skipMinimax) {
    const sq = [...globalBeliefTracker.plannedTurnQueue];
    const st = globalBeliefTracker.plannedTurnNumber;
    const sf = globalBeliefTracker.plannedTurnFaction;
    const sh = globalBeliefTracker.startOfTurnMyHash;
    const sr = [...globalBeliefTracker.recentBoardHashes];
    const pt = globalBeliefTracker.prevStepTurn;
    const pf = globalBeliefTracker.prevStepFaction;
    const pfi = globalBeliefTracker.prevStepFromIdx;
    const pti = globalBeliefTracker.prevStepToIdx;
    try {
      return chooseGrandmasterActionImpl(state, true);
    } finally {
      globalBeliefTracker.plannedTurnQueue = sq;
      globalBeliefTracker.plannedTurnNumber = st;
      globalBeliefTracker.plannedTurnFaction = sf;
      globalBeliefTracker.startOfTurnMyHash = sh;
      globalBeliefTracker.recentBoardHashes = sr;
      globalBeliefTracker.prevStepTurn = pt;
      globalBeliefTracker.prevStepFaction = pf;
      globalBeliefTracker.prevStepFromIdx = pfi;
      globalBeliefTracker.prevStepToIdx = pti;
    }
  }
  return chooseGrandmasterActionImpl(state, false);
}
function chooseGrandmasterActionImpl(state, skipMinimax = false) {
  if (!state || !state.legal || state.legal.length === 0 || state.phase !== "play") {
    return null;
  }
  if (!skipMinimax || state.publicLog && state.publicLog.length > 0) {
    globalBeliefTracker.observeState(state);
  }
  const myFaction = state.mover;
  const movesRem = Math.max(1, Math.min(3, state.movesRemaining || 3));
  const initialBoard = createInitialSimBoard(state);
  if (movesRem === 3) {
    const startMyHash = hashMyBoard(initialBoard, myFaction);
    const startNonAceHash = hashMyNonAceBoard(initialBoard, myFaction);
    globalBeliefTracker.startOfTurnMyHash = startMyHash;
    if (globalBeliefTracker.recentBoardHashes.length === 0 || globalBeliefTracker.recentBoardHashes[globalBeliefTracker.recentBoardHashes.length - 1] !== startMyHash) {
      globalBeliefTracker.recentBoardHashes.push(startMyHash);
      if (startNonAceHash !== 0) {
        globalBeliefTracker.recentBoardHashes.push(startNonAceHash);
      }
      while (globalBeliefTracker.recentBoardHashes.length > 24) {
        globalBeliefTracker.recentBoardHashes.shift();
      }
    }
  }
  let warmPlannedStep = null;
  let warmPlannedSecondStep = null;
  if (movesRem < 3 && globalBeliefTracker.plannedTurnNumber === state.turn && globalBeliefTracker.plannedTurnFaction === myFaction && globalBeliefTracker.plannedTurnQueue.length > 0) {
    warmPlannedStep = globalBeliefTracker.plannedTurnQueue[0];
    if (globalBeliefTracker.plannedTurnQueue.length > 1) {
      warmPlannedSecondStep = globalBeliefTracker.plannedTurnQueue[1];
    }
  }
  const banReverseFromIdx = movesRem < 3 && globalBeliefTracker.prevStepTurn === state.turn && globalBeliefTracker.prevStepFaction === myFaction ? globalBeliefTracker.prevStepToIdx : -1;
  const banReverseToIdx = movesRem < 3 && globalBeliefTracker.prevStepTurn === state.turn && globalBeliefTracker.prevStepFaction === myFaction ? globalBeliefTracker.prevStepFromIdx : -1;
  if (!skipMinimax && movesRem < 3 && warmPlannedStep !== null) {
    let matchedIdx = -1;
    for (let i = 0; i < state.legal.length; i++) {
      const act = state.legal[i];
      if (act.spawn || !act.from || !act.to) continue;
      const fx = Array.isArray(act.from) ? act.from[0] : act.from.x;
      const fy = Array.isArray(act.from) ? act.from[1] : act.from.y;
      const tx = Array.isArray(act.to) ? act.to[0] : act.to.x;
      const ty = Array.isArray(act.to) ? act.to[1] : act.to.y;
      const fromIdx = fx * 7 + fy;
      const toIdx = tx * 7 + ty;
      if (banReverseFromIdx >= 0 && fromIdx === banReverseFromIdx && toIdx === banReverseToIdx) {
        continue;
      }
      if (fx === warmPlannedStep.fromX && fy === warmPlannedStep.fromY && tx === warmPlannedStep.toX && ty === warmPlannedStep.toY) {
        const r = parseCardRank(act.card || act.name, act.cardRank);
        if (warmPlannedStep.rank === -1 || r === warmPlannedStep.rank) {
          matchedIdx = i;
          break;
        }
        if (matchedIdx === -1) matchedIdx = i;
      }
    }
    if (matchedIdx !== -1) {
      globalBeliefTracker.plannedTurnQueue = globalBeliefTracker.plannedTurnQueue.slice(1);
      globalBeliefTracker.prevStepTurn = state.turn;
      globalBeliefTracker.prevStepFaction = myFaction;
      globalBeliefTracker.prevStepFromIdx = warmPlannedStep.fromX * 7 + warmPlannedStep.fromY;
      globalBeliefTracker.prevStepToIdx = warmPlannedStep.toX * 7 + warmPlannedStep.toY;
      const chosen = state.legal[matchedIdx];
      return {
        actionIndex: matchedIdx,
        score: 0,
        reason: `Verified Turn Plan: ${chosen.card || chosen.name || "Card"} (${warmPlannedStep.fromX},${warmPlannedStep.fromY})->(${warmPlannedStep.toX},${warmPlannedStep.toY})`
      };
    }
  }
  const opFaction = 1 - myFaction;
  const opBelief = computeBelief(state.board, state.draw, opFaction);
  const myBelief = computeBelief(state.board, state.draw, myFaction);
  const buildUnseenDrawRanks = (b) => {
    const out = [];
    const hc = b.unseenHighCards;
    for (let k = 0; k < (hc.K || 0); k++) out.push(13);
    for (let k = 0; k < (hc.Q || 0); k++) out.push(12);
    for (let k = 0; k < (hc.J || 0); k++) out.push(11);
    for (let k = 0; k < (hc["10"] || 0); k++) out.push(10);
    for (let k = 0; k < (hc["9"] || 0); k++) out.push(9);
    if (b.unseenJoker) out.push(0);
    while (out.length < 6) out.push(10);
    return out;
  };
  const myDrawRanks = state.drawPileRanks?.[myFaction] ?? buildUnseenDrawRanks(myBelief);
  const opDrawRanks = state.drawPileRanks?.[opFaction] ?? buildUnseenDrawRanks(opBelief);
  const nextMySpawnRank = Math.round(myBelief.expectedUnseenCourt || 10);
  const interpositionBonusSq = new Int32Array(49);
  const rootMyAceSqs = [];
  for (let sq = 0; sq < 49; sq++) {
    if (initialBoard[sq].some((c) => c.owner === myFaction && c.rank === 1)) {
      rootMyAceSqs.push(sq);
    }
  }
  for (let a = 0; a < rootMyAceSqs.length; a++) {
    const aSq = rootMyAceSqs[a];
    const ax = aSq / 7 | 0;
    const ay = aSq % 7;
    const aDepth = myFaction === 0 ? ay : 6 - ay;
    const aTile = initialBoard[aSq];
    const aceRev = aTile.some((c) => c.owner === myFaction && c.rank === 1 && c.revealed);
    const maxThreatDist = !aceRev && aDepth === 0 && aTile.length === 1 && rootMyAceSqs.length >= 2 ? 2 : 3;
    interpositionBonusSq[aSq] += 6e3;
    for (let eSq = 0; eSq < 49; eSq++) {
      const eTile = initialBoard[eSq];
      if (!eTile.some((c) => c.owner === opFaction)) continue;
      const ex = eSq / 7 | 0;
      const ey = eSq % 7;
      const d = Math.max(Math.abs(ax - ex), Math.abs(ay - ey));
      const eIsLikelyAce = eTile.some((c) => c.owner === opFaction && c.rank === 1) || opBelief.tileAceProb[eSq] >= 0.32;
      if (d >= 1 && (d <= maxThreatDist || d === 3 && eIsLikelyAce)) {
        interpositionBonusSq[eSq] += 11e3;
        for (let mSq = 0; mSq < 49; mSq++) {
          const mx = mSq / 7 | 0;
          const my = mSq % 7;
          const d1 = Math.max(Math.abs(ex - mx), Math.abs(ey - my));
          const d2 = Math.max(Math.abs(mx - ax), Math.abs(my - ay));
          if (d1 >= 1 && d2 >= 1 && d1 + d2 === d) {
            interpositionBonusSq[mSq] += 7500;
          }
        }
      }
    }
  }
  const computeUnnecessaryAceMovePenalty = (boardBeforeMove, fromSq, toSq, movedRank) => {
    if (movedRank !== 1) return 0;
    const toTile = boardBeforeMove[toSq];
    if (toTile.length > 0) return 0;
    const fromTile = boardBeforeMove[fromSq];
    let acesOnFrom = 0;
    for (let k = 0; k < fromTile.length; k++) {
      if (fromTile[k].owner === myFaction && fromTile[k].rank === 1) acesOnFrom++;
    }
    if (acesOnFrom >= 2) return 0;
    const fx = fromSq / 7 | 0;
    const fy = fromSq % 7;
    const tx = toSq / 7 | 0;
    const ty = toSq % 7;
    const fromDepth = myFaction === 0 ? fy : 6 - fy;
    const toDepth = myFaction === 0 ? ty : 6 - ty;
    if (fromDepth >= 1 && toDepth < fromDepth) return 0;
    const aceIsRevealed = fromTile.some((c) => c.owner === myFaction && c.rank === 1 && c.revealed);
    const isCamouflagedHomeAce = !aceIsRevealed && fromDepth === 0 && fromTile.length === 1 && rootMyAceSqs.length >= 2;
    for (let eSq = 0; eSq < 49; eSq++) {
      const eTile = boardBeforeMove[eSq];
      if (!eTile.some((c) => c.owner === opFaction)) continue;
      const ex = eSq / 7 | 0;
      const ey = eSq % 7;
      const dBefore = Math.max(Math.abs(fx - ex), Math.abs(fy - ey));
      const dAfter = Math.max(Math.abs(tx - ex), Math.abs(ty - ey));
      const eIsLikelyAce = eTile.some((c) => c.owner === opFaction && c.rank === 1) || opBelief.tileAceProb[eSq] >= 0.32;
      if (dBefore <= (isCamouflagedHomeAce && !eIsLikelyAce ? 2 : 3) && dAfter >= dBefore) {
        return 0;
      }
    }
    if (!aceIsRevealed && fromTile.length === 1 && toDepth <= 1) {
      let safeAtTo = true;
      for (let oSq = 0; oSq < 49; oSq++) {
        if (oSq === fromSq) continue;
        const oTile = boardBeforeMove[oSq];
        if (oTile.length === 0) continue;
        const ox = oSq / 7 | 0;
        const oy = oSq % 7;
        if (oTile.some((c) => c.owner === opFaction) && Math.max(Math.abs(tx - ox), Math.abs(ty - oy)) <= 3) {
          safeAtTo = false;
          break;
        }
        if (oTile.some((c) => c.owner === myFaction && c.rank === 1) && Math.abs(tx - ox) < 2) {
          safeAtTo = false;
          break;
        }
      }
      if (safeAtTo) {
        return 5500;
      }
    }
    return toDepth > fromDepth ? 65e3 : 45e3;
  };
  const candidatesByFirstIdx = /* @__PURE__ */ new Map();
  const recordCandidate = (firstIdx, firstDesc, followUps, endBoard, rawScore) => {
    const endHash = hashSimBoard(endBoard);
    const list = candidatesByFirstIdx.get(firstIdx) || [];
    const existingSameHash = list.findIndex((c) => c.endHash === endHash);
    if (existingSameHash >= 0) {
      if (rawScore > list[existingSameHash].turn1Score) {
        list[existingSameHash] = {
          firstIdx,
          firstDesc,
          followUps,
          endBoard,
          endHash,
          turn1Score: rawScore
        };
        list.sort((a, b) => b.turn1Score - a.turn1Score);
      }
      return;
    }
    list.push({
      firstIdx,
      firstDesc,
      followUps,
      endBoard,
      endHash,
      turn1Score: rawScore
    });
    list.sort((a, b) => b.turn1Score - a.turn1Score);
    if (list.length > 4) list.pop();
    candidatesByFirstIdx.set(firstIdx, list);
  };
  state.legal.forEach((act, idx) => {
    if (!act.spawn) return;
    const afterSpawnBoard = applyLegalActionToSim(initialBoard, act, myFaction, nextMySpawnRank);
    const toX = Array.isArray(act.to) ? act.to[0] : act.to.x;
    const toY = Array.isArray(act.to) ? act.to[1] : act.to.y;
    let score = evaluateTurnEndState(
      afterSpawnBoard,
      myFaction,
      opBelief,
      Math.max(0, (state.draw[myFaction] || 0) - 1),
      state.turn,
      true,
      false
    );
    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        const nx = toX + dx;
        const ny = toY + dy;
        if (nx >= 0 && nx < 7 && ny >= 0 && ny < 7) {
          const adj = initialBoard[nx * 7 + ny].filter((c) => c.owner === myFaction);
          if (adj.some((c) => c.rank === 1 && adj.length === 1)) {
            score += 1200;
          } else if (adj.length > 0) {
            score += 300;
          }
        }
      }
    }
    recordCandidate(idx, `Deploy reinforcement onto (${toX}, ${toY})`, [], afterSpawnBoard, score);
  });
  const level1Nodes = [];
  state.legal.forEach((act, idx) => {
    if (act.spawn) return;
    const b1 = applyLegalActionToSim(initialBoard, act, myFaction);
    const fx = act.from ? Array.isArray(act.from) ? act.from[0] : act.from.x : 0;
    const fy = act.from ? Array.isArray(act.from) ? act.from[1] : act.from.y : 0;
    const tx = Array.isArray(act.to) ? act.to[0] : act.to.x;
    const ty = Array.isArray(act.to) ? act.to[1] : act.to.y;
    const fromIdx = fx * 7 + fy;
    const toIdx = tx * 7 + ty;
    if (banReverseFromIdx >= 0 && fromIdx === banReverseFromIdx && toIdx === banReverseToIdx && state.legal.length > 1) {
      return;
    }
    if (movesRem === 2 && banReverseFromIdx >= 0 && banReverseToIdx >= 0 && fromIdx === banReverseFromIdx && !initialBoard[banReverseFromIdx].some((c) => c.owner === opFaction) && !initialBoard[toIdx].some((c) => c.owner === myFaction)) {
      const pfx = banReverseToIdx / 7 | 0;
      const pfy = banReverseToIdx % 7;
      if (Math.max(Math.abs(tx - pfx), Math.abs(ty - pfy)) <= 1 && state.legal.length > 2) {
        return;
      }
    }
    const movedRank1 = parseCardRank(act.card || act.name, act.cardRank);
    const aceShufflePen1 = computeUnnecessaryAceMovePenalty(initialBoard, fromIdx, toIdx, movedRank1);
    const desc = `${act.card || act.name || "Card"} (${fx},${fy})->(${tx},${ty})`;
    const matchesWarmPlan = warmPlannedStep !== null && fx === warmPlannedStep.fromX && fy === warmPlannedStep.fromY && tx === warmPlannedStep.toX && ty === warmPlannedStep.toY && (warmPlannedStep.rank === -1 || movedRank1 === warmPlannedStep.rank);
    const warmBonus = matchesWarmPlan ? 11500 : 0;
    if (movesRem === 1) {
      const sc = evaluateTurnEndState(
        b1,
        myFaction,
        opBelief,
        state.draw[myFaction] || 0,
        state.turn,
        false,
        false
      ) + warmBonus - aceShufflePen1;
      recordCandidate(idx, desc, [], b1, sc);
    } else {
      let interScore = evaluateTurnEndState(
        b1,
        myFaction,
        opBelief,
        state.draw[myFaction] || 0,
        state.turn,
        false,
        true
      ) + warmBonus - aceShufflePen1;
      if (initialBoard[fromIdx].length >= 2) {
        interScore += initialBoard[toIdx].some((c) => c.owner === opFaction) ? 22e3 : 5500;
      }
      if (interpositionBonusSq[toIdx] > 0) {
        interScore += interpositionBonusSq[toIdx];
      }
      level1Nodes.push({
        board: b1,
        firstIdx: idx,
        firstDesc: desc,
        lastFromIdx: fromIdx,
        lastToIdx: toIdx,
        heuristic: interScore,
        cumulPen: aceShufflePen1,
        followUps: []
      });
    }
  });
  if (movesRem === 3) {
    state.legal.forEach((act, idx) => {
      if (act.spawn || !act.from || !act.to) return;
      const fx = Array.isArray(act.from) ? act.from[0] : act.from.x;
      const fy = Array.isArray(act.from) ? act.from[1] : act.from.y;
      const tx = Array.isArray(act.to) ? act.to[0] : act.to.x;
      const ty = Array.isArray(act.to) ? act.to[1] : act.to.y;
      const fromIdx = fx * 7 + fy;
      const toIdx = tx * 7 + ty;
      const movedRank1 = parseCardRank(act.card || act.name, act.cardRank);
      const myFromCards = initialBoard[fromIdx].filter((c) => c.owner === myFaction && !c.locked);
      const myToCards = initialBoard[toIdx].filter((c) => c.owner === myFaction);
      const opOnTo = initialBoard[toIdx].some((c) => c.owner === opFaction);
      if (myFromCards.length === 3 && myToCards.length <= 1) {
        const b1 = applyLegalActionToSim(initialBoard, act, myFaction);
        const rem1 = b1[fromIdx].findIndex((c) => c.owner === myFaction && !c.locked);
        if (rem1 >= 0) {
          const r2 = b1[fromIdx][rem1].rank;
          const b2 = applySimMicroMove(
            b1,
            { fromIdx, toIdx, cardPosInTile: rem1, rank: r2 },
            myFaction
          );
          const rem2 = b2[fromIdx].findIndex((c) => c.owner === myFaction && !c.locked);
          if (rem2 >= 0) {
            const r3 = b2[fromIdx][rem2].rank;
            const b3 = applySimMicroMove(
              b2,
              { fromIdx, toIdx, cardPosInTile: rem2, rank: r3 },
              myFaction
            );
            const sc = evaluateTurnEndState(
              b3,
              myFaction,
              opBelief,
              state.draw[myFaction] || 0,
              state.turn,
              false,
              false
            );
            recordCandidate(
              idx,
              `Phalanx Shift (${fx},${fy})->(${tx},${ty})`,
              [
                { fromX: fx, fromY: fy, toX: tx, toY: ty, rank: r2 },
                { fromX: fx, fromY: fy, toX: tx, toY: ty, rank: r3 }
              ],
              b3,
              sc
            );
          }
        }
      }
      if (myFromCards.length === 2 && myToCards.length <= 2 && !opOnTo) {
        const b1 = applyLegalActionToSim(initialBoard, act, myFaction);
        const pen1 = computeUnnecessaryAceMovePenalty(initialBoard, fromIdx, toIdx, movedRank1);
        const rem1 = b1[fromIdx].findIndex((c) => c.owner === myFaction && !c.locked);
        if (rem1 >= 0 && !(movedRank1 === 1 && pen1 > 0)) {
          const r2 = b1[fromIdx][rem1].rank;
          for (let dxm = -1; dxm <= 1; dxm++) {
            const mx = fx + dxm;
            if (mx < 0 || mx >= 7) continue;
            for (let dym = -1; dym <= 1; dym++) {
              if (dxm === 0 && dym === 0) continue;
              const my = fy + dym;
              if (my < 0 || my >= 7) continue;
              if (mx === tx && my === ty) continue;
              if (Math.max(Math.abs(mx - tx), Math.abs(my - ty)) !== 1) continue;
              const midIdx = mx * 7 + my;
              if (b1[midIdx].some((c) => c.owner === opFaction)) continue;
              if (b1[midIdx].filter((c) => c.owner === myFaction).length >= 4) continue;
              const pen2 = computeUnnecessaryAceMovePenalty(b1, fromIdx, midIdx, r2);
              if (r2 === 1 && pen2 > 0) continue;
              const b2 = applySimMicroMove(
                b1,
                { fromIdx, toIdx: midIdx, cardPosInTile: rem1, rank: r2 },
                myFaction
              );
              const slotMid = b2[midIdx].findIndex(
                (c) => c.owner === myFaction && !c.locked && c.rank === r2
              );
              if (slotMid >= 0) {
                const pen3 = computeUnnecessaryAceMovePenalty(b2, midIdx, toIdx, r2);
                const b3 = applySimMicroMove(
                  b2,
                  { fromIdx: midIdx, toIdx, cardPosInTile: slotMid, rank: r2 },
                  myFaction
                );
                const sc = evaluateTurnEndState(
                  b3,
                  myFaction,
                  opBelief,
                  state.draw[myFaction] || 0,
                  state.turn,
                  false,
                  false
                ) - pen1 - pen2 - pen3 - 8200;
                recordCandidate(
                  idx,
                  `2-Card Intact Shift (${fx},${fy})->(${tx},${ty})`,
                  [
                    { fromX: fx, fromY: fy, toX: mx, toY: my, rank: r2 },
                    { fromX: mx, fromY: my, toX: tx, toY: ty, rank: r2 }
                  ],
                  b3,
                  sc
                );
              }
            }
          }
        }
      }
      if (myFromCards.length >= 2 && myToCards.length <= 1) {
        const b1 = applyLegalActionToSim(initialBoard, act, myFaction);
        let testedSecondRanksMask = 0;
        for (let rem1 = 0; rem1 < b1[fromIdx].length; rem1++) {
          const c2 = b1[fromIdx][rem1];
          if (c2.owner !== myFaction || c2.locked) continue;
          const r2 = c2.rank;
          const r2Bit = 1 << Math.max(0, r2 + 2);
          if ((testedSecondRanksMask & r2Bit) !== 0) continue;
          testedSecondRanksMask |= r2Bit;
          const b2 = applySimMicroMove(
            b1,
            { fromIdx, toIdx, cardPosInTile: rem1, rank: r2 },
            myFaction
          );
          const step2AttackPlan = {
            fromX: fx,
            fromY: fy,
            toX: tx,
            toY: ty,
            rank: r2
          };
          const m3Cands = generateSimMicroMoves(b2, myFaction);
          for (let m3i = 0; m3i < m3Cands.length; m3i++) {
            const m3 = m3Cands[m3i];
            if (m3.fromIdx === toIdx && !b2[m3.toIdx].some((c) => c.owner === opFaction)) continue;
            const pen3 = computeUnnecessaryAceMovePenalty(b2, m3.fromIdx, m3.toIdx, m3.rank);
            if (m3.rank === 1 && pen3 > 0) continue;
            const b3 = applySimMicroMove(b2, m3, myFaction);
            const sc = evaluateTurnEndState(
              b3,
              myFaction,
              opBelief,
              state.draw[myFaction] || 0,
              state.turn,
              false,
              false
            ) - pen3;
            recordCandidate(
              idx,
              `2-Card Stack Plan (${fx},${fy})->(${tx},${ty})`,
              [
                step2AttackPlan,
                {
                  fromX: m3.fromIdx / 7 | 0,
                  fromY: m3.fromIdx % 7,
                  toX: m3.toIdx / 7 | 0,
                  toY: m3.toIdx % 7,
                  rank: m3.rank
                }
              ],
              b3,
              sc
            );
          }
        }
      }
      if (opOnTo && myToCards.length <= 2) {
        const b1 = applyLegalActionToSim(initialBoard, act, myFaction);
        for (let auxSq = 0; auxSq < 49; auxSq++) {
          if (auxSq === toIdx) continue;
          const ax = auxSq / 7 | 0;
          const ay = auxSq % 7;
          if (Math.max(Math.abs(ax - tx), Math.abs(ay - ty)) !== 2) continue;
          if (b1[auxSq].some((c) => c.owner === opFaction)) continue;
          const auxSlot = b1[auxSq].findIndex((c) => c.owner === myFaction && !c.locked);
          if (auxSlot < 0) continue;
          const auxRank = b1[auxSq][auxSlot].rank;
          for (let dxm = -1; dxm <= 1; dxm++) {
            const mx = ax + dxm;
            if (mx < 0 || mx >= 7) continue;
            for (let dym = -1; dym <= 1; dym++) {
              if (dxm === 0 && dym === 0) continue;
              const my = ay + dym;
              if (my < 0 || my >= 7) continue;
              if (Math.max(Math.abs(mx - tx), Math.abs(my - ty)) !== 1) continue;
              const midIdx = mx * 7 + my;
              if (b1[midIdx].some((c) => c.owner === opFaction)) continue;
              if (b1[midIdx].filter((c) => c.owner === myFaction).length >= 4) continue;
              const b2 = applySimMicroMove(
                b1,
                { fromIdx: auxSq, toIdx: midIdx, cardPosInTile: auxSlot, rank: auxRank },
                myFaction
              );
              const midSlot = b2[midIdx].findIndex(
                (c) => c.owner === myFaction && !c.locked && c.rank === auxRank
              );
              if (midSlot >= 0) {
                const b3 = applySimMicroMove(
                  b2,
                  { fromIdx: midIdx, toIdx, cardPosInTile: midSlot, rank: auxRank },
                  myFaction
                );
                const sc = evaluateTurnEndState(
                  b3,
                  myFaction,
                  opBelief,
                  state.draw[myFaction] || 0,
                  state.turn,
                  false,
                  false
                );
                recordCandidate(
                  idx,
                  `Convergent Pincer (${fx},${fy})+((${ax},${ay}))->(${tx},${ty})`,
                  [
                    { fromX: ax, fromY: ay, toX: mx, toY: my, rank: auxRank },
                    { fromX: mx, fromY: my, toX: tx, toY: ty, rank: auxRank }
                  ],
                  b3,
                  sc
                );
              }
              break;
            }
          }
        }
        if (myToCards.length <= 1) {
          const d1Sources = [];
          for (let dx = -1; dx <= 1; dx++) {
            const nx = tx + dx;
            if (nx < 0 || nx >= 7) continue;
            for (let dy = -1; dy <= 1; dy++) {
              if (dx === 0 && dy === 0) continue;
              const ny = ty + dy;
              if (ny < 0 || ny >= 7) continue;
              const nSq = nx * 7 + ny;
              if (b1[nSq].some((c) => c.owner === opFaction)) continue;
              if (b1[nSq].some((c) => c.owner === myFaction && !c.locked)) {
                d1Sources.push({ sq: nSq, x: nx, y: ny });
              }
            }
          }
          for (let sA = 0; sA < d1Sources.length; sA++) {
            const srcA = d1Sources[sA];
            const slotA = b1[srcA.sq].findIndex((c) => c.owner === myFaction && !c.locked);
            if (slotA < 0) continue;
            const rankA = b1[srcA.sq][slotA].rank;
            const b2 = applySimMicroMove(
              b1,
              { fromIdx: srcA.sq, toIdx, cardPosInTile: slotA, rank: rankA },
              myFaction
            );
            for (let sB = sA; sB < d1Sources.length; sB++) {
              const srcB = d1Sources[sB];
              const slotB = b2[srcB.sq].findIndex((c) => c.owner === myFaction && !c.locked);
              if (slotB < 0) continue;
              const rankB = b2[srcB.sq][slotB].rank;
              const b3 = applySimMicroMove(
                b2,
                { fromIdx: srcB.sq, toIdx, cardPosInTile: slotB, rank: rankB },
                myFaction
              );
              const sc = evaluateTurnEndState(
                b3,
                myFaction,
                opBelief,
                state.draw[myFaction] || 0,
                state.turn,
                false,
                false
              );
              recordCandidate(
                idx,
                `3-Card Siege Ram ->(${tx},${ty})`,
                [
                  { fromX: srcA.x, fromY: srcA.y, toX: tx, toY: ty, rank: rankA },
                  { fromX: srcB.x, fromY: srcB.y, toX: tx, toY: ty, rank: rankB }
                ],
                b3,
                sc
              );
            }
          }
        }
        for (let auxSq = 0; auxSq < 49; auxSq++) {
          if (auxSq === toIdx) continue;
          if (b1[auxSq].some((c) => c.owner === opFaction)) continue;
          const myAuxCards = b1[auxSq].filter((c) => c.owner === myFaction && !c.locked);
          if (myAuxCards.length === 0) continue;
          const ax = auxSq / 7 | 0;
          const ay = auxSq % 7;
          if (myAuxCards.length >= 2) {
            const slotA = b1[auxSq].findIndex((c) => c.owner === myFaction && !c.locked);
            const rankA = b1[auxSq][slotA].rank;
            for (let dx2 = -1; dx2 <= 1; dx2++) {
              const dxX = ax + dx2;
              if (dxX < 0 || dxX >= 7) continue;
              for (let dy2 = -1; dy2 <= 1; dy2++) {
                if (dx2 === 0 && dy2 === 0) continue;
                const dyY = ay + dy2;
                if (dyY < 0 || dyY >= 7) continue;
                const dstSq = dxX * 7 + dyY;
                if (dstSq === toIdx) continue;
                if (b1[dstSq].filter((c) => c.owner === myFaction).length >= 3) continue;
                const penA = computeUnnecessaryAceMovePenalty(b1, auxSq, dstSq, rankA);
                if (rankA === 1 && penA > 0) continue;
                const b2 = applySimMicroMove(
                  b1,
                  { fromIdx: auxSq, toIdx: dstSq, cardPosInTile: slotA, rank: rankA },
                  myFaction
                );
                const slotB = b2[auxSq].findIndex((c) => c.owner === myFaction && !c.locked);
                if (slotB >= 0) {
                  const rankB = b2[auxSq][slotB].rank;
                  const penB = computeUnnecessaryAceMovePenalty(b2, auxSq, dstSq, rankB);
                  if (rankB === 1 && penB > 0) continue;
                  const b3 = applySimMicroMove(
                    b2,
                    { fromIdx: auxSq, toIdx: dstSq, cardPosInTile: slotB, rank: rankB },
                    myFaction
                  );
                  const sc = evaluateTurnEndState(
                    b3,
                    myFaction,
                    opBelief,
                    state.draw[myFaction] || 0,
                    state.turn,
                    false,
                    false
                  ) - penA - penB;
                  const isDualAttack = b1[dstSq].some((c) => c.owner === opFaction);
                  recordCandidate(
                    idx,
                    isDualAttack ? `Dual-Square Strike (${tx},${ty})+(${dxX},${dyY})` : `1-Card Strike + 2-Card Shift (${tx},${ty})+(${dxX},${dyY})`,
                    [
                      { fromX: ax, fromY: ay, toX: dxX, toY: dyY, rank: rankA },
                      { fromX: ax, fromY: ay, toX: dxX, toY: dyY, rank: rankB }
                    ],
                    b3,
                    sc
                  );
                }
              }
            }
          }
          const slot1 = b1[auxSq].findIndex((c) => c.owner === myFaction && !c.locked);
          if (slot1 >= 0) {
            const rank1 = b1[auxSq][slot1].rank;
            for (let dxm = -1; dxm <= 1; dxm++) {
              const mx = ax + dxm;
              if (mx < 0 || mx >= 7) continue;
              for (let dym = -1; dym <= 1; dym++) {
                if (dxm === 0 && dym === 0) continue;
                const my = ay + dym;
                if (my < 0 || my >= 7) continue;
                const midSq = mx * 7 + my;
                if (midSq === toIdx || b1[midSq].some((c) => c.owner === opFaction)) continue;
                if (b1[midSq].filter((c) => c.owner === myFaction).length >= 4) continue;
                const b2 = applySimMicroMove(
                  b1,
                  { fromIdx: auxSq, toIdx: midSq, cardPosInTile: slot1, rank: rank1 },
                  myFaction
                );
                const slotMid = b2[midSq].findIndex(
                  (c) => c.owner === myFaction && !c.locked && c.rank === rank1
                );
                if (slotMid >= 0) {
                  for (let dxe = -1; dxe <= 1; dxe++) {
                    const ex2 = mx + dxe;
                    if (ex2 < 0 || ex2 >= 7) continue;
                    for (let dye = -1; dye <= 1; dye++) {
                      if (dxe === 0 && dye === 0) continue;
                      const ey2 = my + dye;
                      if (ey2 < 0 || ey2 >= 7) continue;
                      if (Math.max(Math.abs(ex2 - ax), Math.abs(ey2 - ay)) <= 1) continue;
                      const enemySq2 = ex2 * 7 + ey2;
                      if (enemySq2 === toIdx || !b2[enemySq2].some((c) => c.owner === opFaction)) continue;
                      const b3 = applySimMicroMove(
                        b2,
                        { fromIdx: midSq, toIdx: enemySq2, cardPosInTile: slotMid, rank: rank1 },
                        myFaction
                      );
                      const sc = evaluateTurnEndState(
                        b3,
                        myFaction,
                        opBelief,
                        state.draw[myFaction] || 0,
                        state.turn,
                        false,
                        false
                      );
                      recordCandidate(
                        idx,
                        `Dual-Square Assassin (${tx},${ty})+(${ex2},${ey2})`,
                        [
                          { fromX: ax, fromY: ay, toX: mx, toY: my, rank: rank1 },
                          { fromX: mx, fromY: my, toX: ex2, toY: ey2, rank: rank1 }
                        ],
                        b3,
                        sc
                      );
                    }
                  }
                }
              }
            }
          }
        }
      }
      if (!opOnTo) {
        const b1 = applyLegalActionToSim(initialBoard, act, myFaction);
        const pen1NonAttack = computeUnnecessaryAceMovePenalty(initialBoard, fromIdx, toIdx, movedRank1);
        if (!(movedRank1 === 1 && pen1NonAttack > 6e3)) {
          for (let auxSq = 0; auxSq < 49; auxSq++) {
            if (auxSq === toIdx || auxSq === fromIdx) continue;
            if (b1[auxSq].some((c) => c.owner === opFaction)) continue;
            const slotA = b1[auxSq].findIndex((c) => c.owner === myFaction && !c.locked);
            if (slotA < 0) continue;
            let unlockedCntOnAux = 0;
            for (let k = 0; k < b1[auxSq].length; k++) {
              if (b1[auxSq][k].owner === myFaction && !b1[auxSq][k].locked) unlockedCntOnAux++;
            }
            if (unlockedCntOnAux < 2) continue;
            const rankA = b1[auxSq][slotA].rank;
            const ax = auxSq / 7 | 0;
            const ay = auxSq % 7;
            for (let dx2 = -1; dx2 <= 1; dx2++) {
              const dxX = ax + dx2;
              if (dxX < 0 || dxX >= 7) continue;
              for (let dy2 = -1; dy2 <= 1; dy2++) {
                if (dx2 === 0 && dy2 === 0) continue;
                const dyY = ay + dy2;
                if (dyY < 0 || dyY >= 7) continue;
                const dstSq = dxX * 7 + dyY;
                if (dstSq === toIdx) continue;
                const isConveyorIntoVacated = dstSq === fromIdx && b1[fromIdx].length <= 1;
                const isEnemyTarget = b1[dstSq].some((c) => c.owner === opFaction);
                if (!isConveyorIntoVacated && !isEnemyTarget) continue;
                if (b1[dstSq].filter((c) => c.owner === myFaction).length >= 3) continue;
                const penA = computeUnnecessaryAceMovePenalty(b1, auxSq, dstSq, rankA);
                if (rankA === 1 && penA > 0) continue;
                const b2 = applySimMicroMove(
                  b1,
                  { fromIdx: auxSq, toIdx: dstSq, cardPosInTile: slotA, rank: rankA },
                  myFaction
                );
                const slotB = b2[auxSq].findIndex((c) => c.owner === myFaction && !c.locked);
                if (slotB >= 0) {
                  const rankB = b2[auxSq][slotB].rank;
                  const penB = computeUnnecessaryAceMovePenalty(b2, auxSq, dstSq, rankB);
                  if (rankB === 1 && penB > 0) continue;
                  const b3 = applySimMicroMove(
                    b2,
                    { fromIdx: auxSq, toIdx: dstSq, cardPosInTile: slotB, rank: rankB },
                    myFaction
                  );
                  const sc = evaluateTurnEndState(
                    b3,
                    myFaction,
                    opBelief,
                    state.draw[myFaction] || 0,
                    state.turn,
                    false,
                    false
                  ) - pen1NonAttack - penA - penB;
                  recordCandidate(
                    idx,
                    isEnemyTarget ? `Stage (${fx},${fy})->(${tx},${ty}) + 2-Card Strike (${dxX},${dyY})` : `Conveyor Phalanx (${ax},${ay})->(${dxX},${dyY})->(${tx},${ty})`,
                    [
                      { fromX: ax, fromY: ay, toX: dxX, toY: dyY, rank: rankA },
                      { fromX: ax, fromY: ay, toX: dxX, toY: dyY, rank: rankB }
                    ],
                    b3,
                    sc
                  );
                }
              }
            }
          }
        }
        if (movedRank1 !== 1 && interpositionBonusSq[toIdx] >= 7500 && rootMyAceSqs.length > 0) {
          for (let a = 0; a < rootMyAceSqs.length; a++) {
            const aSq = rootMyAceSqs[a];
            const ax = aSq / 7 | 0;
            const ay = aSq % 7;
            const aceSlot = b1[aSq].findIndex((c) => c.owner === myFaction && !c.locked && c.rank === 1);
            if (aceSlot >= 0) {
              for (let dx2 = -1; dx2 <= 1; dx2++) {
                const escX = ax + dx2;
                if (escX < 0 || escX >= 7) continue;
                for (let dy2 = -1; dy2 <= 1; dy2++) {
                  if (dx2 === 0 && dy2 === 0) continue;
                  const escY = ay + dy2;
                  if (escY < 0 || escY >= 7) continue;
                  const escSq = escX * 7 + escY;
                  if (b1[escSq].some((c) => c.owner === opFaction)) continue;
                  if (b1[escSq].filter((c) => c.owner === myFaction).length >= 3) continue;
                  const b2 = applySimMicroMove(
                    b1,
                    { fromIdx: aSq, toIdx: escSq, cardPosInTile: aceSlot, rank: 1 },
                    myFaction
                  );
                  for (let dx3 = -1; dx3 <= 1; dx3++) {
                    const gx = escX + dx3;
                    if (gx < 0 || gx >= 7) continue;
                    for (let dy3 = -1; dy3 <= 1; dy3++) {
                      if (dx3 === 0 && dy3 === 0) continue;
                      const gy = escY + dy3;
                      if (gy < 0 || gy >= 7) continue;
                      const gSq = gx * 7 + gy;
                      if (gSq === toIdx || b2[gSq].some((c) => c.owner === opFaction)) continue;
                      const gSlot = b2[gSq].findIndex(
                        (c) => c.owner === myFaction && !c.locked && c.rank >= 9
                      );
                      if (gSlot >= 0) {
                        const gRank = b2[gSq][gSlot].rank;
                        const b3 = applySimMicroMove(
                          b2,
                          { fromIdx: gSq, toIdx: escSq, cardPosInTile: gSlot, rank: gRank },
                          myFaction
                        );
                        const sc = evaluateTurnEndState(
                          b3,
                          myFaction,
                          opBelief,
                          state.draw[myFaction] || 0,
                          state.turn,
                          false,
                          false
                        );
                        recordCandidate(
                          idx,
                          `Shadow Screen (${tx},${ty}) + Ace Citadel (${escX},${escY})`,
                          [
                            { fromX: ax, fromY: ay, toX: escX, toY: escY, rank: 1 },
                            { fromX: gx, fromY: gy, toX: escX, toY: escY, rank: gRank }
                          ],
                          b3,
                          sc
                        );
                      }
                    }
                  }
                }
              }
            }
          }
        }
        if (movedRank1 === 1 && myToCards.length === 0) {
          for (let auxSq = 0; auxSq < 49; auxSq++) {
            if (auxSq === toIdx || auxSq === fromIdx) continue;
            const ax = auxSq / 7 | 0;
            const ay = auxSq % 7;
            if (Math.max(Math.abs(ax - tx), Math.abs(ay - ty)) !== 2) continue;
            if (b1[auxSq].some((c) => c.owner === opFaction)) continue;
            const auxSlot = b1[auxSq].findIndex(
              (c) => c.owner === myFaction && !c.locked && c.rank >= 9
            );
            if (auxSlot < 0) continue;
            const auxRank = b1[auxSq][auxSlot].rank;
            for (let dxm = -1; dxm <= 1; dxm++) {
              const mx = ax + dxm;
              if (mx < 0 || mx >= 7) continue;
              for (let dym = -1; dym <= 1; dym++) {
                if (dxm === 0 && dym === 0) continue;
                const my = ay + dym;
                if (my < 0 || my >= 7) continue;
                if (Math.max(Math.abs(mx - tx), Math.abs(my - ty)) !== 1) continue;
                const midIdx = mx * 7 + my;
                if (b1[midIdx].some((c) => c.owner === opFaction)) continue;
                if (b1[midIdx].filter((c) => c.owner === myFaction).length >= 4) continue;
                const b2 = applySimMicroMove(
                  b1,
                  { fromIdx: auxSq, toIdx: midIdx, cardPosInTile: auxSlot, rank: auxRank },
                  myFaction
                );
                const midSlot = b2[midIdx].findIndex(
                  (c) => c.owner === myFaction && !c.locked && c.rank === auxRank
                );
                if (midSlot >= 0) {
                  const b3 = applySimMicroMove(
                    b2,
                    { fromIdx: midIdx, toIdx, cardPosInTile: midSlot, rank: auxRank },
                    myFaction
                  );
                  const sc = evaluateTurnEndState(
                    b3,
                    myFaction,
                    opBelief,
                    state.draw[myFaction] || 0,
                    state.turn,
                    false,
                    false
                  );
                  recordCandidate(
                    idx,
                    `Ace Evasion (${fx},${fy})->(${tx},${ty}) + 2-Step Guard (${ax},${ay})`,
                    [
                      { fromX: ax, fromY: ay, toX: mx, toY: my, rank: auxRank },
                      { fromX: mx, fromY: my, toX: tx, toY: ty, rank: auxRank }
                    ],
                    b3,
                    sc
                  );
                }
                break;
              }
            }
          }
        }
        const slotOnTo1 = b1[toIdx].findIndex(
          (c) => c.owner === myFaction && !c.locked && c.rank === movedRank1
        );
        if (slotOnTo1 >= 0) {
          for (let dx2 = -1; dx2 <= 1; dx2++) {
            const m2x = tx + dx2;
            if (m2x < 0 || m2x >= 7) continue;
            for (let dy2 = -1; dy2 <= 1; dy2++) {
              if (dx2 === 0 && dy2 === 0) continue;
              const m2y = ty + dy2;
              if (m2y < 0 || m2y >= 7) continue;
              if (Math.max(Math.abs(m2x - fx), Math.abs(m2y - fy)) <= 1) continue;
              const mid2Idx = m2x * 7 + m2y;
              const mid2Tile = b1[mid2Idx];
              const opOnMid2 = mid2Tile.some((c) => c.owner === opFaction);
              const myCntMid2 = mid2Tile.filter((c) => c.owner === myFaction).length;
              if (myCntMid2 >= 4) continue;
              const b2 = applySimMicroMove(
                b1,
                { fromIdx: toIdx, toIdx: mid2Idx, cardPosInTile: slotOnTo1, rank: movedRank1 },
                myFaction
              );
              const step2Plan = {
                fromX: tx,
                fromY: ty,
                toX: m2x,
                toY: m2y,
                rank: movedRank1
              };
              if (opOnMid2) {
                for (let dx3 = -1; dx3 <= 1; dx3++) {
                  const s3x = m2x + dx3;
                  if (s3x < 0 || s3x >= 7) continue;
                  for (let dy3 = -1; dy3 <= 1; dy3++) {
                    if (dx3 === 0 && dy3 === 0) continue;
                    const s3y = m2y + dy3;
                    if (s3y < 0 || s3y >= 7) continue;
                    const auxIdx = s3x * 7 + s3y;
                    if (b2[auxIdx].some((c) => c.owner === opFaction)) continue;
                    const auxSlot = b2[auxIdx].findIndex((c) => c.owner === myFaction && !c.locked);
                    if (auxSlot >= 0) {
                      const auxRank = b2[auxIdx][auxSlot].rank;
                      const b3 = applySimMicroMove(
                        b2,
                        { fromIdx: auxIdx, toIdx: mid2Idx, cardPosInTile: auxSlot, rank: auxRank },
                        myFaction
                      );
                      const sc = evaluateTurnEndState(
                        b3,
                        myFaction,
                        opBelief,
                        state.draw[myFaction] || 0,
                        state.turn,
                        false,
                        false
                      );
                      recordCandidate(
                        idx,
                        `Convergent Pincer (${fx},${fy})+((${s3x},${s3y}))->(${m2x},${m2y})`,
                        [
                          step2Plan,
                          { fromX: s3x, fromY: s3y, toX: m2x, toY: m2y, rank: auxRank }
                        ],
                        b3,
                        sc
                      );
                    }
                  }
                }
                const m3After2StepStrike = generateSimMicroMoves(b2, myFaction);
                for (let m3i = 0; m3i < m3After2StepStrike.length; m3i++) {
                  const m3 = m3After2StepStrike[m3i];
                  if (m3.fromIdx === mid2Idx) continue;
                  const pen3 = computeUnnecessaryAceMovePenalty(b2, m3.fromIdx, m3.toIdx, m3.rank);
                  if (m3.rank === 1 && pen3 > 6e3) continue;
                  const b3 = applySimMicroMove(b2, m3, myFaction);
                  const sc = evaluateTurnEndState(
                    b3,
                    myFaction,
                    opBelief,
                    state.draw[myFaction] || 0,
                    state.turn,
                    false,
                    false
                  ) - pen3;
                  recordCandidate(
                    idx,
                    `2-Step Strike (${fx},${fy})->(${m2x},${m2y}) + Support`,
                    [
                      step2Plan,
                      {
                        fromX: m3.fromIdx / 7 | 0,
                        fromY: m3.fromIdx % 7,
                        toX: m3.toIdx / 7 | 0,
                        toY: m3.toIdx % 7,
                        rank: m3.rank
                      }
                    ],
                    b3,
                    sc
                  );
                }
              } else {
                if (myCntMid2 === 0) {
                  for (let dx3 = -1; dx3 <= 1; dx3++) {
                    const g3x = m2x + dx3;
                    if (g3x < 0 || g3x >= 7) continue;
                    for (let dy3 = -1; dy3 <= 1; dy3++) {
                      if (dx3 === 0 && dy3 === 0) continue;
                      const g3y = m2y + dy3;
                      if (g3y < 0 || g3y >= 7) continue;
                      const guardIdx = g3x * 7 + g3y;
                      if (guardIdx === mid2Idx || b2[guardIdx].some((c) => c.owner === opFaction)) continue;
                      const guardSlot = b2[guardIdx].findIndex(
                        (c) => c.owner === myFaction && !c.locked && (movedRank1 === 1 ? c.rank >= 9 : c.rank !== 1)
                      );
                      if (guardSlot >= 0) {
                        const guardRank = b2[guardIdx][guardSlot].rank;
                        const b3 = applySimMicroMove(
                          b2,
                          {
                            fromIdx: guardIdx,
                            toIdx: mid2Idx,
                            cardPosInTile: guardSlot,
                            rank: guardRank
                          },
                          myFaction
                        );
                        const sc = evaluateTurnEndState(
                          b3,
                          myFaction,
                          opBelief,
                          state.draw[myFaction] || 0,
                          state.turn,
                          false,
                          false
                        );
                        recordCandidate(
                          idx,
                          movedRank1 === 1 ? `Ace+Guard Rendezvous (${fx},${fy})+((${g3x},${g3y}))->(${m2x},${m2y})` : `Stack Rendezvous (${fx},${fy})+((${g3x},${g3y}))->(${m2x},${m2y})`,
                          [
                            step2Plan,
                            { fromX: g3x, fromY: g3y, toX: m2x, toY: m2y, rank: guardRank }
                          ],
                          b3,
                          sc
                        );
                      }
                    }
                  }
                }
                const slotOnMid2 = b2[mid2Idx].findIndex(
                  (c) => c.owner === myFaction && !c.locked && c.rank === movedRank1
                );
                if (slotOnMid2 >= 0) {
                  for (let dx3 = -1; dx3 <= 1; dx3++) {
                    const t3x = m2x + dx3;
                    if (t3x < 0 || t3x >= 7) continue;
                    for (let dy3 = -1; dy3 <= 1; dy3++) {
                      if (dx3 === 0 && dy3 === 0) continue;
                      const t3y = m2y + dy3;
                      if (t3y < 0 || t3y >= 7) continue;
                      if (Math.max(Math.abs(t3x - tx), Math.abs(t3y - ty)) <= 1) continue;
                      const target3Idx = t3x * 7 + t3y;
                      if (!b2[target3Idx].some((c) => c.owner === opFaction)) continue;
                      const b3 = applySimMicroMove(
                        b2,
                        {
                          fromIdx: mid2Idx,
                          toIdx: target3Idx,
                          cardPosInTile: slotOnMid2,
                          rank: movedRank1
                        },
                        myFaction
                      );
                      const sc = evaluateTurnEndState(
                        b3,
                        myFaction,
                        opBelief,
                        state.draw[myFaction] || 0,
                        state.turn,
                        false,
                        false
                      );
                      recordCandidate(
                        idx,
                        `3-Step Assassin (${fx},${fy})->(${t3x},${t3y})`,
                        [
                          step2Plan,
                          { fromX: m2x, fromY: m2y, toX: t3x, toY: t3y, rank: movedRank1 }
                        ],
                        b3,
                        sc
                      );
                    }
                  }
                }
              }
            }
          }
        }
      }
    });
  }
  if (movesRem >= 2 && level1Nodes.length > 0) {
    level1Nodes.sort((a, b) => b.heuristic - a.heuristic);
    const beam1 = level1Nodes.slice(0, 64);
    const level2Map = /* @__PURE__ */ new Map();
    const level2BaseEval = /* @__PURE__ */ new Map();
    for (const n1 of beam1) {
      const m2List = generateSimMicroMoves(n1.board, myFaction);
      if (m2List.length === 0) {
        const sc = evaluateTurnEndState(
          n1.board,
          myFaction,
          opBelief,
          state.draw[myFaction] || 0,
          state.turn,
          false,
          false
        );
        recordCandidate(n1.firstIdx, n1.firstDesc, [], n1.board, sc);
        continue;
      }
      for (let i = 0; i < m2List.length; i++) {
        const m2 = m2List[i];
        if (m2.fromIdx === n1.lastToIdx && m2.toIdx === n1.lastFromIdx) continue;
        const b2 = applySimMicroMove(n1.board, m2, myFaction);
        const toX = m2.toIdx / 7 | 0;
        const toY = m2.toIdx % 7;
        const step2Plan = {
          fromX: m2.fromIdx / 7 | 0,
          fromY: m2.fromIdx % 7,
          toX,
          toY,
          rank: m2.rank
        };
        if (m2.fromIdx === n1.lastToIdx && !n1.board[n1.lastToIdx].some((c) => c.owner === opFaction)) {
          const origX = n1.lastFromIdx / 7 | 0;
          const origY = n1.lastFromIdx % 7;
          const hasFriendlyOnTo2 = n1.board[m2.toIdx].some((c) => c.owner === myFaction);
          if (!hasFriendlyOnTo2 && Math.max(Math.abs(toX - origX), Math.abs(toY - origY)) <= 1) {
            continue;
          }
          if (movesRem === 2 && banReverseFromIdx >= 0 && banReverseToIdx >= 0 && n1.lastFromIdx === banReverseFromIdx && !initialBoard[banReverseFromIdx].some((c) => c.owner === opFaction)) {
            if (m2.toIdx === banReverseToIdx) continue;
            const pfx = banReverseToIdx / 7 | 0;
            const pfy = banReverseToIdx % 7;
            if (!hasFriendlyOnTo2 && Math.max(Math.abs(toX - pfx), Math.abs(toY - pfy)) <= 1) {
              continue;
            }
          }
        }
        const detourPen = computeUnnecessaryAceMovePenalty(n1.board, m2.fromIdx, m2.toIdx, m2.rank);
        const cumulPen2 = n1.cumulPen + detourPen;
        if (movesRem === 2) {
          const sc = evaluateTurnEndState(
            b2,
            myFaction,
            opBelief,
            state.draw[myFaction] || 0,
            state.turn,
            false,
            false
          ) - cumulPen2;
          recordCandidate(n1.firstIdx, n1.firstDesc, [step2Plan], b2, sc);
        } else {
          const h = hashSimBoard(b2);
          const dstTile = b2[m2.toIdx];
          let baseL2 = level2BaseEval.get(h);
          if (baseL2 === void 0) {
            baseL2 = evaluateTurnEndState(
              b2,
              myFaction,
              opBelief,
              state.draw[myFaction] || 0,
              state.turn,
              false,
              true
            );
            level2BaseEval.set(h, baseL2);
          }
          let prio = baseL2 - cumulPen2;
          let hasOp = false;
          let myCnt = 0;
          for (let k = 0; k < dstTile.length; k++) {
            if (dstTile[k].owner === opFaction) hasOp = true;
            else myCnt++;
          }
          if (hasOp) prio += 12e3;
          if (myCnt >= 2) prio += 5500 * myCnt;
          if (b2[m2.fromIdx].some((c) => c.owner === myFaction && !c.locked)) {
            prio += hasOp ? 16e3 : 4500;
          }
          if (m2.fromIdx === n1.lastFromIdx && m2.toIdx === n1.lastToIdx) {
            prio += 9500;
          }
          if (interpositionBonusSq[m2.toIdx] > 0) {
            prio += interpositionBonusSq[m2.toIdx];
          }
          for (let dx = -1; dx <= 1; dx++) {
            const nx = toX + dx;
            if (nx < 0 || nx >= 7) continue;
            for (let dy = -1; dy <= 1; dy++) {
              if (dx === 0 && dy === 0) continue;
              const ny = toY + dy;
              if (ny < 0 || ny >= 7) continue;
              const adjTile = b2[nx * 7 + ny];
              for (let k = 0; k < adjTile.length; k++) {
                if (adjTile[k].owner === opFaction) {
                  prio += 18e3;
                  break;
                }
              }
            }
          }
          const prev = level2Map.get(h);
          if (!prev || prio > prev.heuristic) {
            level2Map.set(h, {
              board: b2,
              firstIdx: n1.firstIdx,
              firstDesc: n1.firstDesc,
              lastFromIdx: m2.fromIdx,
              lastToIdx: m2.toIdx,
              heuristic: prio,
              cumulPen: cumulPen2,
              followUps: [step2Plan]
            });
          }
        }
      }
    }
    if (movesRem === 3) {
      const level2Nodes = Array.from(level2Map.values()).sort((a, b) => b.heuristic - a.heuristic);
      const beam2 = level2Nodes.slice(0, 56);
      const evaluatedHashes = /* @__PURE__ */ new Set();
      for (let bIdx = 0; bIdx < beam2.length; bIdx++) {
        const n2 = beam2[bIdx];
        const m3List = generateSimMicroMoves(n2.board, myFaction);
        if (m3List.length === 0) {
          const sc = evaluateTurnEndState(
            n2.board,
            myFaction,
            opBelief,
            state.draw[myFaction] || 0,
            state.turn,
            false,
            false
          );
          recordCandidate(n2.firstIdx, n2.firstDesc, n2.followUps, n2.board, sc);
          continue;
        }
        for (let i = 0; i < m3List.length; i++) {
          const m3 = m3List[i];
          if (m3.fromIdx === n2.lastToIdx && m3.toIdx === n2.lastFromIdx) continue;
          const m3tx = m3.toIdx / 7 | 0;
          const m3ty = m3.toIdx % 7;
          const step1Act = state.legal[n2.firstIdx];
          if (step1Act && !step1Act.spawn && step1Act.from && step1Act.to) {
            const s1fx = Array.isArray(step1Act.from) ? step1Act.from[0] : step1Act.from.x;
            const s1fy = Array.isArray(step1Act.from) ? step1Act.from[1] : step1Act.from.y;
            const s1tx = Array.isArray(step1Act.to) ? step1Act.to[0] : step1Act.to.x;
            const s1ty = Array.isArray(step1Act.to) ? step1Act.to[1] : step1Act.to.y;
            const s1ToIdx = s1tx * 7 + s1ty;
            if (m3.fromIdx === s1ToIdx && m3.toIdx === s1fx * 7 + s1fy) continue;
            if (m3.fromIdx === s1ToIdx && !initialBoard[s1ToIdx].some((c) => c.owner === opFaction) && Math.max(Math.abs(m3tx - s1fx), Math.abs(m3ty - s1fy)) <= 1) {
              continue;
            }
          }
          if (m3.fromIdx === n2.lastToIdx && !n2.board[n2.lastToIdx].some((c) => c.owner === opFaction)) {
            const origX = n2.lastFromIdx / 7 | 0;
            const origY = n2.lastFromIdx % 7;
            const hasFriendlyOnTo3 = n2.board[m3.toIdx].some((c) => c.owner === myFaction);
            if (!hasFriendlyOnTo3 && Math.max(Math.abs(m3tx - origX), Math.abs(m3ty - origY)) <= 1) {
              continue;
            }
          }
          const detourPen3 = computeUnnecessaryAceMovePenalty(n2.board, m3.fromIdx, m3.toIdx, m3.rank);
          const cumulPen3 = n2.cumulPen + detourPen3;
          const b3 = applySimMicroMove(n2.board, m3, myFaction);
          const h3 = hashSimBoard(b3);
          if (evaluatedHashes.has(h3)) continue;
          evaluatedHashes.add(h3);
          const sc = evaluateTurnEndState(
            b3,
            myFaction,
            opBelief,
            state.draw[myFaction] || 0,
            state.turn,
            false,
            false
          ) - cumulPen3;
          const step3Plan = {
            fromX: m3.fromIdx / 7 | 0,
            fromY: m3.fromIdx % 7,
            toX: m3.toIdx / 7 | 0,
            toY: m3.toIdx % 7,
            rank: m3.rank
          };
          recordCandidate(n2.firstIdx, n2.firstDesc, [...n2.followUps, step3Plan], b3, sc);
        }
      }
    }
  }
  const allCandidates = [];
  const overflowCandidates = [];
  const seenEndHashes = /* @__PURE__ */ new Set();
  const countPerFirstIdx = /* @__PURE__ */ new Map();
  const flatLists = Array.from(candidatesByFirstIdx.values()).flat();
  flatLists.sort((a, b) => b.turn1Score - a.turn1Score);
  for (let i = 0; i < flatLists.length; i++) {
    const c = flatLists[i];
    if (seenEndHashes.has(c.endHash)) continue;
    seenEndHashes.add(c.endHash);
    if (movesRem === 2 && warmPlannedStep !== null && warmPlannedSecondStep !== null && c.followUps.length === 1) {
      const f2 = c.followUps[0];
      const act1 = state.legal[c.firstIdx];
      if (act1 && !act1.spawn && act1.from && act1.to) {
        const fx1 = Array.isArray(act1.from) ? act1.from[0] : act1.from.x;
        const fy1 = Array.isArray(act1.from) ? act1.from[1] : act1.from.y;
        const tx1 = Array.isArray(act1.to) ? act1.to[0] : act1.to.x;
        const ty1 = Array.isArray(act1.to) ? act1.to[1] : act1.to.y;
        if (fx1 === warmPlannedStep.fromX && fy1 === warmPlannedStep.fromY && tx1 === warmPlannedStep.toX && ty1 === warmPlannedStep.toY && f2.fromX === warmPlannedSecondStep.fromX && f2.fromY === warmPlannedSecondStep.fromY && f2.toX === warmPlannedSecondStep.toX && f2.toY === warmPlannedSecondStep.toY) {
          c.turn1Score += 10500;
        }
      }
    }
    const usedForFirst = countPerFirstIdx.get(c.firstIdx) || 0;
    if (usedForFirst < 2) {
      countPerFirstIdx.set(c.firstIdx, usedForFirst + 1);
      allCandidates.push(c);
    } else {
      overflowCandidates.push(c);
    }
  }
  allCandidates.sort((a, b) => b.turn1Score - a.turn1Score);
  const bestSpawnPos = allCandidates.findIndex((c) => Boolean(state.legal[c.firstIdx]?.spawn));
  if (bestSpawnPos > 8 && allCandidates[0] && allCandidates[bestSpawnPos].turn1Score >= allCandidates[0].turn1Score - 38e3) {
    const [spCand] = allCandidates.splice(bestSpawnPos, 1);
    allCandidates.splice(7, 0, spCand);
  }
  const candidates = [...allCandidates, ...overflowCandidates];
  if (candidates.length === 0) {
    return { actionIndex: 0, score: 0, reason: "Fallback legal move" };
  }
  let bestCand = candidates[0];
  let bestFinalScore = bestCand.turn1Score;
  if (bestCand.turn1Score >= 85e4) {
    lastStockfishTelemetry.mateDetected = "MATE_IN_1";
  }
  if (!skipMinimax && candidates.length > 1 && bestCand.turn1Score < 85e4) {
    advanceStockfishSearchGeneration();
    const dangerLines = candidates.slice(0, 10).filter((c) => c.turn1Score < -8e4).length;
    const isEmergencyEvasion = dangerLines >= 2 || bestCand.turn1Score < 0;
    let maxK = Math.min(
      candidates.length,
      movesRem === 2 ? isEmergencyEvasion ? 11 : 7 : isEmergencyEvasion ? 14 : 10
    );
    const hardCapK = Math.min(candidates.length, 12);
    const perCandBudgetMs = isEmergencyEvasion ? 22 : 18;
    let bestMinimaxScore = -Infinity;
    for (let k = 0; k < maxK; k++) {
      const cand = candidates[k];
      if (cand.turn1Score <= -5e5 && k > 0) continue;
      const opReplyScore = findBestOpponentReplyScore(
        cand.endBoard,
        myFaction,
        opBelief,
        state.draw[myFaction] || 0,
        state.draw[opFaction] || 0,
        state.turn + 1,
        perCandBudgetMs,
        myDrawRanks,
        opDrawRanks
      );
      let combinedScore;
      if (opReplyScore >= 4e5) {
        combinedScore = cand.turn1Score - opReplyScore * 1.25;
      } else if (opReplyScore >= 11e4) {
        combinedScore = cand.turn1Score - opReplyScore * 0.92;
      } else if (opReplyScore <= -4e5) {
        combinedScore = cand.turn1Score - opReplyScore * 0.85;
      } else {
        combinedScore = cand.turn1Score - 0.65 * opReplyScore;
      }
      if (combinedScore > bestMinimaxScore) {
        bestMinimaxScore = combinedScore;
        bestCand = cand;
        bestFinalScore = combinedScore;
      }
      if (k === maxK - 1 && bestMinimaxScore < -6e4 && maxK < hardCapK) {
        maxK = hardCapK;
      }
    }
    if (isEmergencyEvasion && bestFinalScore > -5e4 && lastStockfishTelemetry.mateDetected === "NONE") {
      lastStockfishTelemetry.mateDetected = "EVASION_SAVED";
    }
  }
  globalBeliefTracker.plannedTurnNumber = state.turn;
  globalBeliefTracker.plannedTurnFaction = myFaction;
  globalBeliefTracker.plannedTurnQueue = bestCand.followUps;
  const chosenAct = state.legal[bestCand.firstIdx];
  if (chosenAct && !chosenAct.spawn && chosenAct.from && chosenAct.to) {
    const cfx = Array.isArray(chosenAct.from) ? chosenAct.from[0] : chosenAct.from.x;
    const cfy = Array.isArray(chosenAct.from) ? chosenAct.from[1] : chosenAct.from.y;
    const ctx = Array.isArray(chosenAct.to) ? chosenAct.to[0] : chosenAct.to.x;
    const cty = Array.isArray(chosenAct.to) ? chosenAct.to[1] : chosenAct.to.y;
    globalBeliefTracker.prevStepTurn = state.turn;
    globalBeliefTracker.prevStepFaction = myFaction;
    globalBeliefTracker.prevStepFromIdx = cfx * 7 + cfy;
    globalBeliefTracker.prevStepToIdx = ctx * 7 + cty;
  } else {
    globalBeliefTracker.prevStepTurn = -1;
  }
  return {
    actionIndex: bestCand.firstIdx,
    score: bestFinalScore,
    reason: bestCand.firstDesc
  };
}

// ts_bridge/src/formations.ts
function buildFormation(aiFaction, randBitsIn) {
  const randBits = randBitsIn >>> 0;
  const movedFlag = 0;
  const backRow = aiFaction === 0 ? 0 : 6;
  const secondRow = aiFaction === 0 ? 1 : 5;
  const frontRow = aiFaction === 0 ? 2 : 4;
  const formationVariant = randBits % 12;
  const mirrorX = (randBits >> 4 & 1) === 1;
  const mx = (x) => mirrorX ? 6 - x : x;
  const suitA = aiFaction === 0 ? 1 : 0;
  const suitB = aiFaction === 0 ? 2 : 3;
  const swapSuits = (randBits >> 5 & 1) === 1;
  const s1 = swapSuits ? suitB : suitA;
  const s2 = swapSuits ? suitA : suitB;
  const useJackDecoyDraft = formationVariant === 2 || formationVariant === 4 || formationVariant === 7 || formationVariant === 9 || formationVariant === 11;
  const ace1 = new Uint8Array([1, s1, aiFaction, 0, movedFlag]);
  const ace2 = new Uint8Array([1, s2, aiFaction, 0, movedFlag]);
  const joker = new Uint8Array([0, 4, aiFaction, 0, movedFlag]);
  const king1 = new Uint8Array([13, s1, aiFaction, 0, movedFlag]);
  const king2 = new Uint8Array([13, s2, aiFaction, 0, movedFlag]);
  const queen1 = new Uint8Array([12, s1, aiFaction, 0, movedFlag]);
  const seventhStarter = useJackDecoyDraft ? new Uint8Array([11, s2, aiFaction, 0, movedFlag]) : new Uint8Array([12, s2, aiFaction, 0, movedFlag]);
  let placements;
  switch (formationVariant) {
    case 0:
      placements = [
        { x: mx(1), y: backRow, card: ace1 },
        { x: mx(4), y: backRow, card: ace2 },
        { x: mx(5), y: backRow, card: seventhStarter },
        { x: mx(2), y: secondRow, card: king1 },
        { x: mx(2), y: frontRow, card: queen1 },
        { x: mx(4), y: secondRow, card: king2 },
        { x: mx(3), y: secondRow, card: joker }
      ];
      break;
    case 1:
      placements = [
        { x: mx(1), y: backRow, card: seventhStarter },
        { x: mx(5), y: backRow, card: ace2 },
        { x: mx(2), y: secondRow, card: ace1 },
        { x: mx(1), y: secondRow, card: king1 },
        { x: mx(4), y: secondRow, card: king2 },
        { x: mx(3), y: secondRow, card: queen1 },
        { x: mx(4), y: frontRow, card: joker }
      ];
      break;
    case 2:
      placements = [
        { x: mx(1), y: backRow, card: seventhStarter },
        { x: mx(2), y: backRow, card: ace1 },
        { x: mx(5), y: backRow, card: ace2 },
        { x: mx(2), y: secondRow, card: king1 },
        { x: mx(4), y: secondRow, card: king2 },
        { x: mx(5), y: secondRow, card: queen1 },
        { x: mx(3), y: secondRow, card: joker }
      ];
      break;
    case 3:
      placements = [
        { x: mx(1), y: backRow, card: ace1 },
        { x: mx(5), y: backRow, card: ace2 },
        { x: mx(0), y: backRow, card: seventhStarter },
        { x: mx(2), y: secondRow, card: king1 },
        { x: mx(3), y: secondRow, card: queen1 },
        { x: mx(5), y: secondRow, card: king2 },
        { x: mx(4), y: secondRow, card: joker }
      ];
      break;
    case 4:
      placements = [
        { x: mx(1), y: backRow, card: ace1 },
        { x: mx(4), y: backRow, card: seventhStarter },
        { x: mx(5), y: secondRow, card: ace2 },
        { x: mx(1), y: secondRow, card: king1 },
        { x: mx(2), y: secondRow, card: joker },
        { x: mx(4), y: secondRow, card: king2 },
        { x: mx(3), y: frontRow, card: queen1 }
      ];
      break;
    case 5:
      placements = [
        { x: mx(1), y: backRow, card: ace1 },
        { x: mx(4), y: backRow, card: ace2 },
        { x: mx(6), y: backRow, card: seventhStarter },
        { x: mx(1), y: secondRow, card: king1 },
        { x: mx(2), y: secondRow, card: joker },
        { x: mx(4), y: secondRow, card: king2 },
        { x: mx(3), y: secondRow, card: queen1 }
      ];
      break;
    case 6:
      placements = [
        { x: mx(1), y: backRow, card: ace1 },
        { x: mx(5), y: backRow, card: ace2 },
        { x: mx(6), y: backRow, card: seventhStarter },
        { x: mx(1), y: secondRow, card: joker },
        { x: mx(2), y: secondRow, card: king1 },
        { x: mx(4), y: secondRow, card: king2 },
        { x: mx(4), y: frontRow, card: queen1 }
      ];
      break;
    case 7:
      placements = [
        { x: mx(1), y: backRow, card: seventhStarter },
        { x: mx(2), y: backRow, card: ace1 },
        { x: mx(5), y: backRow, card: ace2 },
        { x: mx(2), y: secondRow, card: king1 },
        { x: mx(3), y: secondRow, card: queen1 },
        { x: mx(4), y: secondRow, card: king2 },
        { x: mx(4), y: frontRow, card: joker }
      ];
      break;
    case 8:
      placements = [
        { x: mx(1), y: backRow, card: seventhStarter },
        { x: mx(3), y: backRow, card: ace1 },
        { x: mx(5), y: backRow, card: ace2 },
        { x: mx(2), y: secondRow, card: king1 },
        { x: mx(2), y: frontRow, card: queen1 },
        { x: mx(4), y: secondRow, card: king2 },
        { x: mx(4), y: frontRow, card: joker }
      ];
      break;
    case 9:
      placements = [
        { x: mx(3), y: backRow, card: ace1 },
        { x: mx(5), y: backRow, card: ace2 },
        { x: mx(0), y: backRow, card: seventhStarter },
        { x: mx(1), y: secondRow, card: king1 },
        { x: mx(2), y: secondRow, card: joker },
        { x: mx(4), y: secondRow, card: king2 },
        { x: mx(5), y: secondRow, card: queen1 }
      ];
      break;
    case 10:
      placements = [
        { x: mx(1), y: backRow, card: seventhStarter },
        { x: mx(2), y: secondRow, card: ace1 },
        { x: mx(5), y: backRow, card: ace2 },
        { x: mx(2), y: frontRow, card: king1 },
        { x: mx(3), y: secondRow, card: queen1 },
        { x: mx(4), y: secondRow, card: joker },
        { x: mx(5), y: secondRow, card: king2 }
      ];
      break;
    default:
      placements = [
        { x: mx(1), y: backRow, card: ace1 },
        { x: mx(4), y: backRow, card: ace2 },
        { x: mx(5), y: backRow, card: seventhStarter },
        { x: mx(1), y: secondRow, card: joker },
        { x: mx(2), y: secondRow, card: king1 },
        { x: mx(3), y: secondRow, card: queen1 },
        { x: mx(4), y: secondRow, card: king2 }
      ];
      break;
  }
  return {
    formationVariant,
    mirrorX,
    swapSuits,
    useJackDecoyDraft,
    placements: placements.map((p) => ({ x: p.x, y: p.y, rank: p.card[0], suit: p.card[1] }))
  };
}

// ts_bridge/src/bridge.ts
var PROTOCOL_VERSION = 1;
var gameLog = [];
var dead = [[], []];
var fast = false;
var gamesStarted = 0;
function resetGame(opts) {
  gameLog = [];
  dead = [[], []];
  fast = Boolean(opts.fast);
  globalBeliefTracker.reset();
  gamesStarted++;
}
function ingestLog(delta) {
  for (const ev of delta) {
    gameLog.push(ev);
    if (ev && ev.ev === "act" && Array.isArray(ev.combat)) {
      for (const c of ev.combat) {
        const att = c.attacker & 1;
        const def = 1 - att;
        if (c.attackerDied && Array.isArray(c.att)) dead[att].push(...c.att);
        if (c.defenderDied && Array.isArray(c.def)) dead[def].push(...c.def);
      }
    }
  }
}
function handleAct(req) {
  const st = req.state;
  if (!st || !Array.isArray(st.legal) || !Array.isArray(st.board) || st.board.length < 49) {
    return { ok: false, error: "act: malformed state (need board[49] and legal[])" };
  }
  ingestLog(Array.isArray(req.log) ? req.log : []);
  let events = [];
  const last = gameLog.length > 0 ? gameLog[gameLog.length - 1] : null;
  if (last && last.ev === "act" && Array.isArray(last.combat) && last.combat.length > 0) {
    events = last.combat;
  }
  const state = {
    phase: "play",
    human: st.human,
    mover: st.mover,
    movesRemaining: st.movesRemaining,
    turn: st.turn,
    draw: st.draw,
    board: st.board,
    legal: st.legal,
    result: 0,
    inactivity: st.inactivity,
    events,
    publicLog: gameLog
  };
  if (dead[0].length > 0 || dead[1].length > 0) state.dead = dead;
  const t0 = Date.now();
  const decision = chooseGrandmasterAction(state, fast);
  const ms = Date.now() - t0;
  if (!decision) return { ok: false, error: "engine returned null (no legal actions or phase != play)", ms };
  if (!Number.isInteger(decision.actionIndex) || decision.actionIndex < 0 || decision.actionIndex >= st.legal.length) {
    return { ok: false, error: `engine returned out-of-range action index ${decision.actionIndex}`, ms };
  }
  return {
    ok: true,
    actionIndex: decision.actionIndex,
    score: decision.score,
    reason: String(decision.reason ?? ""),
    ms,
    depth: lastStockfishTelemetry.depthReached,
    mate: lastStockfishTelemetry.mateDetected
  };
}
function handleSetup(req) {
  const faction = req.faction === 1 ? 1 : 0;
  const seed = Number.isFinite(req.seed) ? Number(req.seed) >>> 0 : Math.random() * 4294967295 >>> 0;
  const plan = buildFormation(faction, seed);
  return {
    ok: true,
    variant: plan.formationVariant,
    mirrorX: plan.mirrorX,
    jackDecoy: plan.useJackDecoyDraft,
    placements: plan.placements
  };
}
function dispatch(req) {
  switch (req && req.cmd) {
    case "hello":
      return { ok: true, protocol: PROTOCOL_VERSION, engine: "checards-ts-bridge", node: process.version, games: gamesStarted };
    case "new_game":
      resetGame({ fast: req.fast });
      return { ok: true };
    case "setup":
      return handleSetup(req);
    case "act":
      return handleAct(req);
    case "quit":
      return { ok: true, quit: true };
    default:
      return { ok: false, error: `unknown cmd '${req && req.cmd}'` };
  }
}
function writeLine(text) {
  const buf = Buffer.from(text + "\n", "utf8");
  let off = 0;
  while (off < buf.length) {
    try {
      off += fs.writeSync(1, buf, off, buf.length - off);
    } catch (e) {
      if (e && e.code === "EAGAIN") {
        Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 2);
        continue;
      }
      process.exit(0);
    }
  }
}
var rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on("line", (line) => {
  const trimmed = line.trim();
  if (!trimmed) return;
  let response;
  let quit = false;
  try {
    const req = JSON.parse(trimmed);
    response = dispatch(req);
    quit = Boolean(response && response.quit);
    if (response && "quit" in response) delete response.quit;
  } catch (e) {
    response = { ok: false, error: String(e && e.stack || e) };
  }
  writeLine(JSON.stringify(response));
  if (quit) process.exit(0);
});
rl.on("close", () => process.exit(0));
writeLine(JSON.stringify({ ok: true, ready: true, protocol: PROTOCOL_VERSION, engine: "checards-ts-bridge" }));
