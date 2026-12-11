# bots/

Native (C++17) bots developed outside the web build.

- `algo-v16/` - the algorithmic search bot, release v16 (source of the local `checards` CLI: play, arena, replay-bot).
  See `algo-v16/README.md` and `algo-v16/README_V16.md`. Build with `make` from that folder.
- `champion-fir/champion-fir.bin` - the strongest locally trained network (md5 `39a80824489c52da1ebc7db44d85ff75`).

These do not change the web page or `engine/`; the web page still uses `web/bot` and `web/models`.
