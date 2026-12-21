# Corpus manifest

Real `.pipe` scripts from the upstream Bob repository, kept under their
upstream paths so the corpus is reproducible. All files are from
`https://raw.githubusercontent.com/Bndrwe/bob/main/<path>` (branch `main`,
fetched 2026-12-20). Sizes are bytes; sha256 sums were taken with
`Get-FileHash -Algorithm SHA256`.

| Path | Bytes | sha256 | Outcome |
|---|---|---|---|
| `bench/tasks/pipe_tee.pipe` | 269 | `2ed4cedd8042241f224224bea631ae6bc094e79ced6702e0534781e8086029fb` | parse ok; eval ok (axis= and z0= on cylinders, booleans) |
| `bench/cases/76_positional_segs.pipe` | 417 | `e45321ef8631b83bb46a0cb0b5ab10c74df65c892384ab340521221756570c42` | parse ok; eval ok (cone, torus, at=, aliases) |
| `examples/threejs_scene.pipe` | 1600 | `8b622d3368303b285471cf3f52e0234544b1281f92f3f793dc3d8b68199fb6ca` | parse ok; eval ok (bevel on boxes, material keywords, lights/camera/world/render) |
| `bench/cases/20_nested_comprehension.pipe` | 309 | `cbf8df33a1e4ec63c157ff7ad7219ecb108a480c0781fb9040114b284763be0f` | parse ok; eval ok (add(at=), range) |
| `bench/cases/83_default_uses_param.pipe` | 219 | `5c46e0c834ca6b11a5bc8775ef2baabeb447f6227bf7fab1474458bc537561dc` | parse ok; eval ok (1 part) |
| `examples/tree.pipe` | 2247 | `24a3bc6a467838af13f0db37d4a98d2f1f3f24217da4d3c7c304c24e3a795360` | parse ok; eval ok (spline/resample/tube, join, inst, smooth/flat) |
| `bench/cases/54_expr_deep_parens.pipe` | 746 | `ba1492c12602c2a7f69c9e716023d7bf49ef6148aa8ef1943352254a08065dda` | parse error: `recursion too deep` (300 nested parens, guard at 200) |
| `bench/cases/55_expr_deep_chain.pipe` | 2558 | `579eebe2f9fc0a14be961655c50f69c77a81a4d9fcd70318b0df48d4849be9af` | parse ok; eval error: `recursion too deep` (1000-term chain, eval guard) |

The expectations are asserted by `tests/corpus.rs`: a file recorded as skipped
must still fail with the same recorded reason, and one that starts evaluating
must be moved to `EvalOk` rather than passing silently.
