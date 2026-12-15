# Segment fixtures (stage 2)

Small inputs for the identical-track tools. Units: m, ns, GeV; z altitude a.s.l.; the table
frame is x north, y west, z up. Contract: `docs/design.md`.

| File | What | Made by |
|---|---|---|
| `synthetic.csv` + `synthetic.meta.json` | 30 segments, flag 4: e+-, mu+-, protons, threshold crossings (proton at 60 GeV, mu- at 8 GeV), a below-threshold track, bent 2 km steps (flag 1 plus flag 4, path longer than chord) | `c8val segments synth --out fixtures/segments` |
| `c7_handmade_dump.txt` | Three CERENK steps in the C7 dump format (patch `c7-cerenk-dump.patch`), toy values: `cyield` 100 /cm, `cersiz` 1, `eta1` = 1.0003 (constant) | Written from the CERENK formulas in `src/corsika8_validation/cerenk_ref.py`; not a CORSIKA run |

The dump excerpt has two tracks: steps 1 and 2 chain (step 2 starts where step 1 ends),
step 3 is a separate muon with an energy loss of 10 to 3 GeV, so only two of its three
sub-steps are above threshold. Its `B` lines carry azimuths 0, 2, 4 (step 1) to show that
`cos_cone` does not depend on the azimuth.

Conversion check: `c8val segments convert-c7 fixtures/segments/c7_handmade_dump.txt --out DIR`
writes `DIR/segments.csv` (flag 1, `n = eta1`, `uz = -wmean`) and `DIR/emission-c7.csv`.

Not in Git: real C7 dumps and their converted tables (they go under `$C8VAL_RAW`).
