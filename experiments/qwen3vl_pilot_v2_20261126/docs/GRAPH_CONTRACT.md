# C0 temporal relation graph contract (pilot version 2, proposed freeze)

## Purpose
The C0 intermediate is a *representation of visual evidence*, not a sequence of asserted FineBio answer labels. The scientific comparison is whether a structured representation of hands, objects, parts, relations, and changes before final action extraction changes the accuracy or evidence faithfulness of the final four-field atomic output.

## Fields
One JSON object, ordered fields: `entities`, `relations`, `operations`, `other_visible_actions`.

`entities`: stable video-local IDs; each item has `id`, `type`, `description`. Declare the hand, object, and object-part entities needed by edges, without inventing objects or anatomical components not visible.

`relations`: each edge has `source`, `relation`, `target`, `start_s`, `end_s`, `certainty`. `source` and any non-null `target` must point to declared entity IDs. Times are clip-relative numeric seconds in [0,3], start <= end. `certainty` is `visible` (supported by sampled video) or `uncertain` (ambiguous from the available frames). `target` can be null for unary movement (`plunger_1`, `moves_down`, null). Concurrent states may overlap. Do not duplicate persistent relations every frame.

## Semantics
- Observational edges: `right_hand holds pipette_1`, `tip_1 near tube_1`, `pipette_1 moves_toward tip_1`, `plunger_1 moves_down`, `tube_1 placed_on rack_1`. These are **examples of edge form**, not a closed predicate vocabulary or claims about the selected videos.
- Prefer a specific moving component as `source` for physical motion. A pipette *plunger* moving is distinct from the whole pipette moving.
- A relation is not a license to invent fluid aspiration/dispensing. `dispenses` should appear only if the relevant fluid behavior is actually visible. Inferring normal procedure does not count as seeing its execution.
- Distinguish persistent state from change: `holds` over an interval versus `moves_toward` over an interval. Do not claim a transition when only static frames show proximity.
- `uncertain` means the visual evidence cannot establish the relation conclusively, not an arbitrary low probability. The output does not contain calibrated probabilistic confidence.
- No global ontology completeness is claimed. The pilot schema is intentionally semi-open and is expected to evolve for full video-to-execution-log systems. The final operations remain restricted to the ten FineBio verbs plus a separate open-form list of other visible activities.

## Temporal precision and annotation
The input is 24 frames over 3 seconds. Times are approximate and not a precise localization benchmark; evaluation can qualitatively assess correct order and overlap. FineBio provides verb/hand/object references but **does not provide a ready-made complete human-reviewed relation graph for every selected clip**. It is invalid to compute graph semantic F1 automatically against a graph inferred only from FineBio action labels. Blind case-level review is necessary.

## Contradiction examples
- `right_hand releases pipette` is **not** interchangeable with `right_hand releases pipette_plunger`; the former asserts loss of grip, the latter possible pressure relaxation.
- `pipette dispenses solution` cannot be inferred merely from its position above a vessel.
- A written protocol step is not a visible graph edge unless the activity actually happened.

## One-shot demonstration
TR_010 (training source P02_04_01 at 0.930–3.930 s) is the first-choice candidate. Official labels suggest right-hand take of yellow pipette, left-hand open of yellow tip rack and right-hand pipette insertion into a tip. The first two transitions are visually clear at the reduced input rate; fine insertion evidence must still be checked at original resolution. Do not finalize a C1 worked graph until the observable relations and timings have been human-reviewed. TR_003 (P01_01_02 at 81.340–84.340 s) is a complementary candidate; the annotated pipette press is difficult to verify at 8 FPS. A graph that asserts visible plunger motion there without confirmation would be a misleading demonstration.