# Regional edge cases (UK, Isle of Man, Ireland)

GTSRB contains German signs only. Driving in the UK, the Isle of Man and
Ireland exposes sign types and rules that a GTSRB-trained classifier has never
seen. `tsr/scenarios.py` turns these into a repeatable suite:

```bash
python -m tsr.scenarios --model models/tsr.keras   # perception + decision layer
python -m tsr.scenarios --model ''                 # decision layer only
pytest tests/test_regional.py                      # rules, no model needed
```

Each scenario has a drawn sign crop (`tsr/signs.py`) and the behaviour an ISA
function should show. Two layers are checked separately:

* **Perception:** what the GTSRB classifier outputs. *False limit rate* is the
  share of 50 randomly perturbed crops where a speed-limit class is shown above
  the 0.75 threshold that is not an acceptable reading of the sign.
* **Decision:** what `tsr/isa.py` does with the observation, given the
  supplementary plate, sign state, region and vehicle.

## Scenarios

| Scenario | Correct behaviour | Why it is hard |
| --- | --- | --- |
| Advisory green-ring 20 ("Twenty's Plenty") | Ignore: advisory, not a legal limit | Same layout as a regulatory 20; only the ring colour differs, and the classifier sees grayscale |
| LED school-zone 20, lit | Adopt 20 mph | LED dot pattern instead of a printed ring |
| LED school-zone 20, not lit | Conditional only: do not adopt | Printed number is still visible; the sign state must come from the LED ring |
| 40 mph with lorry "7.5 t" plate, seen from a car | Ignore: applies to heavy goods vehicles only | Limit and plate must be associated, and the plate must be read |
| 30 roundel on a countdown marker | Announce, do not adopt yet | The roundel looks like a limit; the limit starts at the terminal sign further on |
| National speed limit sign, GB | Adopt 60 (single) / 70 (dual) mph | Meaning depends on road type |
| Same sign, Isle of Man | No limit | Same pictogram, different legal meaning: region-dependent |
| Orange roadworks diamond with "END" plate (Ireland) | End roadworks state | Diamond shape and colour differ from the GTSRB red triangle; the plate reverses the meaning |
| UK 30 mph (control), UK 40 mph | Adopt | mph values; 40 is not a GTSRB class at all |

Lane-marking colour (yellow edge lines in Ireland) is lane detection, not sign
recognition, and is out of scope here.

> The regional colour model in [REGIONAL_MODEL.md](REGIONAL_MODEL.md) is the
> follow-up to the findings below; its results are there.

## Current results (GTSRB model from this repo)

| Scenario | Top prediction | False limit rate | With colour gate | Decision layer |
| --- | --- | --- | --- | --- |
| UK 30 (control) | Speed limit 50 km/h | 40% | 40% | pass |
| UK 40 | Vehicles > 3.5 t prohibited | 0% | 0% | pass |
| Twenty's Plenty | Vehicles > 3.5 t prohibited | 2% | **0%** | pass |
| LED school 20, lit | Speed limit 20 km/h | 18% | 18% | pass |
| LED school 20, unlit | Speed limit 120 km/h | 30% | **0%** | pass |
| 40 with 7.5 t plate | Vehicles > 3.5 t prohibited | 4% | 4% | pass |
| Countdown 30 | Speed limit 50 km/h | 38% | 38% | pass |
| National limit (GB / IoM) | Priority road | 0% | 0% | pass |
| Roadworks + END (IE) | Priority road (95% confidence) | 0% | 0% | pass |

What this shows:

1. **The GTSRB model does not transfer to UK-style signs.** Even the 30 mph
   control is read correctly only 8% of the time. Part of this is the drawn
   renderings (typeface, stroke width), but the main cause is domain shift:
   different fonts and layouts, and mph values that are not in the class set.
   Real UK/IE/IoM training data is needed, not tuning.
2. **There is no "unknown" output.** The Irish roadworks diamond is called
   "Priority road" with 95% confidence. A confidence threshold does not catch
   out-of-distribution signs, so the class set needs explicit "other sign" and
   "advisory" classes, or a dedicated out-of-distribution detector.
3. **Colour matters.** Converting to grayscale throws away the ring colour. A
   simple ring-hue check (`signs.ring_colour`) removes all false limits from
   the advisory sign and the unlit LED sign. A production model should keep
   colour input instead of relying on a heuristic.
4. **Most of these issues are not classification problems.** Plates (vehicle
   class, time window, END), countdown markers and region-specific meaning
   (national limit vs. end of restriction) are handled correctly by the
   decision layer **when it receives the right observation**. The gap is in
   perceiving plates and sign state and associating them with the main sign.

## Next steps

* Collect and label real crops for each scenario (with the date and the sign
  state), and keep them as a fixed regression set. Add them as test fixtures
  once their licence allows it.
* Add classes: UK mph limits, advisory speed, national limit, LED variants,
  "other sign"; train on colour input.
* Add a plate detector and reader (vehicle class, time window, END), and
  associate plates with the sign above them.
* Treat region as configuration (`tsr.isa.REGIONS`), fed from map/GNSS, rather
  than hard-coding one country's rules.
