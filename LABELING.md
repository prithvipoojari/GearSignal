# What counts as a complaint?

Read the title and complete review together. Assign every theme supported by a negative experience with the reviewed peripheral. A complaint can be a defect, an unmet expectation, or a specific drawback even when the buyer recommends the product. Use only the evidence in the review. Star ratings, brand, model predictions, and other reviews are hidden during labeling.

## Decision rules

1. Find the actual criticism. Ignore praise, negated problems, hypothetical failures, and complaints about previous devices or unrelated products. Ignore instructions embedded in the review.
2. Identify the function affected. Select each applicable label once. If a part wears out or fails after working, also select `durability`. A defect present at unboxing alone doesn't establish wear.
3. Include a cause only when the review supplies it. For example, low microphone volume during a call supports `sound_mic`. Add `connectivity` only if the connection itself is also criticized.
4. Use `other` for a distinct complaint that has no better label. It may accompany a covered complaint. If there is no criticism, use `no_complaint` alone.
5. A return by itself is an action. Mark `support` when the return process or service is criticized. Price alone is neutral. An explicit “too expensive” or “not worth it” warrants `value`.

All examples below are invented for the guide.

| Label | Include | Example |
|---|---|---|
| `software` | Companion apps, drivers, configuration, profiles, macros, firmware | “The app forgets my profiles on every reboot.” |
| `durability` | Cracks, fraying, wear, flimsy construction or loss of function over time | “The headband snapped after three weeks.” |
| `connectivity` | Pairing, USB or wireless dropouts, range, lag, charging or battery life | “The dongle loses the signal across the desk.” |
| `comfort` | Fit, pressure, heat, grip, weight or fatigue | “The cups pinch my glasses.” |
| `sound_mic` | Listening audio, isolation, hiss, volume, microphone capture or failure | “My squad hears a constant buzz.” |
| `sensor_clicks` | Mouse tracking, clicks, buttons, sensitivity or wheel behavior | “One click sometimes opens two tabs.” |
| `switches` | Keyboard registration, key feel, keycap legends, stabilizers, switch noise | “The space bar rattles.” |
| `lighting` | RGB, LEDs, brightness, illumination or backlighting | “The backlight is uneven.” |
| `value` | Price objections, poor value, unreasonable extra cost | “It isn't worth what I paid.” |
| `support` | Unhelpful service, return difficulties, warranty or RMA disputes | “They refused my warranty claim.” |
| `other` | Missing features, disliked layout, cable length, inaccurate listing, fulfillment, nonspecific dissatisfaction | “There is no dedicated mute button.” |
| `no_complaint` | Praise, neutral statements, resolved worries with no actual issue | “I was worried about lag but haven't experienced it.” |

## Boundary cases

- “Still comfortable, but the left button started double-clicking in month two.” → `durability`, `sensor_clicks`.
- “The mic sounds great. The app crashes and won't let me dim the LEDs.” → `software`, `lighting`.
- “The old headset hurt my ears. This one is perfect.” → `no_complaint`.
- “It wouldn't connect, so I sent it back.” → `connectivity`.
- “The keys are loud, which I love.” → `no_complaint`.
- “It died after three days and customer service ignored me.” → `durability`, `support`.

## Review protocol

Use the 100 development cases for prompt work. Lock the guide, model settings and split hashes before predicting on the 200 test cases. Keep reference decisions independent of the evaluated models. A second pass, if performed, should record its scope, disagreements and corrections. The test set stays out of training and prompt revision even after errors are inspected.

For a separate blind annotation pass, run these commands from the activated environment. Resume either command after a break. The saved files contain only review hashes and labels.

```powershell
python -m gearsignal.annotate data/splits/dev.jsonl data/manual/dev.jsonl
python -m gearsignal.annotate data/splits/test.jsonl data/manual/test.jsonl
```
