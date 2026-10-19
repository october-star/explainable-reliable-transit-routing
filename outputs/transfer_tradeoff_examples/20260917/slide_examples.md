# Transfer trade-off examples — Biel/Bienne → Luzern

Scheduled comparison; historical observations are annotations, not predicted probabilities.

## Example 1 · earliest departure 2026-09-17T06:45:00+02:00

| Metric | Route A: faster | Route B: larger planned slack |
| --- | --- | --- |
| Via | Olten | Bern |
| Train pair | .ojp-91-55-C.1.TA.1198.j26 → .ojp-91-24-F.1.TA.538.j26 | .ojp-91-65.1.TA.425.j26 → .ojp-91-15-B.1.TA.831.j26 |
| Origin departure / Luzern arrival | 2026-09-17T07:16:00+02:00 / 2026-09-17T08:55:00+02:00 | 2026-09-17T06:52:00+02:00 / 2026-09-17T09:01:00+02:00 |
| Transfer planned arrival / departure | 2026-09-17T07:57:00+02:00 / 2026-09-17T08:06:00+02:00 | 2026-09-17T07:18:00+02:00 / 2026-09-17T08:00:00+02:00 |
| Transfer stops (arrival → departure) | ch:1:sloid:218:2:2 #5 → ch:1:sloid:218:6:11 #1 | ch:1:sloid:7000:55:49 #3 → ch:1:sloid:7000:5:10 #9 |
| Explicit GTFS rule | type 2, line 67509, min 300 s | type 2, line 168559, min 360 s |
| Total time from request | 130.0 min | 136.0 min |
| Planned transfer slack | 240 s | 2160 s |
| Historical label | 0 (timing_feasible) | 0 (timing_feasible) |
| Historical slack | 266 s | 2379 s |

**Caution:** A larger scheduled buffer is not evidence of lower predicted failure probability.

## Example 2 · earliest departure 2026-09-17T08:00:00+02:00

| Metric | Route A: faster | Route B: larger planned slack |
| --- | --- | --- |
| Via | Bern | Olten |
| Train pair | .ojp-91-65.1.TA.409.j26 → .ojp-91-15-B.1.TA.773.j26 | .ojp-91-55-C.1.TA.1264.j26 → .ojp-91-21-D.1.TA.816.j26 |
| Origin departure / Luzern arrival | 2026-09-17T08:22:00+02:00 / 2026-09-17T10:01:00+02:00 | 2026-09-17T08:16:00+02:00 / 2026-09-17T10:05:00+02:00 |
| Transfer planned arrival / departure | 2026-09-17T08:48:00+02:00 / 2026-09-17T09:00:00+02:00 | 2026-09-17T08:57:00+02:00 / 2026-09-17T09:30:00+02:00 |
| Transfer stops (arrival → departure) | ch:1:sloid:7000:55:49 #3 → ch:1:sloid:7000:5:10 #9 | ch:1:sloid:218:2:2 #5 → ch:1:sloid:218:7:12 #2 |
| Explicit GTFS rule | type 2, line 168559, min 360 s | type 2, line 67510, min 300 s |
| Total time from request | 121.0 min | 125.0 min |
| Planned transfer slack | 360 s | 1680 s |
| Historical label | 0 (timing_feasible) | 0 (timing_feasible) |
| Historical slack | 489 s | 1951 s |

**Caution:** A larger scheduled buffer is not evidence of lower predicted failure probability.

## Example 3 · earliest departure 2026-09-17T09:00:00+02:00

| Metric | Route A: faster | Route B: larger planned slack |
| --- | --- | --- |
| Via | Bern | Olten |
| Train pair | .ojp-91-65.1.TA.431.j26 → .ojp-91-15-B.1.TA.812.j26 | .ojp-91-55-C.1.TA.1262.j26 → .ojp-91-26-C.1.TA.1253.j26 |
| Origin departure / Luzern arrival | 2026-09-17T09:22:00+02:00 / 2026-09-17T11:01:00+02:00 | 2026-09-17T09:16:00+02:00 / 2026-09-17T11:05:00+02:00 |
| Transfer planned arrival / departure | 2026-09-17T09:48:00+02:00 / 2026-09-17T10:00:00+02:00 | 2026-09-17T09:57:00+02:00 / 2026-09-17T10:30:00+02:00 |
| Transfer stops (arrival → departure) | ch:1:sloid:7000:55:49 #3 → ch:1:sloid:7000:5:10 #9 | ch:1:sloid:218:2:2 #5 → ch:1:sloid:218:7:12 #2 |
| Explicit GTFS rule | type 2, line 168559, min 360 s | type 2, line 67510, min 300 s |
| Total time from request | 121.0 min | 125.0 min |
| Planned transfer slack | 360 s | 1680 s |
| Historical label | 0 (timing_feasible) | 0 (timing_feasible) |
| Historical slack | 382 s | 1711 s |

**Caution:** A larger scheduled buffer is not evidence of lower predicted failure probability.
