# FINAL_JRV run log

Every run, skip, failure and gate decision is appended here.

- 2026-12-19 13:04:42Z (elapsed 11.2 min): stage validate: start
- 2026-12-19 13:04:46Z (elapsed 11.3 min): validate passed
- 2026-12-19 13:04:46Z (elapsed 11.3 min): stage validate: done
- 2026-12-19 13:04:51Z (elapsed 11.4 min): stage prepare: start
- 2026-12-19 13:05:12Z (elapsed 11.7 min): prepare: pools for 658 pool claims; token P95 590 -> max_len 512
- 2026-12-19 13:05:12Z (elapsed 11.7 min): stage prepare: done
- 2026-12-19 13:05:56Z (elapsed 12.5 min): stage smoke: start
- 2026-12-19 13:06:14Z (elapsed 12.8 min): smoke: 55.4 ex/s, peak 3.46 GiB, wall 12s
- 2026-12-19 13:06:14Z (elapsed 12.8 min): stage smoke: done
- 2026-12-19 13:07:07Z (elapsed 13.6 min): E1 reference fold 0: reproduction exact=True; frozen inner F1 0.2510, tier-2 inner F1 0.4800; outer frozen 0.2637, tier-2 0.5116
- 2026-12-19 13:13:26Z (elapsed 20.0 min): E1 reference fold 0: reproduction exact=True; frozen inner F1 0.2510, tier-2 inner F1 0.4800; outer frozen 0.2637, tier-2 0.5116
- 2026-12-19 13:14:04Z (elapsed 20.6 min): E1 reference fold 1: reproduction exact=True; frozen inner F1 0.2473, tier-2 inner F1 0.5049; outer frozen 0.2018, tier-2 0.3832
- 2026-12-19 13:14:39Z (elapsed 21.2 min): E1 reference fold 2: reproduction exact=True; frozen inner F1 0.2960, tier-2 inner F1 0.6957; outer frozen 0.2283, tier-2 0.3827
- 2026-12-19 13:15:15Z (elapsed 21.8 min): E1 reference fold 3: reproduction exact=True; frozen inner F1 0.2429, tier-2 inner F1 0.4655; outer frozen 0.2238, tier-2 0.4444
- 2026-12-19 13:15:50Z (elapsed 22.4 min): E1 reference fold 4: reproduction exact=True; frozen inner F1 0.2703, tier-2 inner F1 0.5926; outer frozen 0.2471, tier-2 0.4314
- 2026-12-19 13:17:11Z (elapsed 23.7 min): stage collect: start
- 2026-12-19 13:17:17Z (elapsed 23.8 min): collect: summary.json with 2 figures; JRV folds []; E1 folds [0, 1, 2, 3, 4]
- 2026-12-19 13:17:17Z (elapsed 23.8 min): stage collect: done
- 2026-12-19 13:17:22Z (elapsed 23.9 min): stage notebook: start
- 2026-12-19 13:17:49Z (elapsed 24.3 min): stage notebook: start
- 2026-12-19 13:17:57Z (elapsed 24.5 min): notebook: executed; errors 0, figures 4
- 2026-12-19 13:17:57Z (elapsed 24.5 min): stage notebook: done
- 2026-12-19 13:18:00Z (elapsed 24.5 min): stage report: start
- 2026-12-19 13:18:04Z (elapsed 24.6 min): report: PaperSentry_Final_Report.pdf built; 7 page images in .tmp/report_pages for visual review
- 2026-12-19 13:18:04Z (elapsed 24.6 min): stage report: done
