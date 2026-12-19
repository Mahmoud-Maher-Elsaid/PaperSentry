# Submission checklist (ticked only after verification in Phase 2)

- [ ] `pytest tests/final_jrv` passes (A1)
- [ ] Screening gate G1 decided and logged (`v3/results/FINAL_JRV/screening.json`)
- [ ] CV gate G2 decided and logged (`v3/results/FINAL_JRV/cv.json`); partial CV disclosed if applicable
- [ ] Exactly one system frozen (`v3/results/FINAL_JRV/FREEZE_MANIFEST.json`, committed before the reserve was opened)
- [ ] Reserve opened exactly once, after the freeze (`v3/protocol/access/scifact-internal-reserve.json`) (A9)
- [ ] Reserve metrics independently recomputed from the saved predictions
- [ ] `v3/results/FINAL_JRV/final/summary.json` and figures present
- [ ] Notebook executed with no errors; inlined sources match the package (A10)
- [ ] PDF rendered and every page visually checked
- [ ] Streamlit app checked headless and with the scripted pipeline check
- [ ] README results table generated from summary.json
- [ ] Acceptance criteria A1–A10 reported as met or not met
- [ ] Staged files reviewed (no data, claim text, weights or secrets); pushed to the private remote
