# Partial mRMR check (NOT the official Table 1.4)

Produced to verify `src/run_mrmr.py` end to end on the caches that existed in the repository on 10 Dec 2026:
Swin-Tiny (768) + BoVW (100) = 868 columns, TRAIN and VAL only. The handcrafted cache and the Swin-Tiny
TEST cache did not exist yet, so this is **not ALL** and TEST was not touched.

    python src/build_all.py --methods transformer bovw --splits train val --out features/all_partial
    python src/run_mrmr.py --all-dir features/all_partial --out results/mrmr_partial_transformer_bovw

Re-run on the official ALL (handcrafted -> transformer -> BoVW) for the report; see README section 10.
