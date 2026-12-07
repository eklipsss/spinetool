@echo off
setlocal enabledelayedexpansion
rem 2026-12-01, chain AX: pilot P1.3-P1.5 of the applied task "spine segmentation trained on synthetic branches"
rem (docs\neuron-model\reviews\applied-tasks-review.md, section 2). Roughly 1 day: CPU for generation / assembly / export,
rem the NAS read of ~130 neurons (~2-3 h), GPU for the three trainings. Disk: samples + operator cache ~40-60 GB on C:.
rem Install first (once): pip install robust_laplacian   (optional; without it the cotangent Laplacian is used)
rem
rem AX0 5 000 synthetic T+P requests from TRAINING branches of splits_v1 (Minnie65; T0 with the neuron effect, newest
rem     *_t0-neuron, mode per_neuron; P1b2 of 2026-11-17_072620_p1) - the synthetic set never copies val / test branches
rem AX1 assembly with MoGen A spines (d8_pw8, 500 meshes) chosen by trunk radius; NOW with exact face labels (labels/)
rem AX2 export synthetic samples, valid branches only, isotropic remeshing to 95 nm edges (= Minnie65 EM meshes)
rem AX3 export REAL Minnie65 branches from the NAS: a seeded 10 %% of the training neurons of splits_v1 + all val neurons;
rem     labels spines/ (primary) and spines_neurd/ (NEURD), VORTEX spine / shaft synapse points
rem AX4 agreement of the two labellings with the VORTEX synapses on the val neurons (the ceiling and the "algorithm" baseline)
rem AX5 trainings (DiffusionNet, HKS input, 8 meshes per step), validation every 1000 steps on 200 train meshes and 600 val
rem     meshes (same estimator, train / val curves in logs\metrics_val.jsonl):
rem       R10   real 10 %% of the training neurons only
rem       S     synthetic only (zero-shot to real)
rem       S2R10 S then fine-tuned on the same real 10 %%
rem AX6 evaluation of the LAST checkpoints (rule fixed in advance) on all val branches with spines: references spines/,
rem     NEURD and VORTEX synapses; paired neuron bootstrap S2R10 - R10, S - R10, models - labellings.
rem     Success (stated in advance): S2R10 - R10 synapse recall > 0 with the 95 %% interval above 0 at a false rate not higher.
rem AX7 external test DenSpineEM (train mode): download ~9 GB (M50 + M10), meshes at 95 nm, point IoU as Gu et al. 2025
rem     (their PointNet++ 69.5 / 73.3 %%, Point Transformer + FFD 90.7 / 91.7 %%; our conversion ceiling ~0.96 on one crop)
rem Two modes (argument 1), so the CPU / NAS part can run NEXT TO a GPU chain (AV) and the trainings after it:
rem   prep   AX0-AX4 only (generation, assembly, export, label agreement; CPU and NAS, no GPU)
rem   real   AX3-AX4 only (the NAS part again; 2026-12-01 the prep run met the NAS offline and exported 0 neurons)
rem   agree  AX4 only (2026-12-02: AX4 of the real run failed on branches without spines_neurd/, fixed in samples.load_sample)
rem   train  AX5-AX7 only (reuses the samples of a previous prep / real run; stops if the real index is empty)
rem   denspine  AX7 only (2026-12-05: AX7 of the train run failed on a broken index left by the earlier full-disk run)
rem   boundary  AX8 only (2026-12-06: where R10 / S / S2R10 disagree with the reference: border or whole spines; GPU for the
rem             predictions, ~1 h; needs the trained runs and both sample indices)
rem   border    AX9 only (2026-12-07: move the predicted spine border by delta nm; delta chosen by 2-fold cross-fitting over
rem             DenSpineEM dendrites on the point IoU, held-out scores against delta = 0; the delta chosen on all dendrites
rem             applied unchanged to Minnie65 val branches with VORTEX synapses; GPU for the predictions, ~1 h)
rem   (none) everything
rem Log: scripts\neuron_model\overnight\2026-12-01_AX_spine-segmentation-pilot.bat prep > logs_AX_prep.txt 2>&1
rem      scripts\neuron_model\overnight\2026-12-01_AX_spine-segmentation-pilot.bat train > logs_AX_train.txt 2>&1

set REPO=C:\Users\Student\LipsEkaterina\GitHub\spinetool
set RUNS=runs\training\neuron-model
set ANA=runs\analysis\neuron-model
set SPLITS=data\processed\neuron-model\splits
set B=C:\Users\Student\LipsEkaterina\data\minnie65\preprocessed_branches
set RAW=O:\Datasets
set META=%REPO%\datasets\minnie65\minnie65_metadata
set MA=%RUNS%\2026-10-20_213103_mogen-ft-dev
set MAN=%MA%\meshes_poisson_d8_pw8_n500\seed_1
set P1H=%RUNS%\2026-11-17_072620_p1
set SEG=%ANA%\spine_segmentation\2026-12-01_ax
set SAMPLES=%SEG%\samples
rem 2026-12-03: the operator cache moved to D: (on C: the cache of AX5 filled the disk) and got unique names per sample
rem (the old C:\...\cache\seg_operators has colliding names of different neurons: do not reuse it, it can be deleted)
set OPS=D:\LipsEkaterina\cache\seg_operators
set PYTHONIOENCODING=utf-8
set CFG=configs\neuron-model\segmentation\diffusionnet.yaml

cd /d %REPO%
set MODE=%1
set REAL=%SAMPLES%\index_minnie65.parquet
set SYN=%SAMPLES%\index_synthetic_assembly_seg.parquet
if /i "%MODE%"=="real" goto :ax3
if /i "%MODE%"=="agree" (
  if not exist %REAL% (echo NO real samples %REAL%: run the real mode first & goto :end)
  goto :ax4
)
if /i "%MODE%"=="train" (
  if not exist %REAL% (echo NO real samples %REAL%: run the prep mode first & goto :end)
  if not exist %SYN% (echo NO synthetic samples %SYN%: run the prep mode first & goto :end)
  python -c "import sys, pandas as pd; sys.exit(0 if len(pd.read_parquet(r'%REAL%')) else 1)"
  if errorlevel 1 (echo EMPTY real samples %REAL%: run this chain with the argument real ^(NAS online^) & goto :end)
  goto :ax5
)
if /i "%MODE%"=="denspine" goto :ax6
if /i "%MODE%"=="boundary" goto :ax6
if /i "%MODE%"=="border" goto :ax6
set T0N=
for /f "delims=" %%d in ('dir /b /ad /o-n %RUNS%\*_t0-neuron 2^>nul') do (if not defined T0N set T0N=%RUNS%\%%d)
if not defined T0N (echo NO T0 run with the neuron effect & goto :end)
if not exist %P1H%\p0_bundle.json (echo NO P1 run %P1H% & goto :end)
if not exist %MAN%\sample_00000 (echo NO MoGen A meshes %MAN% & goto :end)
if not exist %META%\vortex_compartment_targets.parquet (echo NO VORTEX table in %META% & goto :end)
echo T0 %T0N% / P1 %P1H% / spines %MAN%

echo ===== [AX0] 5000 synthetic T+P from training branches ===== %date% %time%
python scripts\neuron_model\generate_tp.py --t0-run %T0N% --t0-model parabola_mix_neuron --p0-run %P1H% --mode generated --n 5000 --seed 11 ^
  --split train --dataset minnie65 --t0-neuron per_neuron --out-root %SEG%\tp
if errorlevel 1 (echo GENERATION FAILED & goto :end)
set TP=
for /f "delims=" %%d in ('dir /b /ad /o-n %SEG%\tp') do (if not defined TP set TP=%SEG%\tp\%%d)
echo T+P set: %TP%

echo ===== [AX1] assembly with MoGen A spines and face labels ===== %date% %time%
python scripts\neuron_model\assemble_branches.py --tp-dir %TP% --spines %MAN% --context-spines %B%\branch_spines.parquet --n-branches 0 --seed 1 --out %TP%\assembly_seg
if errorlevel 1 (echo ASSEMBLY FAILED & goto :end)

echo ===== [AX2] synthetic samples, remeshed to 95 nm ===== %date% %time%
python scripts\neuron_model\export_segmentation_samples.py synthetic --assembly %TP%\assembly_seg --valid-only --remesh-edge-nm 95 --out %SAMPLES%
if errorlevel 1 (echo SYNTHETIC EXPORT FAILED & goto :end)

:ax3
if not exist %RAW%\minnie65 (echo NAS %RAW%\minnie65 is not reachable: real export skipped & goto :end)
echo ===== [AX3] real Minnie65 samples: 10 %% of train neurons + val neurons ===== %date% %time%
python scripts\neuron_model\export_segmentation_samples.py real --root %RAW% --dataset minnie65 --metadata-dir %META% ^
  --splits %SPLITS%\splits_v1.parquet --only-splits train val --split-fraction train=0.1 --seed 1 --out %SAMPLES%
if errorlevel 1 (echo REAL EXPORT FAILED & goto :end)

:ax4
echo ===== [AX4] agreement of spines/ and NEURD with the VORTEX synapses (val neurons) ===== %date% %time%
python scripts\neuron_model\evaluate_spine_segmentation.py --index %REAL% --split val --synapse-only --predictor spines=label:vertex_label ^
  --predictor neurd=label:vertex_label_alt --pair neurd:spines --out %SEG%\label_agreement_val_synapses
python scripts\neuron_model\evaluate_spine_segmentation.py --index %REAL% --split val --min-spines 1 --predictor spines=label:vertex_label ^
  --predictor neurd=label:vertex_label_alt --pair neurd:spines --out %SEG%\label_agreement_val

if /i "%MODE%"=="prep" (echo prep done: run this chain with the argument train after the GPU is free & goto :end)
if /i "%MODE%"=="real" (echo real export done: run this chain with the argument train after the GPU is free & goto :end)
if /i "%MODE%"=="agree" (echo label agreement done & goto :end)

:ax5
rem free space where the operator cache goes (the folder itself: a raw string r'D:\' would be a Python syntax error)
if not exist %OPS% mkdir %OPS%
python -c "import shutil, sys; free = shutil.disk_usage(sys.argv[1]).free / 1e9; print(f'free for the operator cache: {free:.0f} GB (it needs ~90 GB)'); sys.exit(0 if free > 100 else 3)" %OPS%
if errorlevel 3 (echo NOT ENOUGH SPACE for the operator cache %OPS% & goto :end)
if errorlevel 1 (echo FREE SPACE CHECK FAILED & goto :end)
set COMMON=data.operator_cache=%OPS% "data.val.indexes=[%REAL%]" data.val.limit=600 train.validate_every=1000 train.checkpoint_every=1000 train.keep_every=1000

echo ===== [AX5a] R10: real 10 %% only ===== %date% %time%
python scripts\neuron_model\train_spine_segmentation.py --config %CFG% name=spine-seg-r10 "data.train.indexes=[%REAL%]" data.train.sources=[minnie65] ^
  train.max_steps=15000 %COMMON%
echo ===== [AX5b] S: synthetic only ===== %date% %time%
python scripts\neuron_model\train_spine_segmentation.py --config %CFG% name=spine-seg-s "data.train.indexes=[%SYN%]" data.train.sources=[synthetic] ^
  train.max_steps=15000 %COMMON%
set RUN_S=
for /f "delims=" %%d in ('dir /b /ad /o-n %RUNS%\*_spine-seg-s 2^>nul') do (if not defined RUN_S set RUN_S=%RUNS%\%%d)
if not defined RUN_S (echo NO run S, S2R10 skipped & goto :ax6)
echo ===== [AX5c] S2R10: S fine-tuned on real 10 %% ===== %date% %time%
python scripts\neuron_model\train_spine_segmentation.py --config %CFG% name=spine-seg-s2r10 "data.train.indexes=[%REAL%]" data.train.sources=[minnie65] ^
  model.init_checkpoint=%RUN_S%\checkpoints\latest.pt optimizer.lr=3.0e-4 train.max_steps=8000 %COMMON%

:ax6
set PRED=--predictor spines=label:vertex_label --predictor neurd=label:vertex_label_alt
set PREDM=
for %%n in (r10 s s2r10) do (
  set R=
  for /f "delims=" %%d in ('dir /b /ad /o-n %RUNS%\*_spine-seg-%%n 2^>nul') do (if not defined R set R=%RUNS%\%%d)
  if defined R (
    set PRED=!PRED! --predictor %%n=run:!R!
    set PREDM=!PREDM! --predictor %%n=run:!R!
    echo run %%n: !R!
  )
)
if /i "%MODE%"=="denspine" goto :ax7
if /i "%MODE%"=="boundary" goto :ax8
if /i "%MODE%"=="border" goto :ax9
echo ===== [AX6] evaluation of the last checkpoints on all val branches with spines ===== %date% %time%
python scripts\neuron_model\evaluate_spine_segmentation.py --index %REAL% --split val --min-spines 1 !PRED! ^
  --pair s2r10:r10 --pair s:r10 --pair r10:spines --pair s2r10:spines --pair s:neurd --operator-cache %OPS% --out %SEG%\evaluation_val
echo ===== [AX6b] the same on the val branches that carry VORTEX synapses (any number of spines) ===== %date% %time%
python scripts\neuron_model\evaluate_spine_segmentation.py --index %REAL% --split val --synapse-only !PRED! ^
  --pair s2r10:r10 --pair s:r10 --pair r10:spines --pair s2r10:spines --operator-cache %OPS% --out %SEG%\evaluation_val_synapses

:ax7
echo ===== [AX7] external test DenSpineEM (manual labels; M50 Kasthuri + M10 early MICrONS; H10 = H01, left out) ===== %date% %time%
set DS=D:\LipsEkaterina\data\denspine
if not exist %DS%\mouse_1000000_10000 python scripts\neuron_model\export_denspine_samples.py --download --root %DS% --parts seg_den mouse
rem 2026-12-05: a broken 4-byte index_denspine.parquet left by the run that met the full disk made the export step skip and the
rem evaluation fail; an index without any sample is moved to trash\ (timestamped) and the export runs again
set IDX=%SAMPLES%\index_denspine.parquet
if exist %IDX% (
  python -c "import sys, pandas as pd; sys.exit(0 if len(pd.read_parquet(sys.argv[1])) else 1)" %IDX% 2>nul
  if errorlevel 1 (
    if not exist %REPO%\trash mkdir %REPO%\trash
    for /f %%t in ('python -c "import time; print(time.strftime('%%Y%%m%%d-%%H%%M%%S'))"') do move %IDX% %REPO%\trash\%%t_index_denspine.parquet
    echo broken DenSpineEM index moved to trash
  )
)
if not exist %IDX% python scripts\neuron_model\export_denspine_samples.py --root %DS% --parts seg_den mouse --remesh-edge-nm 95 --out %SAMPLES%
if not exist %IDX% (echo DENSPINE EXPORT FAILED & goto :end)
if defined PREDM python scripts\neuron_model\evaluate_spine_segmentation.py --index %SAMPLES%\index_denspine.parquet --split test !PREDM! ^
  --reference vertex_label points --pair s2r10:r10 --pair s:r10 --operator-cache %OPS% --out %SEG%\evaluation_denspine

:ax8
if /i not "%MODE%"=="boundary" goto :end
echo ===== [AX8] border diagnostics: DenSpineEM manual labels and Minnie65 spines/ ===== %date% %time%
rem R10 / S2R10 learnt the spines/ border; on DenSpineEM S wins by +0.36 point IoU. A border convention difference shows as
rem errors at the base / near the reference border, a data shift as missed or spurious whole spines (boundary.py).
if not defined PREDM (echo NO trained runs found & goto :end)
python scripts\neuron_model\diagnose_spine_boundaries.py --index %SAMPLES%\index_denspine.parquet --split test !PREDM! ^
  --pair r10:s --pair s2r10:s --pair s2r10:r10 --operator-cache %OPS% --out %SEG%\boundaries_denspine
python scripts\neuron_model\diagnose_spine_boundaries.py --index %REAL% --split val --max-samples 1500 !PREDM! ^
  --predictor neurd=label:vertex_label_alt --pair r10:s --pair s2r10:s --pair s2r10:r10 --operator-cache %OPS% --out %SEG%\boundaries_minnie65_val

:ax9
if /i not "%MODE%"=="border" goto :end
echo ===== [AX9] moving the predicted spine border: delta chosen on held-out DenSpineEM dendrites ===== %date% %time%
rem AX8: the errors of S on DenSpineEM sit at the border (spine continued into the shaft), R10 sets the base too high on
rem Minnie65. Rule fixed in advance: grid -150..300 nm, 2 folds of dendrites (seed 0), delta maximising the point IoU on
rem the other fold; cross-fitted held-out score against delta = 0 (paired neuron bootstrap). Transfer: the delta chosen
rem on all DenSpineEM dendrites, unchanged, on Minnie65 val branches with VORTEX synapses (recall / false rate).
if not defined PREDM (echo NO trained runs found & goto :end)
python scripts\neuron_model\calibrate_spine_border.py --index %SAMPLES%\index_denspine.parquet --split test --min-spines 1 !PREDM! ^
  --reference points vertex_label --select points:iou_spine --folds 2 --seed 0 --operator-cache %OPS% --out %SEG%\border_denspine
if errorlevel 1 (echo AX9 DENSPINE FAILED & goto :end)
python scripts\neuron_model\calibrate_spine_border.py --index %REAL% --split val --synapse-only !PREDM! ^
  --reference synapse vertex_label vertex_label_alt --select none --fixed-from %SEG%\border_denspine\chosen.json --operator-cache %OPS% --out %SEG%\border_minnie65_val

:end
echo ===== chain AX done ===== %date% %time%
