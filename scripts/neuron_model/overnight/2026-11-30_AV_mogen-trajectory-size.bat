@echo off
setlocal enabledelayedexpansion
rem 2026-11-30, chain AV (part 1 of 2; part 2 = AW, meshes and the full evaluation, only if AV shows an effect).
rem Size penalty of MoGen on the SAMPLING trajectory with the energy distance (flow.size_energy, flow.trajectory_size_loss).
rem About 9 h, GPU. Unconditional, as A; all runs continue A from its latest weights on the same 15 000 spines (dev cache).
rem
rem Why (after AQ): the mean penalty from the true x_t (1) was satisfied on its own short rollouts while sampling from
rem noise stayed biased, (2) had collapsed solutions (p99 of the size 0.4 of the real one), (3) dominated the update:
rem grad_norm 10-300 with the penalty against 0.2-0.3 without, clipped to 0.1, so the Flow Matching term was almost lost.
rem Now: n_gen = 4 clouds from PURE NOISE by the generation sampler (mogen_cosine grid, midpoint rule, fp32), n_steps 32
rem with gradients through all steps (checkpointing), energy distance between the distribution of (log radial, log axial
rem rms size) of these clouds and 4096 real training clouds (standardised); the penalty gradient is rescaled to `ratio` x
rem the norm of the Flow Matching gradient of the micro-batch; once per 8 optimizer steps.
rem Monitor at step 0 and every 1000 steps: 64 clouds from fixed noise, 100 steps (the real sampler), energy distance to
rem the training AND the validation (dev val) real clouds with jackknife SE (val_sample_size_ed[_val][_se]).
rem AV0 A with 32 against 100 sampler steps (300 clouds): does the 32-step sampler of the penalty see the real size?
rem AV1 ratio 1      AV2 ratio 3      AV3 control: the same continuation without the penalty (monitor only)
rem     If a training runs out of GPU memory: flow.size_energy.n_gen=2 or flow.size_energy.grad_steps=8.
rem AV4 loss curves (train / val, one estimator, kept checkpoints)
rem AV5 checkpoint and variant by the rule fixed in advance (select_size_checkpoint.py, evaluation/checkpoint_selection.py):
rem     the last checkpoint unless an earlier one has a lower size distance (val reference) beyond 2 SE with the FM val loss
rem     not worse than the control beyond 2 SE; a variant counts if it beats the control beyond 2 SE; go.txt = yes / no
rem AV6 300 clouds at the chosen checkpoint of every run -> cloud_size_diagnostics against the real clouds and A
rem Log: scripts\neuron_model\overnight\2026-11-30_AV_mogen-trajectory-size.bat > logs_AV.txt 2>&1

set REPO=C:\Users\Student\LipsEkaterina\GitHub\spinetool
set RUNS=runs\training\neuron-model
set ANA=runs\analysis\neuron-model
set MA=%RUNS%\2026-10-20_213103_mogen-ft-dev
set MAN=%MA%\meshes_poisson_d8_pw8_n500
set CMP2=%ANA%\2026-11-21_v3-vs-A-seeds
set SEL=%ANA%\2026-11-30_AV_selection
set COMMON=model.init=run model.init_run=%MA% model.init_checkpoint=latest train.max_steps=6000 train.validate_every=1000 train.checkpoint_every=1000 train.keep_every=1000 train.validate_at_start=true
set MON=flow.size_sample_monitor={n_samples: 64, batch: 16, n_ref: 4096}

cd /d %REPO%
if not exist %MA%\config.yaml (echo NO run A & goto :end)

echo ===== [AV0] A: 32 against 100 sampler steps ===== %date% %time%
python scripts\neuron_model\generate_mogen.py --run %MA% --checkpoint latest --n-samples 300 --seed 1 --steps 32 --tag steps32_seed_1 --no-mesh
python scripts\neuron_model\cloud_size_diagnostics.py --manifest cache\minnie65_v1_60k\manifest.parquet --real real=%CMP2%\real\poisson\seed_1 ^
  --gen A=%MAN%\seed_1 --gen A-steps32=%MA%\meshes\steps32_seed_1 --out %ANA%\2026-11-30_steps32-size

echo ===== [AV1] A continued, trajectory size penalty, ratio 1 ===== %date% %time%
python scripts\neuron_model\train_mogen.py --config %MA%\config.yaml name=mogen-a-cont-traj1 %COMMON% "%MON%" ^
  "flow.size_energy={ratio: 1.0, every: 8, n_gen: 4, n_steps: 32, n_ref: 4096}"
echo ===== [AV2] the same, ratio 3 ===== %date% %time%
python scripts\neuron_model\train_mogen.py --config %MA%\config.yaml name=mogen-a-cont-traj3 %COMMON% "%MON%" ^
  "flow.size_energy={ratio: 3.0, every: 8, n_gen: 4, n_steps: 32, n_ref: 4096}"
echo ===== [AV3] control: the same continuation without the penalty ===== %date% %time%
python scripts\neuron_model\train_mogen.py --config %MA%\config.yaml name=mogen-a-cont-ctrl %COMMON% "%MON%"

for %%n in (a-cont-traj1 a-cont-traj3 a-cont-ctrl) do (
  for /f "delims=" %%d in ('dir /b /ad /o-n %RUNS%\*_mogen-%%n 2^>nul') do (
    if not defined RUN_%%n set RUN_%%n=%RUNS%\%%d
  )
)
echo runs: !RUN_a-cont-traj1! / !RUN_a-cont-traj3! / !RUN_a-cont-ctrl!
if not defined RUN_a-cont-ctrl (echo NO control run & goto :end)

echo ===== [AV4] loss curves (train and val, one estimator, kept checkpoints) ===== %date% %time%
for %%n in (a-cont-traj1 a-cont-traj3 a-cont-ctrl) do (
  if defined RUN_%%n python scripts\neuron_model\eval_training_curves.py --run !RUN_%%n! --include-init
)

echo ===== [AV5] checkpoint and variant by the rule fixed in advance ===== %date% %time%
set VARS=
if defined RUN_a-cont-traj1 set VARS=!VARS! --variant traj1=!RUN_a-cont-traj1!
if defined RUN_a-cont-traj3 set VARS=!VARS! --variant traj3=!RUN_a-cont-traj3!
python scripts\neuron_model\select_size_checkpoint.py !VARS! --control ctrl=!RUN_a-cont-ctrl! --out %SEL%

echo ===== [AV6] 300 clouds at the chosen checkpoints and their size ===== %date% %time%
set SIZEGEN=
for /f "usebackq tokens=1-3 delims=|" %%a in ("%SEL%\checkpoints.txt") do (
  python scripts\neuron_model\generate_mogen.py --run %%b --checkpoint %%c --n-samples 300 --seed 1 --tag size_%%c_seed_1 --no-mesh
  set SIZEGEN=!SIZEGEN! --gen %%a-%%c=%%b\meshes\size_%%c_seed_1
)
python scripts\neuron_model\cloud_size_diagnostics.py --manifest cache\minnie65_v1_60k\manifest.parquet --real real=%CMP2%\real\poisson\seed_1 ^
  --gen A=%MAN%\seed_1 !SIZEGEN! --out %ANA%\2026-11-30_trajectory-size-clouds
type %SEL%\selection.md
echo full evaluation (chain AW) recommended:
type %SEL%\go.txt

:end
echo ===== chain AV done ===== %date% %time%
