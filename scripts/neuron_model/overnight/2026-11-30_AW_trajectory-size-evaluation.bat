@echo off
setlocal enabledelayedexpansion
rem 2026-11-30, chain AW (part 2 of AV): meshes and the full evaluation of the size-penalty variant chosen in AV and of
rem the control, at the checkpoints chosen by the rule fixed in advance (runs\analysis\neuron-model\2026-11-30_AV_selection:
rem aw_models.txt, go.txt). Two models: GPU ~1 h for the clouds, Poisson ~1-2 h; the evaluation, 13.5 h in AQ5 with serial
rem morphometrics, now runs them in 16 processes and reuses the cached tables of A / real_poisson after the first time.
rem Runs only if AV recommends it (go.txt = yes); to evaluate anyway (the variant with the lowest size distance):
rem   select_size_checkpoint.py ... --force   (rewrites aw_models.txt and go.txt), then this chain.
rem Final evaluation on val of splits_v1 minus the dev neurons: not used for the selection (that was dev val).
rem Log: scripts\neuron_model\overnight\2026-11-30_AW_trajectory-size-evaluation.bat > logs_AW.txt 2>&1

set REPO=C:\Users\Student\LipsEkaterina\GitHub\spinetool
set SPLITS=data\processed\neuron-model\splits
set RUNS=runs\training\neuron-model
set ANA=runs\analysis\neuron-model
set MA=%RUNS%\2026-10-20_213103_mogen-ft-dev
set MAN=%MA%\meshes_poisson_d8_pw8_n500
set CMP2=%ANA%\2026-11-21_v3-vs-A-seeds
set SEL=%ANA%\2026-11-30_AV_selection
set CFGP=configs\neuron-model\reconstruction\poisson_sweep\d8_pw8.yaml
set FULL=C:/Users/Student/LipsEkaterina/GitHub/spinetool/cache/manifest_minnie65_full.parquet
set MORPH=C:/Users/Student/LipsEkaterina/GitHub/spinetool/cache/morphometrics_minnie65_full.parquet

cd /d %REPO%
if not exist %SEL%\go.txt (echo NO selection of chain AV & goto :end)
set /p GO=<%SEL%\go.txt
if not "%GO%"=="yes" (echo AV found no effective variant: full evaluation skipped & goto :end)
type %SEL%\selection.md

echo ===== [AW1] clouds 500 x 2 seeds at the chosen checkpoints, Poisson d8_pw8 ===== %date% %time%
set MODELS=--model mogen_A=%MAN% --model real_poisson=%CMP2%\real\poisson
for /f "usebackq tokens=1-3 delims=|" %%a in ("%SEL%\aw_models.txt") do (
  echo model %%a: %%b at %%c
  for %%s in (1 2) do (
    python scripts\neuron_model\generate_mogen.py --run %%b --checkpoint %%c --n-samples 500 --seed %%s --no-mesh
    python scripts\neuron_model\reconstruct_mogen_poisson.py --run %%b --seed %%s --meshes-dir %%b\meshes --out %%b\meshes_poisson_d8_pw8_%%c ^
      --poisson-config %CFGP% --workers 8
  )
  set MODELS=!MODELS! --model %%a=%%b\meshes_poisson_d8_pw8_%%c
)

echo ===== [AW2] evaluation ===== %date% %time%
python scripts\neuron_model\evaluate_generators.py !MODELS! ^
  "data.manifests=['%FULL%']" data.path_mode=absolute data.splits=%SPLITS%\splits_v1_val_minus_dev.parquet ^
  data.bbox=%SPLITS%\bbox_splits_v1.json data.drop_unassigned=true "protocol.generation_seeds=[1,2]" real.morphometrics_table=%MORPH% ^
  real.chamfer_memorization=false morphometrics.workers=16 name=generator-evaluation-trajectory-size
for /f "delims=" %%d in ('dir /b /ad /o-n %ANA%\*_generator-evaluation-trajectory-size') do (set EVAL=%ANA%\%%d& goto :evalfound)
:evalfound
echo evaluation run: %EVAL%
python scripts\neuron_model\make_quality_report.py --out %EVAL%\quality --s-eval %EVAL%
type %EVAL%\postprocessed\summary.md

:end
echo ===== chain AW done ===== %date% %time%
