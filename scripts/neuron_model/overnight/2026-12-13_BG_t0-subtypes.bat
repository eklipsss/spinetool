@echo off
setlocal enabledelayedexpansion
rem 2026-12-13, chain BG. Stage 3 of the evaluation protocol v2, part T: the detailed cell type in T0 (model.subtypes).
rem CPU only: can run next to chain BE (BE uses the GPU and one or two cores). Do NOT run the "summary" part before BE is done:
rem it writes evaluation folders into the T / P sets of BE2.
rem
rem Why: the stage-1 effect table of BE (2026-12-08_103244_effect-table) marks the detailed cell type as a condition for T
rem (76 relevant effects; P 81, S 194). P0 / P1b2 already has the detailed types (tau 0.5, chain Y); T0 had only the binary type.
rem Recipe = T0 of chain AN (2026-11-25_015330_t0-neuron: Minnie65 + H01, parabola_mix_neuron, neuron effects) + model.subtypes:
rem a column per detailed type with >= 3 training neurons (never Unsure*), the prior N(0, tau^2) on its coefficients (deviation
rem from the binary type), tau chosen among t0.yaml subtype_prior_sd by the predictive density of the profile pair on val, tau = 0
rem (no detailed types) always tried (fit.choose_subtype_prior); the gate of the mixture gets N(0, 1) on the log odds.
rem generate_tp passes the detailed type of the source branch to T0 since 2026-12-13 (before it was dropped from the T0 request).
rem   BG1 fit_t0 (same data and settings as AN + model.subtypes=true)
rem   BG2 generate_tp on val, every eligible branch once, Minnie65 and H01, seeds 1 and 2, posterior neuron effects, rejection bc,
rem       P1b2 of 2026-11-17_072620_p1 - the same requests as BE2, only T0 differs
rem   BG3 ("summary", after BE): evaluate_assembled_branches on the BG2 sets and the BE2 sets, summarize_tp_variants paired
rem       subtypes against base (BE2), per dataset
rem Decision rule (written before the run): the detailed types stay in T0 if BG1 chooses tau > 0 on val AND, in BG3 (Minnie65,
rem both seeds pooled), neither the thin share nor P(thin | real thin) drops significantly and the excess of spines per branch does
rem not rise significantly against base. The reproduction of the cell-type effects of T is judged by the stage-4 rerun.
rem Logs:
rem   scripts\neuron_model\overnight\2026-12-13_BG_t0-subtypes.bat > logs_BG.txt 2>&1
rem   scripts\neuron_model\overnight\2026-12-13_BG_t0-subtypes.bat summary > logs_BG_summary.txt 2>&1   (after BE)
rem Time: BG1 1-3 h (functional direction fit ~20 min, subtype prior choice, ECM of the neuron effects), BG2 < 1 h.

set REPO=C:\Users\Student\LipsEkaterina\GitHub\spinetool
set DATA=C:\Users\Student\LipsEkaterina\data
set RUNS=runs\training\neuron-model
set ANA=runs\analysis\neuron-model
set SPL=data\processed\neuron-model\splits
set SPLITH=%SPL%\splits_v1_h01.parquet
set ROOTS=%DATA%\minnie65\preprocessed_branches;%DATA%\h01\preprocessed_branches
set P1H=%RUNS%\2026-11-17_072620_p1
set OUT=%ANA%\tp_generation\stage3_t0sub
set BASE=%ANA%\tp_generation\stage4_v3

cd /d %REPO%
if "%1"=="summary" goto :summary
if not exist %P1H%\p0_bundle.json (echo NO P1 run %P1H% & goto :end)

echo ===== [BG1] fit_t0 with the detailed cell types ===== %date% %time%
python scripts\neuron_model\fit_t0.py --config configs\neuron-model\trunk\t0.yaml "data.branches_root=%ROOTS%" data.splits=%SPLITH% ^
  "model.mean_models=[parabola_mix_neuron]" model.subtypes=true name=t0-neuron-subtypes
if errorlevel 1 (echo BG1 FAILED & goto :end)
set T0S=
for /f "delims=" %%d in ('dir /b /ad /o-n %RUNS%\*_t0-neuron-subtypes') do if "!T0S!"=="" set T0S=%RUNS%\%%d
echo new T0 run: %T0S%

echo ===== [BG2] T / P generation on val with the new T0 ===== %date% %time%
for %%d in (minnie65 h01) do (
  for %%s in (1 2) do (
    python scripts\neuron_model\generate_tp.py --t0-run %T0S% --t0-model parabola_mix_neuron --p0-run %P1H% --mode generated --n 0 --split val ^
      --dataset %%d --t0-neuron posterior --seed %%s --out-root %OUT%\%%d
    if errorlevel 1 echo GENERATE_TP %%d seed %%s FAILED
  )
)
echo next: after chain BE, run this file with the argument "summary"
goto :end

:summary
echo ===== [BG3] evaluation and paired summary against the BE2 sets ===== %date% %time%
for %%d in (minnie65 h01) do (
  for %%r in (%OUT% %BASE%) do (
    for /f "delims=" %%x in ('dir /b /ad /o-n %%r\%%d') do (
      if not exist %%r\%%d\%%x\evaluation\evaluation_branches.csv python scripts\neuron_model\evaluate_assembled_branches.py --tp-dir %%r\%%d\%%x
    )
  )
  set SB=
  set SS=
  for /f "delims=" %%x in ('dir /b /ad /o-n %BASE%\%%d') do set SB=!SB!+%BASE%\%%d\%%x
  for /f "delims=" %%x in ('dir /b /ad /o-n %OUT%\%%d') do set SS=!SS!+%OUT%\%%d\%%x
  python scripts\neuron_model\summarize_tp_variants.py --variant base=!SB:~1! --variant subtypes=!SS:~1! --reference base --out %ANA%\2026-12-13_bg-summary_%%d
  if errorlevel 1 echo SUMMARY %%d FAILED
)

:end
echo ===== chain BG done ===== %date% %time%
goto :eof
