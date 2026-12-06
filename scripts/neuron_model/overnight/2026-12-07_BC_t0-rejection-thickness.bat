@echo off
rem 2026-12-07, chain BC. Does rejection in T0 generation cause the thin-branch deficit? CPU only, ~1 h
rem (8 generations + evaluations, ~5-7 min each); no retraining, the T0 run of chain AN (parabola_mix_neuron) is reused.
rem Can run in parallel with GPU chains.
rem
rem Why (10.12 material, section 2): without rejection the thin share (r < 200 nm) of the generated trunks is 0.135
rem against 0.125 real, after rejection it is below the real one, and P(thin trunk | real thin source) drops from 0.56
rem to 0.41 / 0.34. Rejected requests are redrawn COMPLETELY (new mixture component of the thickness profile), and thin
rem trunks bend more (amplitude ~ r^-0.9) and fail the pooled kappa_max more often, so thick trunks replace them.
rem Variants (generate_tp.py, the same sources and seed within a pair, posterior neuron effects as in AN / AO0):
rem   base   old behaviour
rem   keep   --t0-keep-thickness 19   a rejected request keeps the mean thickness profile of its first draw
rem   krad   --t0-kappa-radius-edges 200 300 500   kappa threshold per class of the median radius (only relaxes)
rem   all    keep + krad + --t0-radius-min-from-data
rem Look at: count_diagnosis\summary.md (thin share gen / real, thin crosstab, radius quantiles) and trunk_summary in
rem generation_info / the printed rejection reasons; evaluation.json for the functionals (relaxing kappa_max must not
rem make kappa rms / tortuosity of thin trunks worse than the noise floor).
rem Log: scripts\neuron_model\overnight\2026-12-07_BC_t0-rejection-thickness.bat > logs_BC.txt 2>&1

set REPO=C:\Users\Student\LipsEkaterina\GitHub\spinetool
set RUNS=runs\training\neuron-model
set ANA=runs\analysis\neuron-model
set T0N=%RUNS%\2026-11-25_015330_t0-neuron
set P1H=%RUNS%\2026-11-17_072620_p1
set OUT=%ANA%\tp_generation\t0_rejection_bc
set COMMON=--t0-run %T0N% --t0-model parabola_mix_neuron --p0-run %P1H% --mode generated --n 1000 --split val --dataset minnie65 --t0-neuron posterior

cd /d %REPO%
if not exist %T0N%\t0_parabola_mix_neuron.json (echo NO T0 run %T0N% & goto :end)
if not exist %P1H%\p0_bundle.json (echo NO P1 run %P1H% & goto :end)

for %%s in (1 2) do (
  echo ===== [BC] seed %%s base ===== %date% %time%
  python scripts\neuron_model\generate_tp.py %COMMON% --seed %%s --out-root %OUT%\base
  call :evalnewest %OUT%\base
  echo ===== [BC] seed %%s keep ===== %date% %time%
  python scripts\neuron_model\generate_tp.py %COMMON% --seed %%s --t0-keep-thickness 19 --out-root %OUT%\keep
  call :evalnewest %OUT%\keep
  echo ===== [BC] seed %%s krad ===== %date% %time%
  python scripts\neuron_model\generate_tp.py %COMMON% --seed %%s --t0-kappa-radius-edges 200 300 500 --out-root %OUT%\krad
  call :evalnewest %OUT%\krad
  echo ===== [BC] seed %%s all ===== %date% %time%
  python scripts\neuron_model\generate_tp.py %COMMON% --seed %%s --t0-keep-thickness 19 --t0-kappa-radius-edges 200 300 500 --t0-radius-min-from-data --out-root %OUT%\all
  call :evalnewest %OUT%\all
)

:end
echo ===== chain BC done ===== %date% %time%
goto :eof

:evalnewest
for /f "delims=" %%d in ('dir /b /ad /o-n %1') do (
  python scripts\neuron_model\evaluate_assembled_branches.py --tp-dir %1\%%d
  python scripts\neuron_model\diagnose_tp_counts.py --tp-dir %1\%%d
  goto :eof
)
goto :eof
