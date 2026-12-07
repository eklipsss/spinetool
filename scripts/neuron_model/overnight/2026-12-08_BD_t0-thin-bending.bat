@echo off
rem 2026-12-08, chain BD. Bending of the thinnest trunks (median radius < 200 nm) in T0. CPU only, ~1.5-2 h, no full
rem T0 refit: only the direction (bending) model of the T0 run of chain AN is refitted, the radius, length and neuron
rem effects stay the same, so the comparison isolates the bending.
rem
rem Why (chain BC): with the rejection fixed (thickness profile kept, kappa threshold per radius class) the thin share is
rem right (0.117 / 0.123), but the generated trunks thinner than 200 nm bend more than the real ones: kappa rms 4.76e-4
rem against 4.18e-4 1/nm (+14 %), tortuosity 1.17 against 1.11; the classes from 200 nm match. Before the fix the
rem rejection removed exactly these curved thin trunks. The functional fit of the direction model has two radius classes
rem only (< 300 / >= 300 nm), the thinnest trunks are not a target of their own, and the bending amplitude is one power
rem law of r (r^beta) for all radii.
rem Two refits of the direction model on the train functionals (direction_functional.py, start = the model of the run):
rem   strata  radius classes < 200 / 200-300 / >= 300 nm, the same parameters (the wiggle scale exponent included)
rem   hinge   the same strata + the hinge of the amplitude below 200 nm, log m += beta_thin min(0, log(r / 200 nm))
rem Synthetic check (test_direction_functional.py): the hinge is recovered (> 0.5 for a true +1.5) and the thin-class
rem bending is closer to the truth than with one power law.
rem BD1, BD2 diagnose_t0_direction --refit: tables real / model per stratum on train and val (val = held-out check of the fit)
rem BD3 generate_tp (default rejection mode bc = variant "all" of BC) with each refitted direction, seeds 1 and 2,
rem     the SAME sources as BC (same split, dataset, n and seed), evaluate + count diagnosis
rem BD4 summarize_tp_variants: paired against BC "all" (reference), thin share, P(thin | real thin), spines, and the
rem     trunk functionals by own radius class (< 200 / 200-300 / >= 300 nm)
rem Decision rule (written before the run): the hinge variant is taken if on val the < 200 nm kappa rms median moves
rem towards the real one (BC all: +14 %) by at least half, the classes >= 200 nm stay within 3 %, and the thin share
rem does not drop significantly against BC all. Otherwise the BC all model stays.
rem Log: scripts\neuron_model\overnight\2026-12-08_BD_t0-thin-bending.bat > logs_BD.txt 2>&1

set REPO=C:\Users\Student\LipsEkaterina\GitHub\spinetool
set RUNS=runs\training\neuron-model
set ANA=runs\analysis\neuron-model
set T0N=%RUNS%\2026-11-25_015330_t0-neuron
set P1H=%RUNS%\2026-11-17_072620_p1
set DIAG=%T0N%\direction_diagnosis
set OUT=%ANA%\tp_generation\t0_thin_bd
set BCA=%ANA%\tp_generation\t0_rejection_bc\all
set BC1=%BCA%\2026-12-07_022635_generated_t0n-posterior_keep19_krad_rmin_seed1
set BC2=%BCA%\2026-12-07_023359_generated_t0n-posterior_keep19_krad_rmin_seed2
set COMMON=--t0-run %T0N% --t0-model parabola_mix_neuron --p0-run %P1H% --mode generated --n 1000 --split val --dataset minnie65 --t0-neuron posterior
set REFIT=--t0-run %T0N% --model t0_parabola_mix_neuron.json --refit --length-radius --radius-edges 200 300 --max-branches 20000 --n-simulated 1200 --maxfev 800

cd /d %REPO%
if not exist %T0N%\t0_parabola_mix_neuron.json (echo NO T0 run %T0N% & goto :end)
if not exist %P1H%\p0_bundle.json (echo NO P1 run %P1H% & goto :end)
if not exist %BC1%\evaluation\evaluation_branches.csv (echo NO BC set %BC1% & goto :end)
if not exist %BC2%\evaluation\evaluation_branches.csv (echo NO BC set %BC2% & goto :end)

echo ===== [BD1] refit of the direction model: strata with a class below 200 nm ===== %date% %time%
python scripts\neuron_model\diagnose_t0_direction.py %REFIT% --tag strata
if errorlevel 1 (echo BD1 FAILED & goto :end)
echo ===== [BD2] refit: strata + amplitude hinge below 200 nm ===== %date% %time%
python scripts\neuron_model\diagnose_t0_direction.py %REFIT% --amplitude-knot 200 --tag hinge
if errorlevel 1 (echo BD2 FAILED & goto :end)

for %%v in (strata hinge) do (
  for %%s in (1 2) do (
    echo ===== [BD3] %%v seed %%s ===== %date% %time%
    python scripts\neuron_model\generate_tp.py %COMMON% --seed %%s --t0-direction %DIAG%\direction_refit_%%v.json --out-root %OUT%\%%v
    call :evalnewest %OUT%\%%v
  )
)

echo ===== [BD4] paired summary against BC all ===== %date% %time%
set SV=
for %%v in (strata hinge) do call :variantarg %%v
python scripts\neuron_model\summarize_tp_variants.py --variant all=%BC1%+%BC2% %SV% --reference all --out %ANA%\2026-12-08_bd-summary

:end
echo ===== chain BD done ===== %date% %time%
goto :eof

:variantarg
set SETS=
for /f "delims=" %%d in ('dir /b /ad /o-n %OUT%\%1') do call :addset %OUT%\%1\%%d
set SV=%SV% --variant %1=%SETS:~1%
goto :eof

:addset
set SETS=%SETS%+%1
goto :eof

:evalnewest
for /f "delims=" %%d in ('dir /b /ad /o-n %1') do (
  python scripts\neuron_model\evaluate_assembled_branches.py --tp-dir %1\%%d
  python scripts\neuron_model\diagnose_tp_counts.py --tp-dir %1\%%d
  goto :eof
)
goto :eof
