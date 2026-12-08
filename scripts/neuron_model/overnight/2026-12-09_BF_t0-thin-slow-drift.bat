@echo off
rem 2026-12-08, chain BF. Bending of the thinnest trunks, second attempt after chain BD. CPU only, ~2-2.5 h, no full T0 refit:
rem only the direction (bending) model of the T0 run of chain AN is refitted, as in BD. Can run next to BE (separate processes).
rem
rem Why (chain BD, tables direction_diagnosis\table_*_train.csv): one branch amplitude m_b scales the slow drift
rem (tortuosity) and the fast wiggle (rms bending) together. With strata of their own (BD strata) the rms bending of the
rem trunks < 200 nm was right on train (-0.016 in log) but the tortuosity of the long thin ones too high (+0.28 / +0.32 in
rem log(tortuosity - 1) at 20-50 / >= 50 um); the hinge of the amplitude lowered both (rms bending -0.15, generation -14 %).
rem No amplitude law can match both. New parameter (direction_ms.slow_radius_exponent): the slow drift alone gets
rem s_b = drive_std m_b (r / 300 nm)^delta. With the BD hinge parameters, delta = 1 at r = 160 nm lowers log(tortuosity - 1)
rem of 20-50 / >= 50 um trunks by 0.24 / 0.35 and raises log rms bending by ~0.1 (normalised tangents), the direction BD
rem missed. Synthetic check (test_direction_functional.py): delta = 1.5 recovered as > 0.5 with a lower loss.
rem   BF1 slow        strata < 200 / 200-300 / >= 300 nm + delta, started from the BD strata refit
rem   BF2 hinge_slow  the same + the amplitude hinge below 200 nm, started from the BD hinge refit
rem       (both: diagnose_t0_direction --refit --start, tables on train and val = held-out check of the fit)
rem   BF3 generate_tp with each refitted direction, seeds 1 and 2, the SAME sources as BC / BD (split, dataset, n, seed)
rem   BF4 summarize_tp_variants: paired against BC "all", BD strata and hinge shown next to them
rem Decision rule (written before the run): a variant is acceptable if, in BF4 (generation, both seeds pooled), the median
rem kappa rms of the trunks < 200 nm is within 7 %% of the real one (half of the BC all gap of +14 %%), the classes 200-300
rem and >= 300 nm within 3 %%, the median tortuosity of the class < 200 nm within 0.02 of the real one, and the thin share
rem does not drop significantly against BC all. If both are acceptable, the one with the lower val quantile loss (BF1 / BF2
rem tables) is taken; if none, the BC all model stays (T0DIR of the next stage-4 run stays empty).
rem Log: scripts\neuron_model\overnight\2026-12-09_BF_t0-thin-slow-drift.bat > logs_BF.txt 2>&1

set REPO=C:\Users\Student\LipsEkaterina\GitHub\spinetool
set RUNS=runs\training\neuron-model
set ANA=runs\analysis\neuron-model
set T0N=%RUNS%\2026-11-25_015330_t0-neuron
set P1H=%RUNS%\2026-11-17_072620_p1
set DIAG=%T0N%\direction_diagnosis
set OUT=%ANA%\tp_generation\t0_thin_bf
set BDO=%ANA%\tp_generation\t0_thin_bd
set BCA=%ANA%\tp_generation\t0_rejection_bc\all
set BC1=%BCA%\2026-12-07_022635_generated_t0n-posterior_keep19_krad_rmin_seed1
set BC2=%BCA%\2026-12-07_023359_generated_t0n-posterior_keep19_krad_rmin_seed2
set COMMON=--t0-run %T0N% --t0-model parabola_mix_neuron --p0-run %P1H% --mode generated --n 1000 --split val --dataset minnie65 --t0-neuron posterior
set REFIT=--t0-run %T0N% --model t0_parabola_mix_neuron.json --refit --length-radius --slow-radius --radius-edges 200 300 --max-branches 20000 --n-simulated 1200 --maxfev 800

cd /d %REPO%
if not exist %T0N%\t0_parabola_mix_neuron.json (echo NO T0 run %T0N% & goto :end)
if not exist %P1H%\p0_bundle.json (echo NO P1 run %P1H% & goto :end)
if not exist %DIAG%\direction_refit_strata.json (echo NO BD strata refit & goto :end)
if not exist %DIAG%\direction_refit_hinge.json (echo NO BD hinge refit & goto :end)
if not exist %BC1%\evaluation\evaluation_branches.csv (echo NO BC set %BC1% & goto :end)
if not exist %BC2%\evaluation\evaluation_branches.csv (echo NO BC set %BC2% & goto :end)

echo ===== [BF1] refit: strata + radius exponent of the slow drift (start: BD strata) ===== %date% %time%
python scripts\neuron_model\diagnose_t0_direction.py %REFIT% --start %DIAG%\direction_refit_strata.json --tag slow
if errorlevel 1 (echo BF1 FAILED & goto :end)
echo ===== [BF2] refit: strata + hinge + radius exponent of the slow drift (start: BD hinge) ===== %date% %time%
python scripts\neuron_model\diagnose_t0_direction.py %REFIT% --amplitude-knot 200 --start %DIAG%\direction_refit_hinge.json --tag hinge_slow
if errorlevel 1 (echo BF2 FAILED & goto :end)

for %%v in (slow hinge_slow) do (
  for %%s in (1 2) do (
    echo ===== [BF3] %%v seed %%s ===== %date% %time%
    python scripts\neuron_model\generate_tp.py %COMMON% --seed %%s --t0-direction %DIAG%\direction_refit_%%v.json --out-root %OUT%\%%v
    call :evalnewest %OUT%\%%v
  )
)

echo ===== [BF4] paired summary against BC all (BD variants next to them) ===== %date% %time%
set SV=
for %%v in (slow hinge_slow) do call :variantarg %OUT% %%v
for %%v in (strata hinge) do call :variantarg %BDO% %%v
python scripts\neuron_model\summarize_tp_variants.py --variant all=%BC1%+%BC2% %SV% --reference all --out %ANA%\2026-12-09_bf-summary

:end
echo ===== chain BF done ===== %date% %time%
goto :eof

:variantarg
set SETS=
for /f "delims=" %%d in ('dir /b /ad /o-n %1\%2') do call :addset %1\%2\%%d
set SV=%SV% --variant %2=%SETS:~1%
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
