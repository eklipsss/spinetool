@echo off
setlocal enabledelayedexpansion
rem 2026-12-05, chain BB. CPU only, ~1-3 h (hashing the morphometrics tables, 10 000 permutations per test). No NAS, no GPU.
rem Evaluation protocol v2 (docs\neuron-model\specs\evaluation-protocol-v2-draft.md), stages 0-1 and the twin lists of stage 4:
rem   BB0  freeze of the inputs (data_freeze_v1.json: sha256 of every table) + volume table (neurons / branches / spines per split part
rem        x dataset x binary type x compartment)
rem   BB1  effect table on the TRAIN part (S per spine with the neuron as unit, T and P per branch group): three verdicts
rem        (effect / no_effect / undetermined with MDE), BH per dataset x factor x module x stratum, relevance threshold,
rem        and the stage-2 rule (which factors become conditions) -> effects.md, conditions.csv
rem   BB2  twin lists: val 30 spines per neuron, train 10 per neuron (for fitting the density-ratio selectors).
rem The twin GENERATION (generate_spine_twins.py, GPU) is NOT in this chain: it waits for decision 3 of the protocol (which model).
rem Thresholds of gap_cv and kappa_autocorr are not fixed yet (OPEN): their rows get verdicts effect / undetermined, never relevant.
rem   -> runs\analysis\neuron-model\protocol_v2\data_freeze_v2.json, *_volumes.csv/md, twins_v2_val.parquet, twins_v2_train.parquet
rem   -> runs\analysis\neuron-model\<time>_effect-table\{effects.md, effects.csv, conditions.csv, run_info.json}
rem Log: scripts\neuron_model\overnight\2026-12-05_BB_protocol-freeze-effects.bat > logs_BB.txt 2>&1

set REPO=C:\Users\Student\LipsEkaterina\GitHub\spinetool
set DATA=C:\Users\Student\LipsEkaterina\data
set ANA=runs\analysis\neuron-model
set PV=%ANA%\protocol_v2
rem 2026-12-06: v2 = protocol with exclude_compartments [axon_like] (v1 kept S spines and twins on axon limbs; its effect table
rem failed on untested gap_cv rows, fixed). A new protocol file = a new freeze; v1 files stay.
set V=v2
set FREEZE=%PV%\data_freeze_%V%.json
set SPL=data\processed\neuron-model\splits
set PACK=data\interim\neuron-model\branch_pack\minnie65

cd /d %REPO%
echo ===== [BB0] freeze + volumes ===== %date% %time%
if exist %FREEZE% (
  echo freeze exists, reused: %FREEZE%
) else (
  python scripts\neuron_model\freeze_protocol_data.py ^
    --spines minnie65=%REPO%\cache\morphometrics_minnie65_full.parquet h01=%DATA%\h01\preprocessed_v2\H01_Seg\morphometrics.parquet ^
    --branches minnie65=%DATA%\minnie65\preprocessed_branches h01=%DATA%\h01\preprocessed_branches ^
    --compartment-table minnie65=%ANA%\2026-11-03_101704_apical-by-direction-minnie65\limb_compartments_direction.parquet h01=%ANA%\2026-11-03_015212_apical-by-direction-h01\limb_compartments_direction.parquet ^
    --pack-dir minnie65=%PACK% h01=%PACK%_h01 ^
    --splits %SPL%\splits_v1_h01.parquet ^
    --exclude-keys %SPL%\h01_detached_spines.parquet ^
    --out %FREEZE%
  if errorlevel 1 (echo FREEZE FAILED & goto :end)
)

echo ===== [BB1] effect table on train ===== %date% %time%
set ET=
python scripts\neuron_model\build_effect_table.py --freeze %FREEZE%
if errorlevel 1 (echo EFFECT TABLE FAILED & goto :twins)
for /f "delims=" %%d in ('dir /b /ad /o-n %ANA%\*_effect-table 2^>nul') do if "!ET!"=="" set ET=%%d
echo effect table: %ANA%\!ET!
type %ANA%\!ET!\conditions.csv

:twins
echo ===== [BB2] twin lists ===== %date% %time%
if not exist %PV%\twins_%V%_val.parquet python scripts\neuron_model\make_spine_twin_list.py --freeze %FREEZE% --part val --per-neuron 30 --out %PV%\twins_%V%_val.parquet
if errorlevel 1 echo TWIN LIST VAL FAILED
if not exist %PV%\twins_%V%_train.parquet python scripts\neuron_model\make_spine_twin_list.py --freeze %FREEZE% --part train --per-neuron 10 --out %PV%\twins_%V%_train.parquet
if errorlevel 1 echo TWIN LIST TRAIN FAILED
dir /b %PV%

:end
echo ===== chain BB done ===== %date% %time%
