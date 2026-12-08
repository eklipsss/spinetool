@echo off
setlocal enabledelayedexpansion
rem 2026-12-08, chain BE. Evaluation protocol v2, stage 4 on the CURRENT models (baseline before stage 3):
rem   T0 2026-11-25_015330_t0-neuron (parabola_mix_neuron, posterior neuron effects, rejection mode bc = variant "all" of BC;
rem      set T0DIR below to the direction file of chain BD if BD4 takes the hinge variant), P1b2 of 2026-11-17_072620_p1,
rem   MoGen v4 2026-11-17_085545_mogen-conditional-v4-h01 + density-ratio selection (DRS).
rem Decisions of the protocol fixed on 2026-12-08 (docs\neuron-model\specs\evaluation-protocol-v2-draft.md, section 7; written
rem BEFORE this run): thresholds 5 %% relative, share_empty 0.05, g(r) 0.1, gap_cv 0.05, kappa_autocorr 0.05; P counts by means;
rem S twins 30 per val neuron, main S generator mogen_drs (mogen next to it), K = 4 candidates raised to 8 if more than 5 %% of the
rem val twins of a seed have no accepted candidate; H01 descriptive at stage 4, H01 T / P by a cross-validation over its neurons.
rem   BE0  (CPU) new freeze v3 (the protocol file changed after the BB run: P counts by means, thresholds fixed) + stage-1 effect
rem        table on train (background child "et") + twin lists v3 (val 30 per neuron, train 10 per neuron)
rem   BE0f (CPU, background child "fl") reconstruction floor of the val twin list: the listed real spines through the same d8_pw8
rem        chain and the same morphometrics as the twins (make_twin_floor.py); stage 4 adds floor vs real and generator vs floor
rem   BE1  (CPU, background child "cv") H01 T0 / P0 cross-validation: 5 folds over the train + val H01 neurons, Minnie65 always in
rem        training (cv_tp_neurons --cv-datasets h01); the test part is never read
rem   BE2  (CPU) T / P twins: generate_tp --n 0 (every eligible val branch once), Minnie65 and H01, seeds 1 and 2
rem   BE3  (GPU) S twins with MoGen v4, guidance 1.5 (as the detailed-type sets of AH / AI), reconstruction d8_pw8:
rem        train list K = 1 seed 3 (fitting of the selectors), val list K = 4 seeds 1 and 2
rem   BE4  (CPU) morphometrics + DRS (select_spine_twins, selectors fitted on the train twins of seed 3); K rule; if raised, the
rem        val twins are extended to K = 8 in the same folders (resume) and selected again
rem   BE5  (CPU) protocol_stage4.py: metric shifts and factor reproduction, T / P / S in one table
rem   -> runs\analysis\neuron-model\protocol_v2\{data_freeze_v3.json, twins_v3_val.parquet, twins_v3_train.parquet, twins_v3_val_floor_d8_pw8}
rem   -> runs\analysis\neuron-model\<time>_effect-table, <time>_tp-neuron-cv (H01), <time>_protocol-stage4
rem   -> runs\analysis\neuron-model\tp_generation\stage4_v3\{minnie65,h01}\<sets>
rem   -> runs\training\neuron-model\2026-11-17_085545_mogen-conditional-v4-h01\meshes\{twins_v3_train_seed3, twins_v3_val_seed1, twins_v3_val_seed2}
rem Time: BE0 1-3 h, BE2 < 1 h, BE3 = 6580 + 2 x 4 x ~2500 samples on the GPU (the longest part, resumable: run the chain again),
rem BE4 morphometrics with 16 processes, BE1 in parallel ~2-3 h.
rem Log: scripts\neuron_model\overnight\2026-12-09_BE_protocol-stage4-baseline.bat > logs_BE.txt 2>&1

set REPO=C:\Users\Student\LipsEkaterina\GitHub\spinetool
set DATA=C:\Users\Student\LipsEkaterina\data
set RUNS=runs\training\neuron-model
set ANA=runs\analysis\neuron-model
set PV=%ANA%\protocol_v2
set V=v3
set FREEZE=%PV%\data_freeze_%V%.json
set SPL=data\processed\neuron-model\splits
set SPLITH=%SPL%\splits_v1_h01.parquet
set PACK=data\interim\neuron-model\branch_pack\minnie65
set ROOTS=%DATA%\minnie65\preprocessed_branches;%DATA%\h01\preprocessed_branches
set T0N=%RUNS%\2026-11-25_015330_t0-neuron
set P1H=%RUNS%\2026-11-17_072620_p1
rem BD4 decision: empty = BC "all" model; hinge taken -> set T0DIR=%T0N%\direction_diagnosis\direction_refit_hinge.json
set T0DIR=
set V4=%RUNS%\2026-11-17_085545_mogen-conditional-v4-h01
set PCFG=configs\neuron-model\reconstruction\poisson_sweep\d8_pw8.yaml
set GW=1.5
set TPO=%ANA%\tp_generation\stage4_v3
set MARK=%PV%\be_markers
set TW=%V4%\meshes
set FLOOR=%PV%\twins_%V%_val_floor_d8_pw8
set MANM=%REPO%\cache\manifest_minnie65_full.parquet
set MANH=cache\h01_v1\manifest.parquet

cd /d %REPO%
if "%1"=="cv" goto :cv
if "%1"=="et" goto :et
if "%1"=="fl" goto :fl

if not exist %T0N%\t0_parabola_mix_neuron.json (echo NO T0 run %T0N% & goto :end)
if not exist %P1H%\p0_bundle.json (echo NO P1 run %P1H% & goto :end)
if not exist %V4%\condition_encoder.json (echo NO v4 run %V4% & goto :end)
if not exist %MARK% mkdir %MARK%
del /q %MARK%\*.txt 2>nul

echo ===== [BE0] freeze v3 + effect table + twin lists ===== %date% %time%
if exist %FREEZE% (
  echo freeze exists, reused: %FREEZE%
) else (
  python scripts\neuron_model\freeze_protocol_data.py ^
    --spines minnie65=%REPO%\cache\morphometrics_minnie65_full.parquet h01=%DATA%\h01\preprocessed_v2\H01_Seg\morphometrics.parquet ^
    --branches minnie65=%DATA%\minnie65\preprocessed_branches h01=%DATA%\h01\preprocessed_branches ^
    --compartment-table minnie65=%ANA%\2026-11-03_101704_apical-by-direction-minnie65\limb_compartments_direction.parquet h01=%ANA%\2026-11-03_015212_apical-by-direction-h01\limb_compartments_direction.parquet ^
    --pack-dir minnie65=%PACK% h01=%PACK%_h01 ^
    --splits %SPLITH% ^
    --exclude-keys %SPL%\h01_detached_spines.parquet ^
    --out %FREEZE%
  if errorlevel 1 (echo FREEZE FAILED & goto :end)
)
if not exist %PV%\twins_%V%_val.parquet python scripts\neuron_model\make_spine_twin_list.py --freeze %FREEZE% --part val --per-neuron 30 --out %PV%\twins_%V%_val.parquet
if errorlevel 1 (echo TWIN LIST VAL FAILED & goto :end)
if not exist %PV%\twins_%V%_train.parquet python scripts\neuron_model\make_spine_twin_list.py --freeze %FREEZE% --part train --per-neuron 10 --out %PV%\twins_%V%_train.parquet
if errorlevel 1 (echo TWIN LIST TRAIN FAILED & goto :end)

echo ===== [BE0f] reconstruction floor of the val twins in the background (logs_BE_fl.txt) ===== %date% %time%
start "BE_fl" /b cmd /c ""%~f0" fl > logs_BE_fl.txt 2>&1"

echo ===== [BE1] H01 cross-validation in the background (logs_BE_cv.txt) ===== %date% %time%
start "BE_cv" /b cmd /c ""%~f0" cv > logs_BE_cv.txt 2>&1"

echo ===== [BE0] stage-1 effect table in the background (logs_BE_et.txt) ===== %date% %time%
start "BE_et" /b cmd /c ""%~f0" et > logs_BE_et.txt 2>&1"

echo ===== [BE2] T / P twins, every val branch once, seeds 1 and 2 ===== %date% %time%
set DIRARG=
if not "%T0DIR%"=="" set DIRARG=--t0-direction %T0DIR%
for %%d in (minnie65 h01) do (
  for %%s in (1 2) do (
    python scripts\neuron_model\generate_tp.py --t0-run %T0N% --t0-model parabola_mix_neuron --p0-run %P1H% --mode generated --n 0 --split val ^
      --dataset %%d --t0-neuron posterior --seed %%s %DIRARG% --out-root %TPO%\%%d
    if errorlevel 1 echo GENERATE_TP %%d seed %%s FAILED
  )
)

echo ===== [BE3] S twins with MoGen v4 (GPU) ===== %date% %time%
python scripts\neuron_model\generate_spine_twins.py --run %V4% --checkpoint latest --list %PV%\twins_%V%_train.parquet --candidates 1 --seed 3 ^
  --guidance %GW% --poisson-config %PCFG% --tag twins_%V%_train_seed3
if errorlevel 1 (echo TWINS TRAIN FAILED & goto :stage4)
for %%s in (1 2) do (
  python scripts\neuron_model\generate_spine_twins.py --run %V4% --checkpoint latest --list %PV%\twins_%V%_val.parquet --candidates 4 --seed %%s ^
    --guidance %GW% --poisson-config %PCFG% --tag twins_%V%_val_seed%%s
  if errorlevel 1 echo TWINS VAL seed %%s FAILED
)

echo ===== [BE4] morphometrics + density-ratio selection ===== %date% %time%
call :select
rem rule fixed before the run: more than 5 %% of the val twins of either seed without an accepted candidate -> K = 8 for both
set EXTEND=0
for %%s in (1 2) do (
  python -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(1 if d['n_without_accepted'] > 0.05 * d['n_twins'] else 0)" %TW%\twins_%V%_val_seed%%s\twins_selection.json
  if errorlevel 1 set EXTEND=1
)
if "%EXTEND%"=="1" (
  echo K rule: more than 5 percent of the twins without an accepted candidate, extending to K = 8
  for %%s in (1 2) do (
    python scripts\neuron_model\generate_spine_twins.py --run %V4% --checkpoint latest --list %PV%\twins_%V%_val.parquet --candidates 8 --seed %%s ^
      --guidance %GW% --poisson-config %PCFG% --tag twins_%V%_val_seed%%s
  )
  call :select
) else (
  echo K rule: K = 4 kept
)

:stage4
echo ===== waiting for the H01 cross-validation and the effect table ===== %date% %time%
:waitcv
if exist %MARK%\cv_done.txt goto :cvdone
ping -n 61 127.0.0.1 >nul
goto :waitcv
:cvdone

:waitet
if exist %MARK%\et_done.txt goto :etdone
ping -n 61 127.0.0.1 >nul
goto :waitet
:etdone

:waitfl
if exist %MARK%\fl_done.txt goto :fldone
ping -n 61 127.0.0.1 >nul
goto :waitfl
:fldone
set FLOORARG=
if exist %FLOOR%\twins_floor.parquet set FLOORARG=--floor %FLOOR%
if "%FLOORARG%"=="" echo NO FLOOR TABLE: stage 4 without the reconstruction floor
set ET=
for /f "delims=" %%d in ('dir /b /ad /o-n %ANA%\*_effect-table 2^>nul') do if "!ET!"=="" set ET=%%d
echo effect table: %ANA%\!ET!

echo ===== [BE5] stage-4 summary ===== %date% %time%
set TPM=
set TPH=
for /f "delims=" %%d in ('dir /b /ad /o-n %TPO%\minnie65') do set TPM=!TPM!+%TPO%\minnie65\%%d
for /f "delims=" %%d in ('dir /b /ad /o-n %TPO%\h01') do set TPH=!TPH!+%TPO%\h01\%%d
set S1=%TW%\twins_%V%_val_seed1
set S2=%TW%\twins_%V%_val_seed2
python scripts\neuron_model\protocol_stage4.py --freeze %FREEZE% ^
  --tp minnie65=!TPM:~1!@T0_P1b2 --tp h01=!TPH:~1!@T0_P1b2 ^
  --twins-list %PV%\twins_%V%_val.parquet --twins mogen_drs=%S1%+%S2% --twins mogen=%S1%+%S2% ^
  --effects %ANA%\!ET! !FLOORARG!
if errorlevel 1 echo STAGE 4 FAILED

:end
echo ===== chain BE done ===== %date% %time%
goto :eof

:select
for %%s in (1 2) do (
  python scripts\neuron_model\select_spine_twins.py --freeze %FREEZE% --twins-dir %TW%\twins_%V%_val_seed%%s --fit-twins-dir %TW%\twins_%V%_train_seed3 ^
    --by cell_type_binary --workers 16
  if errorlevel 1 echo SELECT seed %%s FAILED
)
goto :eof

:cv
echo ===== [BE1] H01 T0 / P0 cross-validation over the H01 neurons ===== %date% %time%
python scripts\neuron_model\cv_tp_neurons.py --branches-root "%ROOTS%" --splits %SPLITH% --k 5 --repeats 1 --models p0 t0 --cv-datasets h01 ^
  --p0-variants zinb:length:re:sg2:t0.5
if errorlevel 1 echo CV FAILED
echo done > %MARK%\cv_done.txt
goto :eof

:fl
echo ===== [BE0f] reconstruction floor of the val twins ===== %date% %time%
python scripts\neuron_model\make_twin_floor.py --twins-list %PV%\twins_%V%_val.parquet --manifest-absolute %MANM% --manifest %MANH% ^
  --poisson-config %PCFG% --workers 8 --out %FLOOR%
if errorlevel 1 echo FLOOR FAILED
echo done > %MARK%\fl_done.txt
goto :eof

:et
python scripts\neuron_model\build_effect_table.py --freeze %FREEZE%
if errorlevel 1 echo EFFECT TABLE FAILED
echo done > %MARK%\et_done.txt
goto :eof
