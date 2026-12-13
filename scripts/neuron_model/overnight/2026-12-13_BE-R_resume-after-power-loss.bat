@echo off
setlocal enabledelayedexpansion
rem 2026-12-13, chain BE-R: resume of chain BE (2026-12-09_BE_protocol-stage4-baseline.bat) after the power loss of 13.12.
rem State at the loss (legacy\output_win\BE2): BE0, BE0f (floor), BE0 effect table, BE2 (T / P sets), BE3 and the first BE4
rem selection were done; the K rule had raised K to 8 and the extension of seed 1 was at ~8200 of 9960 new samples; seed 2 had
rem 3422 K = 4 samples missing plus its 9960 new ones; the H01 cross-validation rerun (logs_BE_cv2.txt) was in its last T0 fold.
rem Do NOT run the whole BE chain again: BE2 would add new T / P sets next to the old ones (BE5 joins every set of the folder).
rem   R0 (CPU) integrity of the newest 600 samples of each val seed folder (check_twin_samples.py): broken ones are moved to trash\
rem      and regenerated; generate_spine_twins now resumes only samples whose files are all present and not empty
rem   R1 (CPU, background) H01 cross-validation again from the start (the child "cv" of chain BE -> logs_BE_cv3.txt, ~2.5 h)
rem   R2 (GPU) speed check of the generation code of 2026-12-13: the first 16 val twins x 4 candidates of seed 1 into the new folder
rem      speedcheck_seed1 with 8 reconstruction processes, compared with the same samples of twins_v3_val_seed1 (old code);
rem      rule fixed before the run: largest point-cloud difference <= 1 nm -> the rest is generated with --workers 8, otherwise
rem      serially as before (the speed-check folder is never used by stage 4)
rem   R3 (GPU) K = 8 for seeds 1 and 2 (resume in the same folders), R4 selection, R5 stage 4 = BE4 and BE5 of chain BE unchanged
rem NAS: not needed (the floor, the only step that read the real meshes from O:, is done).
rem Time: ~15 000 samples left; 0.08 samples/s with the old code (~52 h); the speed check prints the new rate.
rem Log: scripts\neuron_model\overnight\2026-12-13_BE-R_resume-after-power-loss.bat > logs_BE_R.txt 2>&1

set REPO=C:\Users\Student\LipsEkaterina\GitHub\spinetool
set RUNS=runs\training\neuron-model
set ANA=runs\analysis\neuron-model
set PV=%ANA%\protocol_v2
set V=v3
set FREEZE=%PV%\data_freeze_%V%.json
set V4=%RUNS%\2026-11-17_085545_mogen-conditional-v4-h01
set PCFG=configs\neuron-model\reconstruction\poisson_sweep\d8_pw8.yaml
set GW=1.5
set TPO=%ANA%\tp_generation\stage4_v3
set MARK=%PV%\be_markers
set TW=%V4%\meshes
set FLOOR=%PV%\twins_%V%_val_floor_d8_pw8
set BE=%REPO%\scripts\neuron_model\overnight\2026-12-09_BE_protocol-stage4-baseline.bat

cd /d %REPO%
if not exist %FREEZE% (echo NO FREEZE %FREEZE% & goto :end)
if not exist %TW%\twins_%V%_val_seed1\twins.parquet (echo NO SEED 1 FOLDER & goto :end)
if not exist %MARK% mkdir %MARK%

echo ===== [R0] integrity of the newest samples ===== %date% %time%
python scripts\neuron_model\check_twin_samples.py --dir %TW%\twins_%V%_val_seed1 %TW%\twins_%V%_val_seed2 --newest 600
if errorlevel 1 (echo CHECK FAILED & goto :end)

echo ===== [R1] H01 cross-validation in the background (logs_BE_cv3.txt) ===== %date% %time%
del /q %MARK%\cv_done.txt 2>nul
start "BE_cv" /b cmd /c ""%BE%" cv > logs_BE_cv3.txt 2>&1"

echo ===== [R2] speed check of the new generation code ===== %date% %time%
set WK=
python scripts\neuron_model\generate_spine_twins.py --run %V4% --checkpoint latest --list %PV%\twins_%V%_val.parquet --candidates 4 --seed 1 ^
  --guidance %GW% --poisson-config %PCFG% --tag speedcheck_seed1 --limit 16 --workers 8
if errorlevel 1 (echo SPEED CHECK GENERATION FAILED: serial generation & goto :gen)
python scripts\neuron_model\check_twin_samples.py --compare %TW%\speedcheck_seed1 %TW%\twins_%V%_val_seed1 --tol-nm 1.0
if not errorlevel 1 set WK=--workers 8
:gen
echo reconstruction option for the rest: [%WK%]

echo ===== [R3] K = 8, seeds 1 and 2 ===== %date% %time%
for %%s in (1 2) do (
  python scripts\neuron_model\generate_spine_twins.py --run %V4% --checkpoint latest --list %PV%\twins_%V%_val.parquet --candidates 8 --seed %%s ^
    --guidance %GW% --poisson-config %PCFG% --tag twins_%V%_val_seed%%s %WK%
  if errorlevel 1 echo TWINS VAL seed %%s FAILED
)

echo ===== [R4] morphometrics + density-ratio selection ===== %date% %time%
for %%s in (1 2) do (
  python scripts\neuron_model\select_spine_twins.py --freeze %FREEZE% --twins-dir %TW%\twins_%V%_val_seed%%s --fit-twins-dir %TW%\twins_%V%_train_seed3 ^
    --by cell_type_binary --workers 16
  if errorlevel 1 echo SELECT seed %%s FAILED
)

echo ===== waiting for the H01 cross-validation ===== %date% %time%
:waitcv
if exist %MARK%\cv_done.txt goto :cvdone
ping -n 61 127.0.0.1 >nul
goto :waitcv
:cvdone
if not exist %MARK%\et_done.txt echo NO EFFECT TABLE MARKER: the effect table of 2026-12-08 is used if present
set FLOORARG=
if exist %FLOOR%\twins_floor.parquet set FLOORARG=--floor %FLOOR%
if "%FLOORARG%"=="" echo NO FLOOR TABLE: stage 4 without the reconstruction floor
set ET=
for /f "delims=" %%d in ('dir /b /ad /o-n %ANA%\*_effect-table 2^>nul') do if "!ET!"=="" set ET=%%d
echo effect table: %ANA%\!ET!

echo ===== [R5] stage-4 summary ===== %date% %time%
set TPM=
set TPH=
for /f "delims=" %%d in ('dir /b /ad /o-n %TPO%\minnie65') do set TPM=!TPM!+%TPO%\minnie65\%%d
for /f "delims=" %%d in ('dir /b /ad /o-n %TPO%\h01') do set TPH=!TPH!+%TPO%\h01\%%d
echo T / P sets: !TPM:~1! / !TPH:~1!
set S1=%TW%\twins_%V%_val_seed1
set S2=%TW%\twins_%V%_val_seed2
python scripts\neuron_model\protocol_stage4.py --freeze %FREEZE% ^
  --tp minnie65=!TPM:~1!@T0_P1b2 --tp h01=!TPH:~1!@T0_P1b2 ^
  --twins-list %PV%\twins_%V%_val.parquet --twins mogen_drs=%S1%+%S2% --twins mogen=%S1%+%S2% ^
  --effects %ANA%\!ET! !FLOORARG!
if errorlevel 1 echo STAGE 4 FAILED

:end
echo ===== chain BE-R done ===== %date% %time%
