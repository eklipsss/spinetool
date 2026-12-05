@echo off
setlocal enabledelayedexpansion
rem 2026-12-03, chain AZ. CPU only, ~30-60 min, reads existing outputs only (AN seed 1, AO0 seed 2). No NAS.
rem Reproduction of the group differences by T and P (section 4 of the global report, global_report/generated.py) with the two
rem generation seeds POOLED into one set per mode (--generated-tp SEED1+SEED2@name): the tests run once on the union of the
rem 2 x 1000 generated branches and their source branches, instead of two separate tables per seed whose counts of significant
rem tests cannot be averaged. Same T0 (2026-11-25_015330_t0-neuron) and P1b2 in both seeds (load_generated_tp refuses otherwise).
rem Note: the two seeds drew DIFFERENT random source branches (generate_tp --n 1000 with replacement); the pooled real side is
rem the union of the sources. The clean protocol (generate_tp --n 0: every val branch once, seeds differ only in the generation)
rem is the next step, not this chain.
rem   -> runs\analysis\neuron-model\2026-12-03_global-tables-pooled\generated_*.csv + <date>_global-report.html
rem Log: scripts\neuron_model\overnight\2026-12-03_AZ_tp-conditions-pooled-seeds.bat > logs_AZ.txt 2>&1

set REPO=C:\Users\Student\LipsEkaterina\GitHub\spinetool
set ANA=runs\analysis\neuron-model
set GEND=%ANA%\tp_generation\minnie_h01_neuron\minnie65\generated
set GTSRC=%ANA%\2026-11-17_042234_global-tables
set GT=%ANA%\2026-12-03_global-tables-pooled

cd /d %REPO%
echo ===== [AZ] section 4 with the two seeds pooled (Minnie65) ===== %date% %time%
if not exist %GTSRC%\run_info.json (echo NO global tables %GTSRC% & goto :end)
if not exist %GEND% (echo NO generated sets %GEND% & goto :end)
if not exist %GT% (
  robocopy %GTSRC% %GT% /E /XF generated_* *global-report*.html /NFL /NDL /NJH /NJS /NP
  if errorlevel 8 (echo COPY OF THE GLOBAL TABLES FAILED & goto :end)
)
set GEN=
call :pool independent _generated_seed
call :pool per_neuron _generated_t0n-per_neuron_seed
call :pool posterior _generated_t0n-posterior_seed
if "!GEN!"=="" (echo NO seed pairs found & goto :end)
echo pooled sets: !GEN!
python scripts\neuron_model\build_global_tables.py --add-to %GT% !GEN!
if errorlevel 1 (echo SECTION 4 FAILED & goto :end)
python scripts\neuron_model\build_global_report.py --dir %GT%
dir /b %GT%\generated_*

:end
echo ===== chain AZ done ===== %date% %time%
goto :eof

rem %1 = mode name, %2 = folder suffix without the seed number: newest seed-1 and seed-2 folders of this mode
:pool
set S1=
set S2=
for /f "delims=" %%d in ('dir /b /ad /o-n %GEND%\*%21 2^>nul') do if "!S1!"=="" set S1=%%d
for /f "delims=" %%d in ('dir /b /ad /o-n %GEND%\*%22 2^>nul') do if "!S2!"=="" set S2=%%d
if "!S1!"=="" (echo %1: no seed-1 set & goto :eof)
if "!S2!"=="" (echo %1: no seed-2 set & goto :eof)
echo %1: !S1! + !S2!
set GEN=!GEN! --generated-tp %GEND%\!S1!+%GEND%\!S2!@AN-%1-seeds12
goto :eof
