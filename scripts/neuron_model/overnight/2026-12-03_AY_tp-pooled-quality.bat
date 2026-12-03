@echo off
setlocal enabledelayedexpansion
rem 2026-12-03, chain AY. CPU only, ~1 h, reads existing outputs only (AI, AH, AN, AO0; the same inputs as AS1).
rem AY1: the quality report of AS1 again with the new figure style (slide fonts, capitalised Russian labels, readable
rem      log axes) -> runs\analysis\neuron-model\2026-12-03_quality-report-v2 (the AS1 folder is not touched).
rem AY2: ONE pooled figure and table per T0 mode of chain AN: ALL generated branches (Minnie65 + H01, seeds 1 and 2)
rem      against ALL their real source branches, neuron-level KS in every panel (quality_report.tp_pooled):
rem        independent / per_neuron / posterior -> <out>\pooled_<mode>\tp_pooled_<mode>.png, .csv, quality_report.md
rem      per_neuron is the honest "new neuron" mode (the neuron effect is drawn, nothing is taken from the source neuron).
rem Log: scripts\neuron_model\overnight\2026-12-03_AY_tp-pooled-quality.bat > logs_AY.txt 2>&1
rem Only the pooled part again: ...\2026-12-03_AY_tp-pooled-quality.bat pooled > logs_AY_pooled.txt 2>&1

set REPO=C:\Users\Student\LipsEkaterina\GitHub\spinetool
set ANA=runs\analysis\neuron-model
set EVAI=%ANA%\2026-11-21_045820_generator-evaluation-v3-vs-A-n500-2seeds
set TPH=%ANA%\tp_generation\minnie_h01_acfit
set TPN=%ANA%\tp_generation\minnie_h01_neuron
set QR=%ANA%\2026-12-03_quality-report-v2

cd /d %REPO%
if not exist %TPN% (echo NO AN sets %TPN% & goto :end)
rem argument pooled: only AY2 (the pooled figures and tables, ~15 min), the report of AY1 is not redrawn
if /i "%1"=="pooled" goto :ay2

echo ===== [AY1] quality report with the new figure style ===== %date% %time%
set TP=
for %%k in (minnie65 h01) do (
  for %%m in (generated real_t) do call :addnewest %TPH%\%%k\%%m AH-%%k-%%m
)
for %%k in (minnie65 h01) do (
  for /f "delims=" %%d in ('dir /b /ad %TPN%\%%k\generated') do (
    if exist %TPN%\%%k\generated\%%d\evaluation\evaluation_branches.csv set TP=!TP! %TPN%\%%k\generated\%%d@AN-%%k-%%d
  )
)
echo T/P sets: !TP!
set SC=
if exist %EVAI%\real_test_morphometrics.parquet set SC=--s-eval %EVAI% --s-conditional %ANA%\2026-11-20_conditional-report-v4-mouse-valfloor %ANA%\2026-11-20_conditional-report-v4-types-valfloor %ANA%\2026-11-20_conditional-report-v4-human-valfloor
python scripts\neuron_model\make_quality_report.py --out %QR% %SC% --tp !TP!
if errorlevel 1 echo QUALITY REPORT FAILED

:ay2
echo ===== [AY2] pooled T and P per T0 mode (Minnie65 + H01, seeds 1 and 2) ===== %date% %time%
for %%m in (independent per_neuron posterior) do (
  set POOL=
  for %%k in (minnie65 h01) do (
    for /f "delims=" %%d in ('dir /b /ad %TPN%\%%k\generated') do (
      set D=%%d
      set MODE=independent
      echo %%d | findstr /c:"t0n-per_neuron" >nul && set MODE=per_neuron
      echo %%d | findstr /c:"t0n-posterior" >nul && set MODE=posterior
      if "!MODE!"=="%%m" if exist %TPN%\%%k\generated\%%d\evaluation\evaluation_branches.csv set POOL=!POOL! %TPN%\%%k\generated\%%d@%%k-%%d
    )
  )
  echo mode %%m: !POOL!
  python scripts\neuron_model\make_quality_report.py --out %QR%\pooled_%%m --tp-pooled !POOL! --pooled-tag pooled_%%m
  if errorlevel 1 echo POOLED %%m FAILED
)
dir /b /s %QR%\tp_pooled_*.png
goto :end

:addnewest
for /f "delims=" %%d in ('dir /b /ad /o-n %1 2^>nul') do (
  if exist %1\%%d\evaluation_paired\evaluation_branches.csv (set TP=!TP! %1\%%d@%2& exit /b)
  if exist %1\%%d\evaluation\evaluation_branches.csv (set TP=!TP! %1\%%d@%2& exit /b)
)
exit /b

:end
echo ===== chain AY done ===== %date% %time%
