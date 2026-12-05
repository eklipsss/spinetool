@echo off
setlocal
rem 2026-12-03, chain BA. CPU, minutes; reads existing outputs only (final evaluation of chain S, KS tables of chain AU).
rem Slide figure of the 11 spine morphometrics (make_sprint_figures.py --s-marginals) for VAE_flow (floor real_mc) and MoGen A
rem (floor real_poisson) on the untouched test of chain S, now with the neuron-level KS p and q (BH over 11 metrics) of
rem "model vs real" and "real after the chain vs real" under every panel (--s-marginals-ks, values of chain AU, not recomputed).
rem   -> runs\analysis\neuron-model\2026-12-03_s-marginals-ks\s_marginals_ks_final_{VAE_flow,mogen_A}.png
rem Log: scripts\neuron_model\overnight\2026-12-03_BA_s-marginals-ks.bat > logs_BA.txt 2>&1

set REPO=C:\Users\Student\LipsEkaterina\GitHub\spinetool
set ANA=runs\analysis\neuron-model
set OUT=%ANA%\2026-12-03_s-marginals-ks
set KS=%ANA%\2026-11-27_ks-spine-models\final
set EVS=%ANA%\2026-11-10_010917_generator-evaluation-final
cd /d %REPO%
if not exist %EVS%\postprocessed set EVS=O:\neuron-model\%ANA%\2026-11-10_010917_generator-evaluation-final
if not exist %EVS%\postprocessed (echo NO final evaluation %EVS% & goto :end)
if not exist %KS%\ks_VAE_flow.csv (echo NO KS table %KS%\ks_VAE_flow.csv & goto :end)
python scripts\neuron_model\make_sprint_figures.py --out %OUT% --s-marginals %EVS% --s-marginals-model VAE_flow --s-marginals-floor real_mc ^
  --s-marginals-name vae_flow --s-marginals-ks %KS%\ks_VAE_flow.csv --s-marginals-file s_marginals_ks_final_VAE_flow.png
python scripts\neuron_model\make_sprint_figures.py --out %OUT% --s-marginals %EVS% --s-marginals-model mogen_A --s-marginals-floor real_poisson ^
  --s-marginals-name A --s-marginals-ks %KS%\ks_mogen_A.csv --s-marginals-file s_marginals_ks_final_mogen_A.png
dir /b %OUT%
:end
echo ===== chain BA done ===== %date% %time%
