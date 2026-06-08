@echo off
cd /d "C:\Users\thesis\Federated-learning-main"
echo START %DATE% %TIME% > "C:\Users\thesis\Federated-learning-main\sweep_results\svhn_clients3_rounds200_seed42.out.log"
echo START %DATE% %TIME% > "C:\Users\thesis\Federated-learning-main\sweep_results\svhn_clients3_rounds200_seed42.err.log"
"C:\Users\sahar\.pyenv\pyenv-win\versions\3.12.2\python.exe" run_client_sweep.py --dataset svhn --client_counts 3 --rounds 200 --force >> "C:\Users\thesis\Federated-learning-main\sweep_results\svhn_clients3_rounds200_seed42.out.log" 2>> "C:\Users\thesis\Federated-learning-main\sweep_results\svhn_clients3_rounds200_seed42.err.log"
echo EXITCODE %ERRORLEVEL% %DATE% %TIME% >> "C:\Users\thesis\Federated-learning-main\sweep_results\svhn_clients3_rounds200_seed42.err.log"
