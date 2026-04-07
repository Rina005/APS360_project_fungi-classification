@echo off
echo ========================================
echo Running Focal Loss (no alpha, gamma=2.0)
echo ========================================
python train.py --loss focal --output_prefix vit_focal

echo.
echo ========================================
echo Running Label Smoothing (0.1)
echo ========================================
python train.py --loss label_smoothing --output_prefix vit_ls

echo.
echo ========================================
echo All done!
echo ========================================
pause
