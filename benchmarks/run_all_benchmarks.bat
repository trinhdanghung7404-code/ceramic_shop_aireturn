@echo off
chcp 65001 >nul
echo ========================================================
echo  KHOI DONG TIEN TRINH CHAY 5 MO HINH TACH BIET (M1 -> M5)
echo ========================================================

echo [1/5] Chay Mo hinh M1 (Heuristic CIELAB)...
call run_m1.bat

echo [2/5] Chay Mo hinh M2 (ResNet-50 + Linear Head)...
call run_m2.bat

echo [3/5] Chay Mo hinh M3 (CLIP ViT-B/16 + Linear Head)...
call run_m3.bat

echo [4/5] Chay Mo hinh M4 (DINOv2 Cosine thuan)...
call run_m4.bat

echo [5/5] Chay Mo hinh M5 (DINOv2 + CD-MLP De xuat)...
call run_m5.bat

echo [TONG HOP] Tong hop Bang 3.6.3...
call compile_table.bat

echo ========================================================
echo  HOAN TAT TOAN BO TIEN TRINH THUC NGHIEM!
echo ========================================================
pause
