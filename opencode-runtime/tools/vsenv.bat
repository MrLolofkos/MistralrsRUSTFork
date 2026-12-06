@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
set "CUDA_PATH=C:\CUDA\v13.4"
set "PATH=C:\CUDA\v13.4\bin;C:\CUDA\v13.4\bin\x64;C:\Users\COCACO~1\Desktop\ImSoSorry\tools\cudalibs\bin;%PATH%"
set "_CL_=/Zc:preprocessor /MD"
cd /d C:\Users\COCACO~1\Desktop\ImSoSorry\mistral.rs
%*
