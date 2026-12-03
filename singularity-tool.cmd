@echo off
rem Your game library root (where the games\ folder lives). Change this to yours.
if "%SWITCHRECOMP_HOME%"=="" set SWITCHRECOMP_HOME=%~dp0games
start "" "%~dp0Singularity Tool.exe"
