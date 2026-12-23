; Inno Setup 6 installer script for Voice Isolator (Windows)
; Bundles voice-isolator-win.exe + ONNX Runtime/CUDA/cuDNN runtime + ONNX model.

#define MyAppName "Voice Isolator"
#define MyAppVersion "0.1.6"
#define MyAppExeName "voice-isolator-win.exe"
#define MyAppURL "https://github.com/elme613/voice-isolator-win"
#define DistDir "..\dist\VoiceIsolator"

[Setup]
AppId={{8F5E3B92-7A4D-4C61-9B18-3E2D9C41F6A0}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher=elme613
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}/issues
AppUpdatesURL={#MyAppURL}/releases
DefaultDirName={localappdata}\Programs\VoiceIsolator
DefaultGroupName={#MyAppName}
PrivilegesRequired=lowest
DisableProgramGroupPage=yes
OutputDir=..\dist\installer
OutputBaseFilename=VoiceIsolator-Setup-{#MyAppVersion}
Compression=lzma2/fast
SolidCompression=no
WizardStyle=modern
CloseApplications=yes
RestartApplications=no
UninstallDisplayIcon={app}\{#MyAppExeName}
SetupIconFile=..\native\assets\icon.ico
ArchitecturesInstallIn64BitMode=x64compatible
ArchitecturesAllowed=x64compatible

[Languages]
Name: "japanese"; MessagesFile: "compiler:Languages\Japanese.isl"

[Tasks]
Name: "autostart"; Description: "Windows 起動時に自動起動する（タスクトレイに格納）"; GroupDescription: "追加のオプション:"

[Files]
Source: "{#DistDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\{#MyAppName} をアンインストール"; Filename: "{uninstallexe}"

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "VoiceIsolatorWin"; ValueData: """{app}\{#MyAppExeName}"" --minimized"; Flags: uninsdeletevalue; Tasks: autostart

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{#MyAppName} を起動する"; Flags: nowait postinstall skipifsilent
