; Inno Setup 6 installer script for Voice Isolator (Windows)
; Bundles voice-isolator-win.exe + ONNX Runtime/CUDA/cuDNN runtime + ONNX model + standard VB-CABLE ("AS IS").
; VB-CABLE is a donationware by VB-Audio Software (www.vb-cable.com); all participations are welcome.

#define MyAppName "Voice Isolator"
#define MyAppVersion "0.1.12"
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
Name: "vbcable"; Description: "VB-CABLE（仮想マイクドライバ / donationware: www.vb-cable.com）をインストール（未導入時）"; GroupDescription: "追加のオプション:"; Check: not IsVbCableInstalled
Name: "autostart"; Description: "Windows 起動時に自動起動する"; GroupDescription: "追加のオプション:"

[Files]
Source: "{#DistDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\{#MyAppName} をアンインストール"; Filename: "{uninstallexe}"

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "VoiceIsolatorWin"; ValueData: """{app}\{#MyAppExeName}"" --minimized"; Flags: uninsdeletevalue; Tasks: autostart

[Run]
Filename: "{app}\drivers\vbcable\VBCABLE_Setup_x64.exe"; Parameters: "-i -h"; Verb: "runas"; StatusMsg: "VB-CABLE 仮想マイクドライバをインストールしています (www.vb-cable.com)..."; Flags: shellexec waituntilterminated skipifsilent; Tasks: vbcable; Check: not IsVbCableInstalled
Filename: "{app}\{#MyAppExeName}"; Description: "{#MyAppName} を起動する"; Flags: nowait postinstall skipifsilent

[Code]
function IsVbCableInstalled(): Boolean;
var
  DriversDir: String;
begin
  DriversDir := ExpandConstant('{sys}\drivers');
  Result := FileExists(DriversDir + '\vbaudio_cable64_win10.sys') or
            FileExists(DriversDir + '\vbaudio_cable64_win7.sys') or
            FileExists(DriversDir + '\vbaudio_cable64_vista.sys');
end;
