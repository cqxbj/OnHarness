; Inno Setup script for OnHarness Windows installer.
; Built via CI or locally with:
;   ISCC.exe /DAppVersion=0.1.0 /DAppExeName=on-harness.exe /DSourceDir=build\windows /DOutputDir=dist packaging\windows\installer.iss

#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif
#ifndef AppExeName
  #define AppExeName "on-harness.exe"
#endif
#ifndef SourceDir
  #define SourceDir "..\..\build\windows"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\dist"
#endif

[Setup]
AppId={{7E8B6C41-9A32-4E8B-A1D5-6F3B82C1E4A9}
AppName=OnHarness
AppVersion={#AppVersion}
AppVerName=OnHarness {#AppVersion}
AppPublisher=OnHarness
DefaultDirName={autopf}\OnHarness
DefaultGroupName=OnHarness
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#OutputDir}
OutputBaseFilename=OnHarness-Setup-{#AppVersion}-x64
#ifdef SetupIcon
SetupIconFile={#SetupIcon}
#endif
UninstallDisplayIcon={app}\{#AppExeName}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
CloseApplications=force
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\OnHarness"; Filename: "{app}\{#AppExeName}"; WorkingDir: "{app}"
Name: "{autodesktop}\OnHarness"; Filename: "{app}\{#AppExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExeName}"; Description: "{cm:LaunchProgram,OnHarness}"; Flags: nowait postinstall skipifsilent
