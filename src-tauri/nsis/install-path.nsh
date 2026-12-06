; Mesmo limite de MAX_INSTALL_DIR em desktop/stage.py.
!define NINECAST_MAX_INSTALL_DIR 100
!define MUI_DIRECTORYPAGE_TEXT_TOP "Escolha uma pasta de até ${NINECAST_MAX_INSTALL_DIR} caracteres para instalar o NineCast. Se a pasta anterior for muito longa, use uma mais curta, como $LOCALAPPDATA\NineCast."

Function NineCastCheckInstallPath
  Push $0
  StrLen $0 $INSTDIR
  ${If} $0 > ${NINECAST_MAX_INSTALL_DIR}
    Goto path_too_long
  ${EndIf}
  ClearErrors
  GetFullPathName $0 "$INSTDIR"
  IfErrors path_too_long
  StrLen $0 $0
  IntCmp $0 ${NINECAST_MAX_INSTALL_DIR} path_ok path_ok path_too_long
  path_ok:
    Pop $0
    ClearErrors
    Return
  path_too_long:
    Pop $0
    SetErrors
FunctionEnd

; A página padrão do NSIS verifica também o caminho restaurado do registro.
Function .onVerifyInstDir
  Call NineCastCheckInstallPath
  ${If} ${Errors}
    Abort
  ${EndIf}
FunctionEnd

; /S e /P podem pular a página de destino. Valide também antes de extrair os arquivos.
!macro NSIS_HOOK_PREINSTALL
  Call NineCastCheckInstallPath
  ${If} ${Errors}
    DetailPrint "A pasta de instalação é muito longa. Use até ${NINECAST_MAX_INSTALL_DIR} caracteres."
    MessageBox MB_OK|MB_ICONSTOP "A pasta de instalação é muito longa. Use até ${NINECAST_MAX_INSTALL_DIR} caracteres. Exemplo: $LOCALAPPDATA\NineCast." /SD IDOK
    SetErrorLevel 2
    Abort
  ${EndIf}
!macroend
