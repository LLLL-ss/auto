$ErrorActionPreference='Stop';$env:PYTHONUTF8='1';$env:PYTHONIOENCODING='utf-8';$env:PYTHONDONTWRITEBYTECODE='1'
$i=0;foreach($video in '29415_1','29415_2','29729_1','29729_2'){
  $modes=if($i%2 -eq 0){'normal','fast'}else{'fast','normal'}
  foreach($mode in $modes){& python -u "$PSScriptRoot/study.py" $video $mode *> "$PSScriptRoot/${video}_${mode}.log";if($LASTEXITCODE -ne 0){throw "failed $video $mode"}}; $i++
}
