"""Rebuild the experiment in a new, isolated folder with the current interpreter and local SDK."""
import datetime
from pathlib import Path
import shutil,subprocess,sys
def main():
    src=Path(__file__).resolve().parent
    run=src/'reruns'/datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run.mkdir(parents=True,exist_ok=False)
    for f in src.glob('*.py'):
        if f.name!=Path(__file__).name:
            shutil.copy2(f,run/f.name)
    print('Reproducing in',run,flush=True)
    for stage in ['collect','signals','train','predict','evaluate','holdout','verify','diagnostics','gate','challenge','benchmark','benchmark_gate','plot','check_results']:
        print(stage,flush=True)
        with (run/'execution.log').open('a',encoding='utf-8') as log:
            subprocess.run([sys.executable,'-B',stage+'.py'],cwd=run,stdout=log,stderr=subprocess.STDOUT,check=True)
    print(run/'results'/'summary.png')
if __name__=='__main__':main()
