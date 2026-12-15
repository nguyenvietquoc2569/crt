#!/bin/bash
#SBATCH --job-name=mvc_xmvc3
#SBATCH --output=/datastore/ceai/crt/mimi_vc/mvc/logs/mvc_xmvc3_%j.out
#SBATCH --error=/datastore/ceai/crt/mimi_vc/mvc/logs/mvc_xmvc3_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --mem=48G
#SBATCH --time=04:00:00
# X-mvc-3 (DEVIATIONS_mvc_v1.md, "X-mvc-3"), exploratory and descriptive: UTMOS and the WavLM-SV similarities at equal
# loudness, over the 30 s outputs of T1, the journal's job M and X-mvc-2 and over ten Dev runs (xmvc3_loudness.py,
# work()). It converts nothing, reads only metric files and the WAVs they name, and writes only under $MVC/xmvc3.
# It refuses to start unless the log on ceai has the section X-mvc-3 (§9: logged before any output exists), X-mvc-2 is
# done on both sets and the frozen ceai files are unchanged; when $X/done exists it has nothing to do. pyloudnorm, which
# the scoring environment lacks, is copied from the Seed-VC environment into $X/site. Scores finished by a job that
# stopped are kept, so it is resubmitted unchanged. At the end: $X/files.sha256 (the files to copy to the Mac), $X/done.
# Prints counts, never a score.   submit_xmvc3.sh submits it.
source /datastore/ceai/crt/mimi_vc/mvc/jobs/env.sh
source $WORK_DIR/mvc/jobs/t1_lib.sh
X2=$MVC/xmvc2
X=$MVC/xmvc3
PYLN=/datastore/ceai/crt/envs/seedvc/lib/python3.12/site-packages/pyloudnorm
grep -q '^## X-mvc-3 ' $DEVIATIONS \
  || { echo "ERROR: $DEVIATIONS has no section X-mvc-3: log the decision first (§9): nothing run"; exit 1; }
for s in $T1_SETS; do
  [ -e $X2/$s.done ] || { echo "ERROR: $X2/$s.done missing: X-mvc-2 is not done on $s: nothing run"; exit 1; }
done
[ ! -e $X/done ] || { echo "ERROR: $X/done exists: X-mvc-3 is done; nothing run"; exit 1; }
python -u $T1_CHECK frozen --freeze $C/FREEZE_mvc_v1.sha256 || { echo "ERROR: nothing run"; exit 1; }
mkdir -p $X/site
[ -d $X/site/pyloudnorm ] || cp -r $PYLN $X/site/ || { echo "ERROR: pyloudnorm not copied: nothing run"; exit 1; }
PYTHONPATH=$X/site python -u $C/jobs/xmvc3_loudness.py --journal $J --test $T --xmvc2 $X2 --dev $MVC/eval \
    --wavlm $WAVLM --out $X --threads ${SLURM_CPUS_PER_TASK:-8} || { echo "ERROR: scoring stopped"; exit 1; }
(cd $X && sha256sum inputs.json scores/*.jsonl > files.sha256) || exit 1
echo "job $SLURM_JOB_ID $(date '+%F %T')" > $X/done
echo " finished X-mvc-3: $(date)"
