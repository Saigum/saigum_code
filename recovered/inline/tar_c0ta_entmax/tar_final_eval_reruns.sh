# RECOVERED inline command from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/b23ef22e-079e-428a-861b-96c2eb952279.jsonl at 2026-10-05T11:05:39.549Z (gnode071). final_eval.py reruns (RPE1, Norman new split via final_eval_tar_norman.py).
# Bash tool command, verbatim:
cd /scratch/saigum/DistributedscNOT/benchmark_runs/fast_retrieval_lab_20260928; source ~/envs/gts/bin/activate; export PYTHONUNBUFFERED=1 WANDB_MODE=disabled; N=/scratch/saigum/DistributedscNOT/benchmark_runs/c0_target_aligned_norman_newsplit_20261004/final_eval_tar_norman.py
CUDA_VISIBLE_DEVICES=0 setsid nohup python final_eval.py --dataset replogle_rpe1_essential --folds 0 --gens shrink0.3 --split test > logs/final_eval_test_rpe1_r_f0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 setsid nohup python final_eval.py --dataset replogle_rpe1_essential --folds 1,2 --gens add,shrink0.3 --split test > logs/final_eval_test_rpe1_r_f12.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 setsid nohup python final_eval.py --dataset replogle_rpe1_essential --folds 3,4 --gens add,shrink0.3 --split test > logs/final_eval_test_rpe1_r_f34.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 setsid nohup bash -c "python final_eval.py --dataset adamson --folds 4 --gens shrink0.3 --split test > logs/final_eval_test_adamson_r_f4.log 2>&1; python $N --folds 4 --gens add,shrink0.3 --split test > logs/final_eval_test_norman_r_f4.log 2>&1" > /dev/null 2>&1 &
sleep 2; ps -u saigum -o pid,cmd | grep final_eval | grep -v grep | grep python

# ---- recorded output (truncated) ----
# [1]   Done                    CUDA_VISIBLE_DEVICES=0 setsid nohup python final_eval.py --dataset replogle_rpe1_essential --folds 0 --gens shrink0.3 --split test > logs/final_eval_test_rpe1_r_f0.log 2>&1
# [2]   Done                    CUDA_VISIBLE_DEVICES=1 setsid nohup python final_eval.py --dataset replogle_rpe1_essential --folds 1,2 --gens add,shrink0.3 --split test > logs/final_eval_test_rpe1_r_f12.log 2>&1
# [3]-  Done                    CUDA_VISIBLE_DEVICES=2 setsid nohup python final_eval.py --dataset replogle_rpe1_essential --folds 3,4 --gens add,shrink0.3 --split test > logs/final_eval_test_rpe1_r_f34.log 2>&1
# [4]+  Done                    CUDA_VISIBLE_DEVICES=3 setsid nohup bash -c "python final_eval.py --dataset adamson --folds 4 --gens shrink0.3 --split test > logs/final_eval_test_adamson_r_f4.log 2>&1; python $N --folds 4 --gens add,shrink0.3 --split test > logs/final_eval_test_norman_r_f4.log 2>&1" > /dev/null 2>&1
#  380253 python final_eval.py --dataset replogle_rpe1_essential --folds 0 --gens shrink0.3 --split test
#  380254 python final_eval.py --dataset replogle_rpe1_essential --folds 3,4 --gens add,shrink0.3 --split test
#  380255 python final_eval.py --dataset replogle_rpe1_essential --folds 1,2 --gens add,shrink0.3 --split test
#  380256 bash -c python final_eval.py --dataset adamson --folds 4 --gens shrink0.3 --split test > logs/final_eval_test_adamson_r_f4.log 2>&1; python /scratch/saigum/DistributedscNOT/benchmark_runs/c0_target_aligned_norman_newsplit_20261004/final_eval_tar_norman.py --folds 4 --gens add,shrink0.3 --split test > logs/final_eval_test_norman_r_f4.log 2>&1
#  380268 python final_eval.py --dataset adamson --folds 4 --gens shrink0.3 --split test
